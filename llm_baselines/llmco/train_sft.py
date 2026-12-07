"""LLMCoSolver SFT (Jiang et al., NeurIPS'25) on PCond data with a Gemma-4-E2B backbone.

The recipe is main_train.py / paper App. C: LoRA r=64, alpha=64 on
q/k/v/o/gate/up/down; AdamW, LR 2e-4 with linear decay and 20 warmup steps,
weight decay 0.01, gradient clipping at 1 (HF Trainer default); 16 sequences
per optimizer step; one epoch; loss on the response tokens only. What differs
is the implementation, and none of it changes the objective:

  * transformers + PEFT and this loop instead of unsloth + trl (unsloth 2025.3
    cannot load Gemma-4); fused fp32 AdamW instead of 8-bit AdamW;
  * the LM head (262k vocabulary) runs only on the response positions;
  * batches are right-padded and attention is causal, so real tokens never see
    padding and no mask is built: FlashAttention-2 for the 28 sliding-window
    layers, blockwise attention for the 7 global layers (head dim 512; attention.py);
  * the 16 sequences of a step are split into length-sorted micro-batches;
  * the loss is the token mean over the whole 16-sequence step (transformers'
    gradient-accumulation normalization);
  * gradient checkpointing and torch.compile are switches (equal losses and gradients were checked on and off).

  python train_sft.py --problem tsp --data $LLMCO_DIR/data/tsp50 --out <run dir>
  torchrun --nproc_per_node 2 train_sft.py ...          (DDP; same global batch)
"""

from __future__ import annotations

import argparse
import datetime
import glob
import itertools
import json
import os
import re
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from tai import PROBLEMS, prompt_and_response
from evaluate import BATCH, generate, init_wandb, select_lines
from score import score_answer, summarize
from attention import GLOBAL_ATTN, HYBRID, SDPA_BACKENDS, _BACKENDS, register_attention, set_attn

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(model_dir, device, lora_r=64, lora_alpha=64, grad_ckpt=False, attn="hybrid", compile_layers=False,
                dtype=torch.bfloat16):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    register_attention()
    lm = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa").to(device)
    lm.config.use_cache = False
    model = get_peft_model(lm, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
                                          target_modules=TARGETS, task_type="CAUSAL_LM"))
    # PEFT casts each LoRA input to the adapters' fp32; under autocast the matmul runs in bf16 anyway,
    # so the cast is only memory traffic (e.g. the 12,288-wide down_proj inputs).
    for m in model.modules():
        if hasattr(m, "cast_input_dtype_enabled"):
            m.cast_input_dtype_enabled = dtype != torch.bfloat16
    if grad_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_attn(lm, HYBRID if attn == "hybrid" else attn)
    if compile_layers:
        torch._dynamo.config.cache_size_limit = 64
        for layer in lm.model.layers:
            layer.compile(dynamic=True)
    return model, lm


class ResponseLoss(nn.Module):
    """Summed next-token cross-entropy over the response positions only."""

    def __init__(self, peft_model, full_logits=False):
        super().__init__()
        self.peft_model = peft_model
        self.full_logits = full_logits      # benchmark only: the LM head on every position

    def forward(self, input_ids, pos, tgt):
        lm = self.peft_model.get_base_model()
        h = lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
        if self.full_logits:
            logits = lm.lm_head(h).reshape(-1, lm.config.vocab_size).index_select(0, pos).float()
        else:
            h = h.reshape(-1, h.shape[-1]).index_select(0, pos)
            logits = lm.lm_head(h).float()
        cap = lm.config.final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return F.cross_entropy(logits, tgt, reduction="sum")


# ---------------------------------------------------------------------------
# Data (convert.py output)
# ---------------------------------------------------------------------------

class SFTData:
    def __init__(self, path, max_samples=None):
        self.path = path
        self.tokens = np.memmap(os.path.join(path, "tokens.bin"), dtype=np.int32, mode="r")
        off = np.load(os.path.join(path, "offsets.npy"))
        plen = np.load(os.path.join(path, "prompt_len.npy"))
        self.n = len(plen) if max_samples is None else min(max_samples, len(plen))
        self.off, self.plen = off[:self.n + 1], plen[:self.n]
        self.lens = np.diff(self.off)
        self.resp = self.lens - self.plen
        with open(os.path.join(path, "manifest.json")) as f:
            self.manifest = json.load(f)

    def sequence(self, i):
        return np.asarray(self.tokens[self.off[i]:self.off[i + 1]])


class MultiData:
    """Several convert.py outputs as one sample space: "dir[:n],dir[:n]" (n = use the first n samples).

    Sample i of source k sits at global index starts[k] + i; the Plan's permutation mixes the sources.
    """

    def __init__(self, spec):
        self.parts = []
        for entry in spec.split(","):
            path, _, n = entry.partition(":")
            self.parts.append(SFTData(path, int(n) if n else None))
        self.starts = np.cumsum([0] + [p.n for p in self.parts])
        self.n = int(self.starts[-1])
        self.lens = np.concatenate([p.lens for p in self.parts])
        self.plen = np.concatenate([p.plen for p in self.parts])
        self.resp = self.lens - self.plen
        self.manifest = [dict(p.manifest, used_samples=p.n) for p in self.parts]

    def sequence(self, i):
        k = int(np.searchsorted(self.starts, i, side="right")) - 1
        return self.parts[k].sequence(i - int(self.starts[k]))


def load_data(spec, max_samples=None):
    if "," in spec or ":" in spec:
        if max_samples is not None:
            raise SystemExit("--max_samples applies to a single data dir; use dir:n per source")
        return MultiData(spec)
    return SFTData(spec, max_samples)


class Plan:
    """Which samples each rank's micro-batches hold at every optimizer step.

    Epoch e visits a seeded permutation; each step's 16 samples are sorted by
    length, dealt round-robin to the ranks and cut into micro-batches.
    """

    def __init__(self, data, global_batch, micro_batch, rank, world, seed):
        assert global_batch % (world * micro_batch) == 0, "global_batch must be a multiple of world * micro_batch"
        self.data, self.g, self.mb, self.rank, self.world, self.seed = data, global_batch, micro_batch, rank, world, seed
        self.steps_per_epoch = data.n // global_batch
        self._perm = (None, None)

    def step(self, s):
        e, k = divmod(s, self.steps_per_epoch)
        if self._perm[0] != e:
            self._perm = (e, np.random.default_rng(self.seed + e).permutation(self.data.n))
        idx = self._perm[1][k * self.g:(k + 1) * self.g]
        idx = idx[np.argsort(-self.data.lens[idx], kind="stable")]
        mine = idx[self.rank::self.world]
        return [mine[i:i + self.mb] for i in range(0, len(mine), self.mb)], int(self.data.resp[idx].sum())


def collate(data, idx, pad_to):
    seqs = [data.sequence(i) if hasattr(data, "sequence") else np.asarray(data.tokens[data.off[i]:data.off[i + 1]])
            for i in idx]
    length = -(-max(map(len, seqs)) // pad_to) * pad_to
    ids = np.zeros((len(idx), length), dtype=np.int64)          # pad id 0 (never seen by real tokens)
    pos, tgt = [], []
    for b, (i, s) in enumerate(zip(idx, seqs)):
        n, p = len(s), int(data.plen[i])
        ids[b, :n] = s
        pos.append(b * length + np.arange(p - 1, n - 1))
        tgt.append(s[p:n])
    return (torch.from_numpy(ids), torch.from_numpy(np.concatenate(pos)),
            torch.from_numpy(np.concatenate(tgt).astype(np.int64)), int(sum(map(len, seqs))))


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, plan, start, stop, pad_to):
        self.plan, self.start, self.stop, self.pad_to = plan, start, stop, pad_to

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        k = 0
        for s in range(self.start, self.stop):
            mbs, ntok = self.plan.step(s)
            for j, mb in enumerate(mbs):
                if k % nw == wid:
                    yield (s, j, ntok) + collate(self.plan.data, mb, self.pad_to)
                k += 1


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def memory_fits(model, data, micro_batch, pad_to, device):
    """One forward/backward on the micro-batch of the longest samples; False on CUDA out-of-memory."""
    import gc
    idx = np.argsort(-data.lens, kind="stable")[:micro_batch]
    ids, pos, tgt, _ = collate(data, idx, pad_to)
    ok = True
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ResponseLoss(model)(ids.to(device), pos.to(device), tgt.to(device))
        loss.backward()
        del loss
    except torch.OutOfMemoryError:
        ok = False
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return ok


def save_checkpoint(model, opt, sched, step, out, name=None, wandb_id=None):
    d = os.path.join(out, name or f"checkpoint-{step}")
    model.save_pretrained(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "wandb_id": wandb_id},
               os.path.join(d, "trainer_state.pt"))
    for old in glob.glob(os.path.join(out, "checkpoint-*", "trainer_state.pt")):   # keep one optimizer state
        if os.path.dirname(old) != d:
            os.remove(old)
    return d


def _checksums(model, chunk=1 << 26):
    """fp64 sums of all trainable / frozen parameters and of the per-layer-embedding table (chunked: no copies)."""
    out = {"trainable": 0.0, "frozen": 0.0, "per_layer_embed": 0.0}
    for n, p in model.named_parameters():
        flat = p.detach().reshape(-1)
        v = sum(flat[i:i + chunk].double().sum().item() for i in range(0, flat.numel(), chunk))
        out["trainable" if p.requires_grad else "frozen"] += v
        if "embed_tokens_per_layer" in n:
            out["per_layer_embed"] += v
    return out


def latest_checkpoint(out):
    cands = [d for d in glob.glob(os.path.join(out, "checkpoint-*")) if os.path.exists(os.path.join(d, "trainer_state.pt"))]
    return max(cands, key=lambda d: int(d.rsplit("-", 1)[1])) if cands else None


def load_checkpoint(model, opt, sched, d):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(os.path.join(d, "adapter_model.safetensors")))
    st = torch.load(os.path.join(d, "trainer_state.pt"), map_location="cpu", weights_only=False)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    return st["step"], st.get("wandb_id")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def val_label(path, i):
    m = re.search(r"_n(\d+)", path)
    return f"n{m.group(1)}" if m else f"v{i}"


def validate(model, lm, tok, val, args, step):
    """Greedy answers for every validation file; metrics logged per file (val_<n50|n100|...>/...)."""
    logs, example = {}, None
    for name, insts, prompts, max_new in val:
        lg, ex = _validate_one(model, lm, tok, insts, prompts, args, f"{step} {name}", max_new)
        logs.update({k.replace("val", f"val_{name}", 1): v for k, v in lg.items()})
        example = example or ex
    return logs, example


def _validate_one(model, lm, tok, insts, prompts, args, step, max_new):
    set_attn(lm, "sdpa")
    # generate() decodes with a KV cache: bypass compiled training layers meanwhile
    compiled = [(layer, layer._compiled_call_impl) for layer in lm.model.layers]
    for layer, _ in compiled:
        layer._compiled_call_impl = None
    model.eval()
    t0 = time.time()
    texts, _ = generate(model, tok, prompts, args.val_max_new_tokens or max_new, args.val_batch or BATCH[args.problem])
    model.train()
    for layer, impl in compiled:
        layer._compiled_call_impl = impl
    set_attn(lm, HYBRID if args.attn == "hybrid" else args.attn)
    recs = [score_answer(i, t[0]) for i, t in zip(insts, texts)]
    s = summarize(recs, f"validation @ step {step} ({len(insts)} lines, {time.time() - t0:.0f} s)")
    logs = {f"val/{k}": v for k, v in s["conditional"].items() if isinstance(v, (int, float))}
    logs.update({"val/fea_all": s["all"]["fea"], "val/seconds": time.time() - t0})
    for ct, m in s["by_type"].items():
        logs[f"val_sr/{ct}"] = m["sr"]
        logs[f"val_fea/{ct}"] = m["fea"]
    return logs, texts[0][0]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True, choices=PROBLEMS)
    p.add_argument("--data", required=True, help="convert.py output dir, or several: dir[:n],dir[:n] (mixed)")
    p.add_argument("--out", required=True)
    p.add_argument("--model_dir", default=os.environ.get("LLMCO_MODEL_DIR"),
                   help="text-only Gemma-4-E2B checkpoint from prepare_model.py (default: $LLMCO_MODEL_DIR)")
    p.add_argument("--max_samples", type=int, default=None, help="use the first N converted samples")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--global_batch", type=int, default=16)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=20)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", type=int, default=1)
    p.add_argument("--compile", type=int, default=0)
    p.add_argument("--attn", default="hybrid", choices=["hybrid", "sdpa"])
    p.add_argument("--global_attn", default="blockwise", choices=["blockwise", "sdpa"],
                   help="attention of the 7 global (head dim 512) layers")
    p.add_argument("--attn_block", type=int, default=1024, help="query block of the blockwise attention")
    p.add_argument("--sdpa_backends", default="efficient,cudnn,flash", help="for --global_attn sdpa")
    p.add_argument("--full_logits", type=int, default=0, help="benchmark only: LM head on all positions")
    p.add_argument("--pad_to", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=2500)
    p.add_argument("--val_steps", type=int, default=2500)
    p.add_argument("--val_file", default=None, help="one or more PCond files, comma-separated (per-size metrics)")
    p.add_argument("--mem_probe", type=int, default=1, help="try the longest micro-batch first; checkpoint if it OOMs")
    p.add_argument("--val_per_type", type=int, default=12)
    p.add_argument("--val_limit", type=int, default=None)
    p.add_argument("--val_batch", type=int, default=None)
    p.add_argument("--val_max_new_tokens", type=int, default=None)
    p.add_argument("--resume", default=None, help="checkpoint dir, or 'auto' for the latest in --out")
    p.add_argument("--stop_step", type=int, default=None, help="stop (and save) here; the schedule still spans the run")
    p.add_argument("--max_steps", type=int, default=None, help="benchmark: run N steps, print BENCH json, no saving")
    p.add_argument("--bench_warmup", type=int, default=3)
    p.add_argument("--wandb_project", default=None)
    p.add_argument("--wandb_entity", default=None)
    p.add_argument("--run_name", default=None)
    p.add_argument("--ddp_backend", default="nccl")
    p.add_argument("--same_gpu", action="store_true", help="all ranks on cuda:0 (gloo DDP test)")
    p.add_argument("--cuda_device", type=int, default=None, help="single process: run on this GPU (DDP gate)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    SDPA_BACKENDS[:] = [_BACKENDS[b] for b in args.sdpa_backends.split(",")]   # attention.py's list, in place
    GLOBAL_ATTN.update(impl=args.global_attn, block=args.attn_block)
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        dist.init_process_group(args.ddp_backend, timeout=datetime.timedelta(minutes=60))
        rank, local = dist.get_rank(), int(os.environ["LOCAL_RANK"])
    else:
        rank, local = 0, 0
    device = torch.device("cuda", 0 if args.same_gpu else (args.cuda_device if args.cuda_device is not None else local))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    bench = args.max_steps is not None
    main_rank = rank == 0
    if main_rank:
        os.makedirs(args.out, exist_ok=True)

    data = load_data(args.data, args.max_samples)
    plan = Plan(data, args.global_batch, args.micro_batch, rank, world, args.seed)
    total = plan.steps_per_epoch * args.epochs
    stop = min(total, args.max_steps if bench else (args.stop_step or total))
    n_micro = args.global_batch // (world * args.micro_batch)

    model, lm = build_model(args.model_dir, device, args.lora_r, args.lora_alpha, bool(args.grad_ckpt), args.attn,
                            bool(args.compile))
    model.train()
    if args.mem_probe:
        # The longest micro-batch must fit; otherwise turn on gradient checkpointing (on every rank alike).
        ok = torch.tensor([float(memory_fits(model, data, args.micro_batch, args.pad_to, device))], device=device)
        if ddp:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        if not ok.item():
            if args.grad_ckpt:
                raise SystemExit(f"micro_batch {args.micro_batch} does not fit even with gradient checkpointing")
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            args.grad_ckpt = 1
            if main_rank:
                print(f"memory probe: micro_batch {args.micro_batch} without checkpointing does not fit "
                      f"({int(data.lens.max())} tokens); gradient checkpointing on", flush=True)
            ok = torch.tensor([float(memory_fits(model, data, args.micro_batch, args.pad_to, device))], device=device)
            if ddp:
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if not ok.item():
                raise SystemExit(f"micro_batch {args.micro_batch} does not fit even with gradient checkpointing")
        elif main_rank:
            print(f"memory probe: micro_batch {args.micro_batch} at {int(data.lens.max())} tokens fits "
                  f"(grad_ckpt {args.grad_ckpt}, peak {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB)",
                  flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay,
                            fused=True)
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, total)
    start, wandb_id = 0, None
    if args.resume and not bench:
        d = latest_checkpoint(args.out) if args.resume == "auto" else args.resume
        if d:
            start, wandb_id = load_checkpoint(model, opt, sched, d)
            if main_rank:
                print(f"resumed from {d} at step {start}", flush=True)

    net = ResponseLoss(model, bool(args.full_logits))
    if ddp:
        # Every rank loads the same frozen checkpoint: DDP broadcasts and all-reduces only the LoRA
        # parameters (by default it would also broadcast the 4.6B frozen ones and every buffer).
        frozen = [n for n, p in net.named_parameters() if not p.requires_grad] + [n for n, _ in net.named_buffers()]
        nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(net, frozen)
        net = nn.parallel.DistributedDataParallel(net, device_ids=[device.index], broadcast_buffers=False)
    if bench:   # DDP gate diagnostics: identical weights on every rank?
        sums = _checksums(model)
        print(f"DDPDBG rank {rank} device {device} checksums " + " ".join(f"{k} {v:.10e}" for k, v in sums.items()),
              flush=True)
    loader = torch.utils.data.DataLoader(Batches(plan, start, stop, args.pad_to), batch_size=None,
                                         num_workers=args.workers, pin_memory=True,
                                         prefetch_factor=4 if args.workers else None)
    it = iter(loader)

    tok, val = None, None
    run = None
    if main_rank and not bench:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        if args.val_file:
            val = []
            for i, path in enumerate(args.val_file.split(",")):
                with open(path) as f:     # only the first val_limit lines when no per-type quota (train files)
                    n_read = args.val_limit if args.val_limit and not args.val_per_type else None
                    lines = [ln.rstrip("\n") for ln in (f if n_read is None else itertools.islice(f, n_read))]
                insts = select_lines(lines, args.problem, args.val_per_type or None, args.val_limit)
                pr = [prompt_and_response(x) for x in insts]
                mnt = int(1.5 * max(len(tok(r, add_special_tokens=False).input_ids) for _, r in pr)) + 32
                val.append((val_label(path, i), insts, [p for p, _ in pr], mnt))
        if args.wandb_project:
            run = init_wandb(project=args.wandb_project, entity=args.wandb_entity, name=args.run_name,
                             id=wandb_id, resume="allow", dir=args.out, job_type="train",
                             config={**vars(args), "world_size": world, "total_steps": total,
                                     "n_samples": data.n, "data_manifest": data.manifest,
                                     "trainable_params": sum(p.numel() for p in params)})
            wandb_id = run.id
        n_train = sum(p.numel() for p in params)
        print(f"{data.n} samples, {total} steps of {args.global_batch} (world {world}, {n_micro} micro-batches of "
              f"{args.micro_batch}), {n_train / 1e6:.1f}M trainable parameters; steps {start}..{stop}", flush=True)

    fresh = lambda: {"real": 0, "wait": 0.0, "t": time.perf_counter(), "n": 0}  # noqa: E731
    win = fresh()
    bench_rows = []
    for step in range(start, stop):
        t_step = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        wait, real, ntok = 0.0, 0, 0
        for j in range(n_micro):
            t = time.perf_counter()
            s, jj, ntok, ids, pos, tgt, n_real = next(it)
            wait += time.perf_counter() - t
            assert (s, jj) == (step, j), (s, jj, step, j)
            ids, pos, tgt = (x.to(device, non_blocking=True) for x in (ids, pos, tgt))
            ctx = net.no_sync() if (ddp and j < n_micro - 1) else nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(ids, pos, tgt)
                (loss * (world / ntok)).backward()
            loss_sum += loss.detach()
            real += n_real
            if bench and step == start:
                print(f"DDPDBG rank {rank} step {step} micro {j} samples {plan.step(step)[0][j].tolist()} "
                      f"loss_sum {loss.item():.6f} n_tgt {len(tgt)} ntok {ntok}", flush=True)
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if bench:
            torch.cuda.synchronize()
            stats = torch.tensor([loss_sum.item(), real], dtype=torch.float64, device=device)
            if ddp:
                dist.all_reduce(stats)
            bench_rows.append({"step": step, "sec": time.perf_counter() - t_step, "wait": wait,
                               "loss": stats[0].item() / ntok, "real_tokens": stats[1].item(),
                               "gnorm": float(gnorm)})
            continue

        win["n"] += 1
        win["real"] += real
        win["wait"] += wait
        if (step + 1) % args.log_steps == 0 or step + 1 == stop:
            # loss of the logged step only (one sync per log interval); throughput over the interval
            stats = torch.tensor([loss_sum.item(), win["real"], win["wait"]], dtype=torch.float64, device=device)
            if ddp:
                dist.all_reduce(stats)
            dt = time.perf_counter() - win["t"]
            logs = {"train/loss": stats[0].item() / ntok, "train/lr": sched.get_last_lr()[0],
                    "train/grad_norm": float(gnorm), "perf/tokens_per_s": stats[1].item() / dt,
                    "perf/sec_per_step": dt / win["n"], "perf/data_wait_frac": stats[2].item() / world / dt,
                    "perf/peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                    "train/samples": (step + 1) * args.global_batch, "train/epoch": (step + 1) / plan.steps_per_epoch}
            if main_rank:
                eta = (stop - step - 1) * logs["perf/sec_per_step"] / 3600
                print(f"step {step + 1}/{total} loss {logs['train/loss']:.4f} lr {logs['train/lr']:.2e} "
                      f"gnorm {logs['train/grad_norm']:.3f} {logs['perf/tokens_per_s']:.0f} tok/s "
                      f"{logs['perf/sec_per_step']:.2f} s/step wait {logs['perf/data_wait_frac']:.1%} "
                      f"mem {logs['perf/peak_mem_gb']:.1f} GB eta {eta:.1f} h", flush=True)
                if run:
                    run.log(logs, step=step + 1)
            win = fresh()

        done = step + 1 == stop
        # Decided from arguments only, never from rank-local state (`val` exists on rank 0 alone): every rank
        # must reach the same barriers, or the collectives that follow pair up wrongly and hang.
        if args.val_file and ((step + 1) % args.val_steps == 0 or done):
            if main_rank and val:
                logs, example = validate(model, lm, tok, val, args, step + 1)
                print(f"example answer: {example[:300]}", flush=True)
                if run:
                    run.log(logs, step=step + 1)
            if ddp:
                dist.barrier()
            win = fresh()
        if (step + 1) % args.save_steps == 0 or done:
            if main_rank:
                d = save_checkpoint(model, opt, sched, step + 1, args.out,
                                    "final" if step + 1 == total else None, wandb_id)
                print(f"saved {d}", flush=True)
            if ddp:
                dist.barrier()
            win = fresh()

    if bench and main_rank:
        rows = bench_rows[args.bench_warmup:] or bench_rows
        sec = float(np.median([r["sec"] for r in rows]))
        out = {"problem": args.problem, "micro_batch": args.micro_batch, "global_batch": args.global_batch,
               "grad_ckpt": args.grad_ckpt, "compile": args.compile, "attn": args.attn, "world": world,
               "full_logits": args.full_logits, "global_attn": args.global_attn, "attn_block": args.attn_block,
               "sec_per_step": sec, "tokens_per_s": float(np.median([r["real_tokens"] / r["sec"] for r in rows])),
               "data_wait_frac": float(np.mean([r["wait"] / r["sec"] for r in rows])),
               "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9,
               "loss_first": bench_rows[0]["loss"], "gnorm_first": bench_rows[0]["gnorm"],
               "loss_last": bench_rows[-1]["loss"], "steps": len(bench_rows),
               "mean_seq_len": float(data.lens.mean())}
        print("BENCH " + json.dumps(out), flush=True)
    if run:
        run.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
