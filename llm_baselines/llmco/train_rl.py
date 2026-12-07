"""LLMCoSolver's FOARL stage (GRPO) on PCond, from the SFT adapter, with the penalized-gap reward (rl_reward.py).

The recipe is LLMCoSolver's rl_train.py on TRL 0.15.2 (paper App. C): 8 samples per prompt at temperature 0.9
(top-k 50, top-p 1: TRL's GenerationConfig), 8 prompts per optimizer step (per-device batch 8 x gradient
accumulation 8), one epoch over at most 3,200 prompts, AdamW at LR 1e-6 with 5% warmup and linear decay, weight
decay 0.02, gradient clipping at 1, beta 0.05; training continues the SFT adapter. The loss is TRL 0.15.2's: one
policy update per batch (the ratio is 1, so nothing is clipped and the paper's epsilon has no effect), advantages
(r - group mean) / (group std + 1e-4), the per-token k3 KL to the reference, token mean per completion, mean over
completions, log-probabilities at temperature 1. What differs:

  * the KL reference is the SFT policy, GRPO's pi_ref (TRL takes the adapter-disabled pre-trained model when the
    policy is a PEFT model);
  * the prompts are PCond training lines SFT never saw (make_rl_set.py), half per size for the mixed runs;
  * completions stop at 1.5x the longest label of their size + 32 tokens (at most 1,000, TRL's limit here);
  * rollouts decode with the LoRA delta added into the base weights, restored bit for bit afterwards; the
    training passes run the unmerged adapter as train_sft.py does (hybrid attention, compiled layers);
  * fused fp32 AdamW instead of 8-bit AdamW; transformers + PEFT instead of unsloth + trl.

  torchrun --nproc_per_node 2 train_rl.py --problem tsp --prompts <rl set> --sft <sft run>/final --out <run dir>
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from tai import PROBLEMS, parse_instance, prompt_and_response
from evaluate import init_wandb, select_lines
from rl_reward import reward
from train_sft import (build_model, latest_checkpoint, load_checkpoint, memory_fits, save_checkpoint, val_label,
                       validate)
from attention import HYBRID, set_attn


class TokenLogps(nn.Module):
    """Log-probabilities of the target tokens, the LM head on those positions only (train_sft.ResponseLoss)."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, input_ids, pos, tgt):
        lm = self.peft_model.get_base_model()
        h = lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = lm.lm_head(h.reshape(-1, h.shape[-1]).index_select(0, pos)).float()
        cap = lm.config.final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return -F.cross_entropy(logits, tgt, reduction="none")


class MergedLoRA:
    """Decoding with W + delta in place of W + adapter: fewer kernels per token; W is restored from a copy.

    The layers' own flag skips the adapters (PEFT's disable_adapter() would also flip requires_grad on the
    LoRA parameters that DDP and the optimizer hold).
    """

    def __init__(self, model):
        from peft.tuners.lora import Linear
        self.mods = [m for m in model.modules() if isinstance(m, Linear)]
        self.backup = [torch.empty_like(m.base_layer.weight) for m in self.mods]

    @contextlib.contextmanager
    def __call__(self):
        with torch.no_grad():
            for m, b in zip(self.mods, self.backup):
                b.copy_(m.base_layer.weight)
                m.base_layer.weight.add_(m.get_delta_weight("default").to(b.dtype))
                m._disable_adapters = True
        try:
            yield
        finally:
            with torch.no_grad():
                for m, b in zip(self.mods, self.backup):
                    m.base_layer.weight.copy_(b)
                    m._disable_adapters = False


class Reference:
    """The SFT adapter, swapped into the trainable LoRA tensors in place (no recompilation) for the KL term."""

    def __init__(self, params):
        self.params = params
        self.sft = [p.detach().clone() for p in params]
        self.tmp = [torch.empty_like(p) for p in params]

    @contextlib.contextmanager
    def __call__(self):
        with torch.no_grad():
            for p, s, t in zip(self.params, self.sft, self.tmp):
                t.copy_(p)
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, t in zip(self.params, self.tmp):
                    p.copy_(t)


@contextlib.contextmanager
def decoding(model, lm, gen_config, merged):
    """generate() mode: sdpa, compiled training layers bypassed (it decodes with a KV cache), our sampling config.

    transformers 5 fills the unset fields of a passed GenerationConfig from the model's generation_config
    (Gemma-4: top-k 64, top-p 0.95); ours sets every sampling field, and the model's config is replaced for the
    duration as well, so nothing can leak in.
    """
    set_attn(lm, "sdpa")
    compiled = [(layer, layer._compiled_call_impl) for layer in lm.model.layers]
    for layer, _ in compiled:
        layer._compiled_call_impl = None
    saved = lm.generation_config
    lm.generation_config = gen_config
    model.eval()
    try:
        with merged():
            yield
    finally:
        model.train()
        lm.generation_config = saved
        for layer, impl in compiled:
            layer._compiled_call_impl = impl
        set_attn(lm, HYBRID)


def rollout(model, prompt_ids, max_new, gen_config, pad_id, eos_id, device):
    """S sampled completions per prompt (token lists cut after the first EOS), prompt by prompt.
    Out of memory (40 GB GPUs, 100-node prompts), the prompts are split in halves."""
    try:
        return _rollout(model, prompt_ids, max_new, gen_config, pad_id, eos_id, device)
    except torch.OutOfMemoryError:
        if len(prompt_ids) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(prompt_ids) // 2
        print(f"rollout: out of memory with {len(prompt_ids)} prompts; generating {h} + {len(prompt_ids) - h}",
              flush=True)
        return (rollout(model, prompt_ids[:h], max_new, gen_config, pad_id, eos_id, device)
                + rollout(model, prompt_ids[h:], max_new, gen_config, pad_id, eos_id, device))


def _rollout(model, prompt_ids, max_new, gen_config, pad_id, eos_id, device):
    width = max(map(len, prompt_ids))
    inp = torch.full((len(prompt_ids), width), pad_id, dtype=torch.long)
    att = torch.zeros_like(inp)
    for b, p in enumerate(prompt_ids):              # left padding, as tok(prompts, padding=True) builds it
        inp[b, width - len(p):] = torch.tensor(p)
        att[b, width - len(p):] = 1
    gen_config.max_new_tokens = max_new
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(input_ids=inp.to(device), attention_mask=att.to(device), generation_config=gen_config)
    comps = []
    for row in out[:, width:].tolist():
        comps.append(row[:row.index(eos_id) + 1] if eos_id in row else row)
    s = gen_config.num_return_sequences
    return [comps[i * s:(i + 1) * s] for i in range(len(prompt_ids))]


def collate_rl(items, pad_to):
    """(prompt ids, completion ids, advantage) items -> right-padded ids, completion positions and targets,
    per-token advantages and 1/len weights (token mean per completion)."""
    length = -(-max(len(p) + len(c) for p, c, _ in items) // pad_to) * pad_to
    ids = np.zeros((len(items), length), dtype=np.int64)          # pad id 0 (never seen by real tokens)
    pos, tgt, adv, w = [], [], [], []
    for b, (p, c, a) in enumerate(items):
        n = len(p) + len(c)
        ids[b, :n] = p + c
        pos.append(b * length + np.arange(len(p) - 1, n - 1))
        tgt.append(c)
        adv.append(np.full(len(c), a))
        w.append(np.full(len(c), 1.0 / len(c)))
    cat = lambda xs, dt: torch.from_numpy(np.concatenate(xs).astype(dt))  # noqa: E731
    return torch.from_numpy(ids), cat(pos, np.int64), cat(tgt, np.int64), cat(adv, np.float32), cat(w, np.float32)


class _Probe:
    """memory_fits() input: micro_batch copies of the longest prompt with a completion of the longest limit."""

    def __init__(self, ids, n_new, micro_batch):
        self.seq = np.asarray(list(ids) + [ids[-1]] * n_new)
        self.lens = np.full(micro_batch, len(self.seq))
        self.plen = np.full(micro_batch, len(ids))

    def sequence(self, i):
        return self.seq


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True, choices=PROBLEMS)
    p.add_argument("--prompts", required=True, help="PCond lines for RL (make_rl_set.py)")
    p.add_argument("--sft", required=True, help="the SFT adapter to start from (<run>/final)")
    p.add_argument("--out", required=True)
    p.add_argument("--model_dir", default=os.environ.get("LLMCO_MODEL_DIR"),
                   help="text-only Gemma-4-E2B checkpoint from prepare_model.py (default: $LLMCO_MODEL_DIR)")
    p.add_argument("--n_prompts", type=int, default=None, help="use the first N prompts (smoke tests)")
    p.add_argument("--prompts_per_step", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_completion", type=int, default=1000)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro_batch", type=int, default=2)
    p.add_argument("--grad_ckpt", type=int, default=0)
    p.add_argument("--compile", type=int, default=1)
    p.add_argument("--mem_probe", type=int, default=1, help="try the longest micro-batch first; checkpoint if it OOMs")
    p.add_argument("--pad_to", type=int, default=64)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--val_steps", type=int, default=100)
    p.add_argument("--val_file", default=None, help="one or more PCond files, comma-separated (per-size metrics)")
    p.add_argument("--val_per_type", type=int, default=8)
    p.add_argument("--val_limit", type=int, default=None)
    p.add_argument("--val_batch", type=int, default=None)
    p.add_argument("--val_max_new_tokens", type=int, default=None)
    p.add_argument("--attn", default="hybrid", choices=["hybrid"])   # train_sft.validate() reads it
    p.add_argument("--resume", default=None, help="checkpoint dir, or 'auto' for the latest in --out")
    p.add_argument("--stop_step", type=int, default=None, help="stop (and save) here; the schedule still spans the run")
    p.add_argument("--wandb_project", default=None)
    p.add_argument("--wandb_entity", default=None)
    p.add_argument("--run_name", default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, local = dist.get_rank(), int(os.environ["LOCAL_RANK"])
    else:
        rank, local = 0, 0
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    main_rank = rank == 0
    if main_rank:
        os.makedirs(args.out, exist_ok=True)
    assert args.prompts_per_step % world == 0, "prompts_per_step must be a multiple of the number of GPUs"

    from transformers import AutoTokenizer, GenerationConfig, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    with open(args.prompts) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()][:args.n_prompts]
    insts = [parse_instance(ln, args.problem, i) for i, ln in enumerate(lines)]
    texts = [prompt_and_response(x) for x in insts]
    prompt_ids = [tok(p)["input_ids"] for p, _ in texts]          # what generate() starts from (BOS included)
    size = [len(x.ids) for x in insts]
    label_len = collections.defaultdict(int)
    for n, (_, r) in zip(size, texts):
        label_len[n] = max(label_len[n], len(tok(r + tok.eos_token, add_special_tokens=False).input_ids))
    limit = {n: min(args.max_completion, int(1.5 * m) + 32) for n, m in label_len.items()}
    plen = np.array([len(p) for p in prompt_ids])
    total = len(insts) // args.prompts_per_step
    stop = min(total, args.stop_step or total)
    perm = np.random.default_rng(args.seed).permutation(len(insts))

    def my_prompts(step):        # the step's prompts by length, dealt round-robin to the ranks
        idx = perm[step * args.prompts_per_step:(step + 1) * args.prompts_per_step]
        return idx[np.argsort(-plen[idx], kind="stable")][rank::world]

    model, lm = build_model(args.model_dir, device, args.lora_r, args.lora_alpha, bool(args.grad_ckpt), "hybrid",
                            bool(args.compile))
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    with open(os.path.join(args.sft, "adapter_config.json")) as f:
        cfg = json.load(f)
    assert (cfg["r"], cfg["lora_alpha"]) == (args.lora_r, args.lora_alpha), cfg
    res = set_peft_model_state_dict(model, load_file(os.path.join(args.sft, "adapter_model.safetensors")))
    assert not res.unexpected_keys and not [k for k in res.missing_keys if "lora_" in k], res
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    ref = Reference(params)                                     # the SFT weights, before any resume
    merged = MergedLoRA(model)
    if args.mem_probe:
        # The longest micro-batch must fit; otherwise turn on gradient checkpointing (on every rank alike).
        probe = _Probe(prompt_ids[int(plen.argmax())], max(limit.values()), args.micro_batch)
        for attempt in range(2):
            ok = torch.tensor([float(memory_fits(model, probe, args.micro_batch, args.pad_to, device))], device=device)
            if ddp:
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if ok.item():
                break
            if args.grad_ckpt:
                raise SystemExit(f"micro_batch {args.micro_batch} does not fit even with gradient checkpointing")
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            args.grad_ckpt = 1
        if main_rank:
            print(f"memory probe: micro_batch {args.micro_batch} at {len(probe.seq)} tokens fits with grad_ckpt "
                  f"{args.grad_ckpt} (peak {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB)", flush=True)
        torch.cuda.reset_peak_memory_stats(device)

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay,
                            fused=True)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(args.warmup_ratio * total), total)
    start, wandb_id = 0, None
    if args.resume:
        d = latest_checkpoint(args.out) if args.resume == "auto" else args.resume
        if d:
            start, wandb_id = load_checkpoint(model, opt, sched, d)
            if main_rank:
                print(f"resumed from {d} at step {start}", flush=True)

    logp_fn = TokenLogps(model)
    net = logp_fn
    if ddp:     # only the LoRA parameters are synchronized (train_sft.py)
        frozen = [n for n, p in net.named_parameters() if not p.requires_grad] + [n for n, _ in net.named_buffers()]
        nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(net, frozen)
        net = nn.parallel.DistributedDataParallel(net, device_ids=[device.index], broadcast_buffers=False)
    gen_config = GenerationConfig(do_sample=True, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                  num_return_sequences=args.samples, max_new_tokens=max(limit.values()),
                                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                  bos_token_id=tok.bos_token_id, use_cache=True)

    val, run = None, None
    sizes = sorted(limit)
    if main_rank:
        if args.val_file:
            val = []
            for i, path in enumerate(args.val_file.split(",")):
                with open(path) as f:
                    vlines = [ln.rstrip("\n") for ln in f]
                vi = select_lines(vlines, args.problem, args.val_per_type or None, args.val_limit)
                pr = [prompt_and_response(x) for x in vi]
                mnt = int(1.5 * max(len(tok(r, add_special_tokens=False).input_ids) for _, r in pr)) + 32
                val.append((val_label(path, i), vi, [p for p, _ in pr], mnt))
        if args.wandb_project:
            # A new wandb run per attempt (same name and group): a resume repeats the steps after the last
            # checkpoint, and wandb drops steps logged below a run's current step.
            run = init_wandb(project=args.wandb_project, entity=args.wandb_entity, name=args.run_name,
                             group=args.run_name, dir=args.out, job_type="train_rl",
                             config={**vars(args), "world_size": world, "total_steps": total, "start_step": start,
                                     "n_prompts_used": len(insts), "completion_limits": limit})
            wandb_id = run.id
        print(f"{len(insts)} prompts (sizes {dict(collections.Counter(size))}), {total} steps of "
              f"{args.prompts_per_step} prompts x {args.samples} samples (world {world}); completion limits {limit}; "
              f"steps {start}..{stop}", flush=True)

    n_global = args.prompts_per_step * args.samples
    for step in range(start, stop):
        t0 = time.perf_counter()
        mine = my_prompts(step)
        torch.manual_seed(args.seed + 100003 * step + rank)
        with decoding(model, lm, gen_config, merged):
            comps = rollout(model, [prompt_ids[i] for i in mine], max(limit[size[i]] for i in mine), gen_config,
                            tok.pad_token_id, tok.eos_token_id, device)
        t1 = time.perf_counter()

        recs = [[reward(insts[i], tok.decode(c, skip_special_tokens=True), args.alpha) for c in cs]
                for i, cs in zip(mine, comps)]
        r = np.array([[x["r"] for x in row] for row in recs])
        adv = (r - r.mean(1, keepdims=True)) / (r.std(1, ddof=1, keepdims=True) + 1e-4)
        items = [(prompt_ids[i], c, float(adv[a, s])) for a, (i, cs) in enumerate(zip(mine, comps))
                 for s, c in enumerate(cs)]
        items.sort(key=lambda x: -(len(x[0]) + len(x[1])))
        batches = [collate_rl(items[j:j + args.micro_batch], args.pad_to)
                   for j in range(0, len(items), args.micro_batch)]
        t2 = time.perf_counter()

        with ref(), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_lp = [logp_fn(ids.to(device), pos.to(device), tgt.to(device)) for ids, pos, tgt, _, _ in batches]
        t3 = time.perf_counter()

        kl_sum = torch.zeros((), device=device)
        for j, (ids, pos, tgt, a, w) in enumerate(batches):
            ids, pos, tgt, a, w = (x.to(device, non_blocking=True) for x in (ids, pos, tgt, a, w))
            ctx = net.no_sync() if (ddp and j < len(batches) - 1) else contextlib.nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lp = net(ids, pos, tgt)
                d = ref_lp[j] - lp
                kl = torch.exp(d) - d - 1
                per_tok = -(torch.exp(lp - lp.detach()) * a - args.beta * kl)
                ((per_tok * w).sum() * (world / n_global)).backward()
            kl_sum += (kl.detach() * w).sum()
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        t4 = time.perf_counter()

        # Every rank, every step: sums over this rank's completions (per size), all-reduced.
        flat = [(size[i], x, len(c), c[-1] == tok.eos_token_id)
                for i, row, cs in zip(mine, recs, comps) for x, c in zip(row, cs)]
        stats = [len(flat), sum(x["r"] for _, x, _, _ in flat), sum(x["r_f"] for _, x, _, _ in flat),
                 sum(x["r_o"] for _, x, _, _ in flat), sum(x["success"] for _, x, _, _ in flat),
                 sum(x["feasible"] for _, x, _, _ in flat), sum(x["zeta"] for _, x, _, _ in flat),
                 sum(n for _, _, n, _ in flat), sum(not e for _, _, _, e in flat), kl_sum.item(),
                 float(np.mean(r.std(1, ddof=1) == 0)) * len(mine), t1 - t0, t2 - t1, t3 - t2, t4 - t3]
        for n in sizes:
            sel = [x for m, x, _, _ in flat if m == n]
            stats += [len(sel), sum(x["success"] for x in sel), sum(x["feasible"] for x in sel)]
        stats = torch.tensor(stats, dtype=torch.float64, device=device)
        if ddp:
            dist.all_reduce(stats)
        s = stats.tolist()
        cnt = s[0]
        logs = {"rl/reward": s[1] / cnt, "rl/r_f": s[2] / cnt, "rl/r_o": s[3] / cnt, "rl/success": s[4] / cnt,
                "rl/feasible": s[5] / cnt, "rl/parsed": s[6] / cnt, "rl/completion_len": s[7] / cnt,
                "rl/truncated": s[8] / cnt, "rl/kl": s[9] / cnt, "rl/zero_std_groups": s[10] / args.prompts_per_step,
                "perf/gen_s": s[11] / world, "perf/reward_s": s[12] / world, "perf/ref_s": s[13] / world,
                "perf/train_s": s[14] / world, "perf/sec_per_step": time.perf_counter() - t0,
                "perf/peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                "train/lr": sched.get_last_lr()[0], "train/grad_norm": float(gnorm),
                "train/prompts": (step + 1) * args.prompts_per_step}
        for k, n in enumerate(sizes):
            c, su, fe = s[15 + 3 * k:18 + 3 * k]
            if c:
                logs[f"rl_n{n}/success"], logs[f"rl_n{n}/feasible"] = su / c, fe / c
        if ddp:     # the LoRA weights must stay identical on every rank
            chk = torch.stack([p.detach().double().sum() for p in params]).sum().reshape(1)
            lo, hi = chk.clone(), chk.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            logs["ddp/param_spread"] = (hi - lo).item()
        if main_rank:
            eta = (stop - step - 1) * logs["perf/sec_per_step"] / 3600
            print(f"step {step + 1}/{total} reward {logs['rl/reward']:.3f} (f {logs['rl/r_f']:.3f} o {logs['rl/r_o']:.3f}) "
                  f"success {logs['rl/success']:.3f} feasible {logs['rl/feasible']:.3f} kl {logs['rl/kl']:.2e} "
                  f"len {logs['rl/completion_len']:.0f} trunc {logs['rl/truncated']:.3f} gnorm {float(gnorm):.3f} | "
                  f"gen {logs['perf/gen_s']:.1f} s ref {logs['perf/ref_s']:.1f} s train {logs['perf/train_s']:.1f} s "
                  f"mem {logs['perf/peak_mem_gb']:.1f} GB eta {eta:.1f} h"
                  + (f" | rank spread {logs['ddp/param_spread']:.1e}" if ddp else ""), flush=True)
            if run:
                run.log(logs, step=step + 1)

        done = step + 1 == stop
        # Decided from arguments only (train_sft.py): every rank must reach the same barriers. The checkpoint is
        # written before validating, and a validation that runs out of memory is skipped, not fatal.
        if (step + 1) % args.save_steps == 0 or done:
            if main_rank:
                d = save_checkpoint(model, opt, sched, step + 1, args.out, "final" if step + 1 == total else None,
                                    wandb_id)
                print(f"saved {d}", flush=True)
            if ddp:
                dist.barrier()
        if args.val_file and ((step + 1) % args.val_steps == 0 or done):
            if main_rank and val:
                compiled = [(layer, layer._compiled_call_impl) for layer in lm.model.layers]
                try:
                    vlogs, example = validate(model, lm, tok, val, args, step + 1)
                    print(f"example answer: {example[:300]}", flush=True)
                    if run:
                        run.log(vlogs, step=step + 1)
                except torch.OutOfMemoryError:
                    for layer, impl in compiled:      # what validate() switches for generation
                        layer._compiled_call_impl = impl
                    set_attn(lm, HYBRID)
                    model.train()
                    torch.cuda.empty_cache()
                    print(f"validation @ step {step + 1} skipped: out of memory (lower --val_batch)", flush=True)
            if ddp:
                dist.barrier()

    if run:
        run.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
