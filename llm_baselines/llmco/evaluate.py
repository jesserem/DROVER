"""Evaluate LLMCoSolver-PCond on a PCond test file.

Default: one greedy answer per instance (temperature 0, the paper's single
generation), which matches DROVER's P=1. ``--best_of N`` adds LLMCoSolver's
best-of-N, selecting the best base-feasible sample by objective only; the
preference is never consulted.

  python evaluate.py --problem tsp --test_file <test.txt> --adapter <run>/final --out_dir <dir>
  python evaluate.py --problem tsp --test_file <test.txt> --mock_gt --out_dir <dir>   # check: the labels as answers must score SR 1
"""

from __future__ import annotations

import argparse
import json
import os
import time

from tai import PROBLEMS, parse_answer, objective, parse_instance, prompt_and_response
from score import dump_jsonl, flag_corrupted, score_answer, summarize

BATCH = {"tsp": 64, "cvrp": 64, "mis": 1}


def init_wandb(**kw):
    """wandb.init, online by default; falls back to offline (sync later) if the node cannot reach wandb."""
    import wandb
    try:
        return wandb.init(settings=wandb.Settings(init_timeout=120), **kw)
    except Exception as e:  # noqa: BLE001 - logging must never stop a run
        print(f"wandb online init failed ({e}); logging offline, sync with `wandb sync`", flush=True)
        return wandb.init(mode="offline", **kw)


def load_model(model_dir, adapter=None, merge=True, attn="sdpa", device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation=attn).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def generate_fast_prefill(model, tok, prompts, max_new_tokens):
    """Greedy answers at batch 1: prefill with the mask-free hybrid attention (attention.py), decode with sdpa.

    transformers' sdpa prefill builds an L x L sliding-window mask and computes every score of the 28
    sliding layers (~25 s per 37k-token MIS prompt on an A100). Without padding the hybrid attention is
    exact, and the sliding-window cache returns full-length keys during prefill and keeps the window after,
    so decoding continues from the same cache with sdpa (one query: tiny masks).
    """
    import torch
    from transformers import DynamicCache
    from attention import HYBRID, register_attention, set_attn
    register_attention()
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    texts, secs = [], []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(model.device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            set_attn(lm, HYBRID)
            try:
                out = model(input_ids=ids, past_key_values=DynamicCache(config=lm.config), use_cache=True,
                            logits_to_keep=1)
            finally:
                set_attn(lm, "sdpa")
            gen = [int(out.logits[0, -1].argmax())]
            while gen[-1] != tok.eos_token_id and len(gen) < max_new_tokens:
                out = model(input_ids=torch.tensor([[gen[-1]]], device=ids.device),
                            past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
                gen.append(int(out.logits[0, -1].argmax()))
        torch.cuda.synchronize()
        secs.append(time.time() - t0)
        texts.append([tok.decode(gen, skip_special_tokens=True)])
    return texts, secs


def generate(model, tok, prompts, max_new_tokens, batch_size, best_of=1, temperature=0.7, top_p=0.9):
    """Answers per prompt (lists of best_of strings) and seconds per prompt.

    Batches are sorted by prompt length (left padding, little waste). With
    best_of > 1, LLMCoSolver's eval.py samples with temperature 0.7, top_p 0.9.
    Greedy batch-1 decoding (MIS) uses generate_fast_prefill.
    """
    import torch
    from transformers import GenerationConfig
    if batch_size == 1 and best_of == 1:
        return generate_fast_prefill(model, tok, prompts, max_new_tokens)
    gc = GenerationConfig(max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id,
                          pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, use_cache=True,
                          do_sample=best_of > 1, num_return_sequences=best_of,
                          **({"temperature": temperature, "top_p": top_p, "top_k": 0} if best_of > 1 else {}))
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    texts, secs = [None] * len(prompts), [0.0] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, generation_config=gc)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / len(idx)
        dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, i in enumerate(idx):
            texts[i], secs[i] = dec[j * best_of:(j + 1) * best_of], dt
    return texts, secs


def pick(inst, answers):
    """Best-of-N: best base-feasible answer by objective; the preference is not checked."""
    best, best_obj = answers[0], None
    for a in answers:
        sol, _ = parse_answer(inst, a)
        if sol is None:
            continue
        o = objective(inst, sol)
        o = -o if inst.problem == "mis" else o
        if best_obj is None or o < best_obj:
            best, best_obj = a, o
    return best


def select_lines(lines, problem, per_type=None, limit=None):
    insts, seen = [], {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        inst = parse_instance(line, problem, i)
        if per_type is not None:
            if seen.get(inst.cond_type, 0) >= per_type:
                continue
            seen[inst.cond_type] = seen.get(inst.cond_type, 0) + 1
        insts.append(inst)
        if limit is not None and len(insts) >= limit:
            break
    return insts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True, choices=PROBLEMS)
    p.add_argument("--test_file", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_dir", default=os.environ.get("LLMCO_MODEL_DIR"),
                   help="text-only Gemma-4-E2B checkpoint from prepare_model.py (default: $LLMCO_MODEL_DIR)")
    p.add_argument("--adapter", default=None, help="LoRA checkpoint dir from train_sft.py")
    p.add_argument("--mock_gt", action="store_true", help="score the label text (a check: SR must be 1)")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=None)
    p.add_argument("--best_of", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--latency_n", type=int, default=100, help="instances re-run at batch 1 for the time column")
    p.add_argument("--per_type", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--wandb_project", default=None)
    p.add_argument("--wandb_entity", default=None)
    p.add_argument("--run_name", default=None)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with open(a.test_file) as f:
        lines = f.read().splitlines()
    insts = select_lines(lines, a.problem, a.per_type, a.limit)
    prompts, labels = zip(*(prompt_and_response(x) for x in insts))
    print(f"{len(insts)} instances from {a.test_file}")

    latency = None
    if a.mock_gt:
        answers, secs = [[t] for t in labels], [0.0] * len(insts)
    else:
        model, tok = load_model(a.model_dir, a.adapter)
        # 1.5x the longest label answer of this file (100-node answers are twice the 50-node ones)
        mnt = a.max_new_tokens or int(1.5 * max(len(tok(t, add_special_tokens=False).input_ids) for t in labels)) + 32
        t0 = time.time()
        answers, secs = generate(model, tok, list(prompts), mnt, a.batch_size or BATCH[a.problem],
                                 a.best_of, a.temperature, a.top_p)
        wall = time.time() - t0
        if a.latency_n:
            a1, s1 = generate(model, tok, list(prompts[:a.latency_n]), mnt, 1, a.best_of, a.temperature, a.top_p)
            latency = sum(s1) / len(s1)
            if a.best_of == 1:   # left-padded batches must decode like batch 1 (up to bf16 ties)
                agree = sum(x == y for x, y in zip(a1, answers)) / len(a1)
                print(f"batched vs batch-1 greedy answers identical on {agree:.1%} of {len(a1)}")
        print(f"generation: {wall:.0f} s ({wall / len(insts):.3f} s/instance batched); "
              f"batch-1 latency {latency if latency is None else round(latency, 3)} s")

    records = []
    for inst, ans, sec in zip(insts, answers, secs):
        text = pick(inst, ans) if len(ans) > 1 else ans[0]
        r = score_answer(inst, text)
        r.update(time=sec, flagged=flag_corrupted(lines[inst.line_idx]), answer=text)
        records.append(r)
    title = f"LLMCoSolver-PCond {a.problem} on {a.test_file}" + (" (labels as answers)" if a.mock_gt else "")
    summary = summarize(records, title)
    summary.update(args=vars(a), latency_batch1=latency)
    dump_jsonl(os.path.join(a.out_dir, "records.jsonl"), records)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if a.wandb_project:
        log_wandb(a, summary)


def log_wandb(a, summary):
    import wandb
    run = init_wandb(project=a.wandb_project, entity=a.wandb_entity, name=a.run_name, job_type="eval",
                     dir=a.out_dir, config=vars(a))
    cols = ["type", "n", "fea", "sr", "g_succ", "gap", "time"]
    table = wandb.Table(columns=cols)
    for k, m in list(summary["by_type"].items()) + [("CONDITIONAL", summary["conditional"])] + \
            ([("COND. excl. E0.6", summary["conditional_excl_e06"])] if "conditional_excl_e06" in summary else []):
        table.add_data(k, *[m.get(c) for c in cols[1:]])
        for c in ("fea", "sr", "gap"):
            run.summary[f"{k}/{c}"] = m[c]
    run.log({"per_type": table})
    run.summary["latency_batch1"] = summary.get("latency_batch1")
    run.finish()


if __name__ == "__main__":
    main()
