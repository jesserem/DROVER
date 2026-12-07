"""Convert a PCond training file into tokenized LLMCoSolver SFT samples, once.

Each sample is tokenized as LLMCoSolver's SFTTrainer sees it: BOS + prompt +
response + EOS in one pass; the loss starts after the first "### Response:"
token span, as its completion-only collator does. Only what training reads is
stored, in <out>/:

  tokens.bin      int32, all samples back to back
  offsets.npy     int64 (N+1,): sample i is tokens[offsets[i]:offsets[i+1]]
  prompt_len.npy  int32 (N,): the loss covers tokens[prompt_len:] (response and EOS)
  line_idx.npy    int64 (N,): source line of each sample
  cond_type.npy   int16 (N,)
  samples.jsonl   the first 20 rendered samples, for inspection
  manifest.json   source path / size / sha256 of the bytes read, counts, length statistics

The training files are already shuffled, so the first --max_lines lines keep
the CondType mix (checked in the manifest).

  python convert.py --problem tsp --src $DATA_DIR/pcond_tsp/tsp50/train.txt --out $LLMCO_DIR/data/tsp50 --max_lines 500000
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from tai import PROBLEMS, RESPONSE_TEMPLATE, parse_answer, parse_instance, prompt_and_response

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # one tokenizer thread per worker process
_tok = None
_tmpl = None


def _load_tokenizer(model_dir):
    # Loaded once in the parent; fork()ed workers inherit it (importing
    # transformers in every worker costs more than the whole conversion).
    global _tok, _tmpl
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(model_dir)
    _tmpl = _tok.encode(RESPONSE_TEMPLATE, add_special_tokens=False)


def _find(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def _work(task):
    problem, chunk, verify = task
    out = []
    for line_idx, line in chunk:
        inst = parse_instance(line, problem, line_idx)
        prompt, response = prompt_and_response(inst)
        ids = _tok(prompt + response + _tok.eos_token)["input_ids"]
        pids = _tok(prompt)["input_ids"]                          # generation starts from tok(prompt)
        plen = len(pids)
        # The joint tokenization must start with the prompt's tokens, which end
        # with the template, so masking up to plen is the collator's masking.
        prompt_ok = ids[:plen] == pids and ids[plen - len(_tmpl):plen] == _tmpl
        ok = True
        if verify:
            prompt_ok = prompt_ok and _find(ids, _tmpl) == plen - len(_tmpl)   # first occurrence, as the collator
            sol, _ = parse_answer(inst, response)
            ok = sol is not None and (inst.problem != "tsp" or sol.tolist() == inst.label.tolist())
        out.append((line_idx, inst.cond_type, np.asarray(ids, dtype=np.int32), plen, prompt_ok, ok,
                    (prompt, response) if line_idx < 20 else None))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problem", required=True, choices=PROBLEMS)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_lines", type=int, default=None)
    p.add_argument("--model_dir", default=os.environ.get("LLMCO_MODEL_DIR"),
                   help="text-only Gemma-4-E2B checkpoint from prepare_model.py (default: $LLMCO_MODEL_DIR)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--verify_n", type=int, default=5000, help="round-trip the first N labels through the parser")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    sha, nbytes, chunks, cur = hashlib.sha256(), 0, [], []
    with open(a.src, "rb") as f:
        for i, raw in enumerate(f):
            if a.max_lines is not None and i >= a.max_lines:
                break
            sha.update(raw)
            nbytes += len(raw)
            line = raw.decode()
            if line.strip():
                cur.append((i, line))
            if len(cur) == a.chunk:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)
    print(f"read {sum(map(len, chunks))} lines ({nbytes / 1e9:.2f} GB) in {time.time() - t0:.0f} s", flush=True)

    offsets, plens, line_idx, ctypes = [0], [], [], []
    n_prompt_bad = n_verify_bad = 0
    examples = []
    tasks = [(a.problem, c, c[0][0] < a.verify_n) for c in chunks]
    _load_tokenizer(a.model_dir)
    with open(os.path.join(a.out, "tokens.bin"), "wb") as fout, Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap(_work, tasks)):
            for li, ct, ids, plen, prompt_ok, ok, ex in res:
                fout.write(ids.tobytes())
                offsets.append(offsets[-1] + len(ids))
                plens.append(plen)
                line_idx.append(li)
                ctypes.append(ct)
                n_prompt_bad += not prompt_ok
                n_verify_bad += not ok
                if ex is not None:
                    examples.append({"line_idx": li, "prompt": ex[0], "response": ex[1]})
            if k % 200 == 0:
                print(f"  {len(plens)} samples, {time.time() - t0:.0f} s", flush=True)

    offsets = np.asarray(offsets, dtype=np.int64)
    plens = np.asarray(plens, dtype=np.int32)
    np.save(os.path.join(a.out, "offsets.npy"), offsets)
    np.save(os.path.join(a.out, "prompt_len.npy"), plens)
    np.save(os.path.join(a.out, "line_idx.npy"), np.asarray(line_idx, dtype=np.int64))
    np.save(os.path.join(a.out, "cond_type.npy"), np.asarray(ctypes, dtype=np.int16))
    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")

    lens = np.diff(offsets)
    resp = lens - plens
    hist = collections.Counter(ctypes)
    manifest = {
        "problem": a.problem, "src": os.path.abspath(a.src), "src_size": os.path.getsize(a.src),
        "max_lines": a.max_lines, "bytes_read": nbytes, "sha256_bytes_read": sha.hexdigest(),
        "tokenizer": a.model_dir, "n_samples": int(len(plens)), "n_tokens": int(offsets[-1]),
        "seq_len": {"mean": float(lens.mean()), "max": int(lens.max()), "min": int(lens.min())},
        "response_len": {"mean": float(resp.mean()), "max": int(resp.max())},
        "cond_type_counts": {str(k): v for k, v in sorted(hist.items())},
        "prompt_prefix_mismatch": int(n_prompt_bad), "verify_failures": int(n_verify_bad),
        "verified": int(min(a.verify_n, len(plens))), "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    if n_prompt_bad or n_verify_bad:
        raise SystemExit("conversion check failed: see prompt_prefix_mismatch / verify_failures")


if __name__ == "__main__":
    main()
