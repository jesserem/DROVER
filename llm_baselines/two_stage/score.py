"""Score the two-stage baseline once, after all runs, with DROVER's evaluator (the only module that reads meta/).

Per instance and run (the runs of config.json, and first, which is the main run when no repair happened):
- base feasibility and the preference: AFL's score_tsp / score_cvrp (llm_baselines/common/routing_score.py;
  eval_cond; eval_cvrp_cond after cvrp_align_direction, as in the CVRP test step) or eval_mis_cond, each with the
  instance's NodeIdx;
- cost from the coordinates (TSP, CVRP) or the set size (MIS), and the gap to the line's label (for MIS, the
  label's size minus ours, so a positive gap is worse, as for routing);
- success = feasible and the preference holds. No program, a failed run or an infeasible solution scores 0
  (penalized gap 100). Overall = the mean over the set's types, as in the paper's tables.
Times per instance: llm_seconds (the instance's calls, under the job's load); amortized_gpu_seconds (the generation
phase's GPU time split over its instances by LLM seconds, as in AFL's adapter); validation_seconds; and per run the
program's own solve seconds (SOLVE_SECONDS) and its wall seconds. within = solve seconds <= 1.1 x budget + 0.05 s.
Runtime of the whole pipeline per instance, as if it ran alone (one instance on one GPU):
  total = LLM time + repair runs + solve, where
  - LLM time (llm_seq_seconds) = sum over the instance's calls of prompt tokens / prefill rate + output tokens /
    single-stream decode rate + CALL_OVERHEAD. The rates come from the run's vLLM logs (llm_rates): decode = the
    median of the 10 s windows with exactly one running request and no prefill; prefill = the highest windowed
    prompt throughput, a lower bound, so the estimate errs high;
  - repair runs = the validation runs of the programs that failed before the final one;
  - solve = the run's SOLVE_SECONDS.
  The `first` run (no repairs) counts round 0's LLM time and no repair runs. total_amortized replaces the LLM
  time by amortized_gpu_seconds (the throughput view, many instances sharing a GPU).

  python -P -m llm_baselines.two_stage.score --out <run dir> [--labels meta|source]   (writes scores.csv, summary.md)
--labels source rebuilds the labels in memory from the PCond test files (the same parse as data.py), so a run can be
scored while meta/ stays locked for another run that shares it.
Run it where the drover package imports (its Cython extension built). Several execution jobs may score at the same
time; each file is replaced whole, and the last one written is complete for what had run by then.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
from collections import Counter, defaultdict

from drover.conditions.mis import eval_mis_cond
from llm_baselines.common import routing_score

_WINDOW = re.compile(r"Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, "
                     r"Running: (\d+) reqs, Waiting: (\d+) reqs")
# Gemma-4-26B-A4B-it FP8 + MTP on one A100, from the smoke tests' vLLM logs (2026-10-28): median of 15 one-request
# windows, and the highest windowed prompt throughput. Used when a run's own logs have too few such windows.
DEFAULT_DECODE_TPS, DEFAULT_PREFILL_TPS = 185.0, 4100.0
CALL_OVERHEAD = 0.1  # seconds per LLM call (request handling, chat template, first token)
RUN_TEXT = {"natural": "the label pipeline's budget", "drover": "DROVER's time per instance (T_s = 25)"}


def score_mis(meta: dict, selected):
    pos = {v: i for i, v in enumerate(meta["ids"])}
    ok, s = eval_mis_cond({"n": meta["n"], "edges": meta["edges"], "selected": [pos[v] for v in selected]},
                          (meta["extra"],), meta["ct"], node_idx=meta["node_idx"])
    return {"feasible": 1, "success": int(ok), "score": s, "cost": len(selected)}, len(meta["label_selected"])


def score_solution(meta: dict, sol):
    if meta["problem"] == "tsp":
        return routing_score.score_tsp(meta, [sol])
    if meta["problem"] == "cvrp":
        return routing_score.score_cvrp(meta, sol)
    return score_mis(meta, sol)


def amortized_seconds(out: str) -> dict:
    """uid -> GPU seconds: each generation job's (end - start) x GPUs, split by the instances' LLM seconds."""
    res, tdir = {}, os.path.join(out, "timing")
    for f in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []:
        if not (f.startswith("gen_") and f.endswith(".json")):
            continue
        t = json.load(open(os.path.join(tdir, f)))
        llm = {}
        for uid in t["instances"]:
            gp = os.path.join(out, "work", uid, "gen.json")
            llm[uid] = json.load(open(gp)).get("llm_seconds", 0) if os.path.exists(gp) else 0
        total = sum(llm.values())
        for uid, v in llm.items():
            res[uid] = (t["end"] - t["start"]) * t.get("gpus", 1) * (v / total if total else 1 / len(llm))
    return res


def llm_rates(out: str, decode: float = 0.0, prefill: float = 0.0):
    """(single-stream decode tokens/s, prefill tokens/s lower bound, number of one-request windows) from the run's
    vLLM logs; see the module docstring."""
    single, prompt = [], []
    for f in glob.glob(os.path.join(out, "logs", "vllm_*.log")):
        for ln in open(f, errors="replace"):
            m = _WINDOW.search(ln)
            if m:
                p, g, running, waiting = float(m[1]), float(m[2]), int(m[3]), int(m[4])
                prompt.append(p)
                if running == 1 and waiting == 0 and p == 0 and g > 0:
                    single.append(g)
    dec = decode or (statistics.median(single) if len(single) >= 5 else DEFAULT_DECODE_TPS)
    pre = prefill or max(prompt + [DEFAULT_PREFILL_TPS])
    return dec, pre, len(single)


def llm_seq_seconds(rounds, decode: float, prefill: float) -> float:
    return sum((r.get("prompt_tokens") or 0) / prefill + (r.get("completion_tokens") or 0) / decode + CALL_OVERHEAD
               for r in rounds)


def solve_time(run: dict) -> float:
    """The program's own SOLVE_SECONDS, capped at the run's wall time (a solve cannot take longer than the run;
    one program mixed up its timers), or the wall time when the program printed none."""
    secs = run.get("solve_seconds")
    return run["wall_seconds"] if secs is None or secs < 0 else min(secs, run["wall_seconds"])


def load_run(work: str, label: str, gen: dict, main: str):
    p = os.path.join(work, "runs", label, "result.json")
    if os.path.exists(p):
        return json.load(open(p))
    if label == "first" and gen.get("first_round") == 0 and gen.get("final_round") == 0:
        return load_run(work, main, gen, main)
    return None


def source_metas(out: str, rows) -> dict:
    """uid -> meta, rebuilt from the PCond test files (data.py's parse), for the generated instances only."""
    from llm_baselines.two_stage import data
    want = defaultdict(dict)
    for r in rows:
        if os.path.exists(os.path.join(out, "work", r["uid"], "gen.json")):
            want[r["file"]][r["line"]] = r
    metas = {}
    for path, lines in want.items():
        with open(path) as fh:
            for idx, line in enumerate(fh):
                if idx in lines:
                    r = lines[idx]
                    f = data.parse_mis(line) if r["problem"] == "mis" else data.parse_routing(line)
                    assert f["ct"] == r["ct"], (r["uid"], f["ct"], r["ct"])
                    metas[r["uid"]] = data.meta_of(r["problem"], f)
    return metas


def rows_of(out: str, r: dict, amort: dict, labels, main: str, rates, metas=None) -> list[dict]:
    work = os.path.join(out, "work", r["uid"])
    gp = os.path.join(work, "gen.json")
    if not os.path.exists(gp) or (metas is not None and r["uid"] not in metas):
        return []  # not generated yet (or generated after the labels were rebuilt, while a run is still going)
    gen = json.load(open(gp))
    meta = metas[r["uid"]] if metas is not None else json.load(open(os.path.join(out, "meta", f"{r['uid']}.json")))
    base = {"uid": r["uid"], "set": r["set"], "ct": r["ct"], "gen_status": gen["status"],
            "final_round": gen.get("final_round"), "repairs": gen.get("repairs", 0),
            "llm_calls": gen.get("llm_calls", 0), "completion_tokens": gen.get("completion_tokens", 0),
            "prompt_tokens": gen.get("prompt_tokens", 0), "llm_seconds": gen.get("llm_seconds", 0),
            "amortized_gpu_seconds": round(amort.get(r["uid"], 0.0), 2),
            "validation_seconds": gen.get("validation_seconds", 0)}
    rounds, final = gen.get("rounds", []), gen.get("final_round")
    base["llm_seq_seconds"] = round(llm_seq_seconds(rounds, *rates), 2)
    base["repair_run_seconds"] = round(sum(x.get("validation_seconds", 0) for x in rounds[:final or 0]), 2)
    llm_first = llm_seq_seconds(rounds[:1], *rates)
    out_rows = []
    for label in labels:
        has_prog = gen.get("final_round") is not None if label != "first" else gen.get("first_round") == 0
        run = load_run(work, label, gen, main) if has_prog else None
        if has_prog and run is None:
            continue  # not executed yet
        rec = {**base, "run": label, "run_status": run["status"] if run else "no_program", "feasible": 0,
               "success": 0, "score": 0.0, "cost": "", "gt_cost": "", "gap": "", "msg": "",
               "time_limit": run["time_limit"] if run else "", "solve_seconds": run.get("solve_seconds") if run else "",
               "wall_seconds": run["wall_seconds"] if run else "", "within": 0,
               "host": run.get("host", "") if run else "", "total_seconds": "", "total_amortized_seconds": ""}
        if run:
            solve = rec["solve_seconds"] = solve_time(run)
            if label == "first":
                rec["total_seconds"] = round(llm_first + solve, 2)
            else:
                rec["total_seconds"] = round(base["llm_seq_seconds"] + base["repair_run_seconds"] + solve, 2)
                rec["total_amortized_seconds"] = round(base["amortized_gpu_seconds"] + base["repair_run_seconds"]
                                                       + solve, 2)
        if run and run["status"] == "ok":
            try:
                s, gt = score_solution(meta, run["solution"])
            except (KeyError, ValueError) as e:
                s, gt = {"feasible": 0, "msg": f"unscorable: {e}"}, ""
            rec.update(s)
            rec["gt_cost"] = gt
            if s.get("feasible"):
                rec["gap"] = 100 * ((gt - s["cost"]) if meta["problem"] == "mis" else (s["cost"] - gt)) / gt
            rec["within"] = int(solve_time(run) <= 1.1 * run["time_limit"] + 0.05)
        out_rows.append(rec)
    return out_rows


def metrics(recs: list[dict], within: bool = False) -> dict:
    n = len(recs)
    ok = [x for x in recs if x["success"] and (x["within"] or not within)]
    return {"n": n, "sr": len(ok) / n, "feasible": sum(x["feasible"] for x in recs) / n,
            "run_ok": sum(x["run_status"] == "ok" for x in recs) / n,
            "silent": sum(x["feasible"] and not x["success"] for x in recs) / n,
            "g_succ": sum(x["gap"] for x in ok) / len(ok) if ok else float("nan"),
            "pen_gap": (sum(x["gap"] for x in ok) + 100.0 * (n - len(ok))) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decode_tps", type=float, default=0.0, help="override the measured single-stream decode rate")
    ap.add_argument("--prefill_tps", type=float, default=0.0, help="override the prefill rate")
    ap.add_argument("--labels", choices=["meta", "source"], default="meta",
                    help="source: rebuild the labels from the test files instead of reading meta/")
    a = ap.parse_args()
    if a.labels == "meta" and not os.access(os.path.join(a.out, "meta"), os.R_OK | os.X_OK):
        raise SystemExit(f"{a.out}/meta is locked (data.py --lock_meta). Once every run has finished: "
                         f"chmod 700 {a.out}/meta")
    rows = [json.loads(ln) for ln in open(os.path.join(a.out, "instances.jsonl"))]
    with open(os.path.join(a.out, "config.json")) as fh:
        config = json.load(fh)
    runs, main = list(next(iter(config["budgets"].values()))), config.get("main", "natural")
    labels = runs + ["first"]
    amort = amortized_seconds(a.out)
    rates = llm_rates(a.out, a.decode_tps, a.prefill_tps)
    metas = source_metas(a.out, rows) if a.labels == "source" else None
    recs = [x for r in rows for x in rows_of(a.out, r, amort, labels, main, rates[:2], metas)]
    if not recs:
        raise SystemExit("nothing to score yet")
    tmp = os.path.join(a.out, f"scores.csv.{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    os.replace(tmp, os.path.join(a.out, "scores.csv"))
    scored = {x["uid"] for x in recs}
    run_text = "; ".join(f"{r} = {RUN_TEXT.get(r, 'a fixed budget of ' + r[:-1] + ' seconds')}" for r in runs)
    lines = ["# LLM two-stage baseline: scores", "",
             "SR = feasible and preference satisfied (DROVER's evaluator). g_succ = mean gap (%) to the label over "
             "successes; pen_gap counts failures as 100. silent = feasible but the preference fails. "
             f"Overall = mean over types. Runs: {run_text}; first = the round-0 program at the {main} budget "
             "(no repairs). SR(within) also requires the program to keep its budget "
             "(SOLVE_SECONDS <= 1.1 x budget + 0.05 s).", "",
             "Solvers: " + ", ".join(f"{p} = {s}" for p, s in config.get("solvers", {}).items()) + "."
             if config.get("solvers") else "Solvers: LKH (TSP), OR-Tools (CVRP), Gurobi (MIS).",
             f"Instances scored: {len(scored)} of {len(rows)}.", ""]
    for label in labels:
        sub = [x for x in recs if x["run"] == label]
        if not sub:
            continue
        lines += [f"## Run: {label}", "",
                  "| Set | CondType | n | SR | SR(within) | feasible | run_ok | silent | g_succ | pen_gap |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        groups = defaultdict(list)
        for x in sub:
            groups[(x["set"], x["ct"])].append(x)
        for s in sorted({x["set"] for x in sub}):
            types = sorted(ct for (s2, ct) in groups if s2 == s)
            for ct in types:
                m, mw = metrics(groups[(s, ct)]), metrics(groups[(s, ct)], within=True)
                lines.append(f"| {s} | {ct} | {m['n']} | {m['sr']:.3f} | {mw['sr']:.3f} | {m['feasible']:.3f} | "
                             f"{m['run_ok']:.3f} | {m['silent']:.3f} | {m['g_succ']:.2f} | {m['pen_gap']:.2f} |")
            per = [metrics(groups[(s, ct)]) for ct in types]
            per_w = [metrics(groups[(s, ct)], within=True) for ct in types]
            lines.append(f"| **{s}** | overall | {sum(m['n'] for m in per)} | "
                         f"**{sum(m['sr'] for m in per) / len(per):.3f}** | "
                         f"{sum(m['sr'] for m in per_w) / len(per_w):.3f} | "
                         f"{sum(m['feasible'] for m in per) / len(per):.3f} | "
                         f"{sum(m['run_ok'] for m in per) / len(per):.3f} | "
                         f"{sum(m['silent'] for m in per) / len(per):.3f} | | "
                         f"**{sum(m['pen_gap'] for m in per) / len(per):.2f}** |")
        lines.append("")
    main_rows = [x for x in recs if x["run"] == main]
    by_set = defaultdict(list)
    for x in main_rows:
        by_set[x["set"]].append(x)
    gen_status = Counter((x["set"], x["gen_status"]) for x in main_rows)
    lines += ["## Cost per instance", "",
              "llm = the instance's LLM seconds (under the job's load); amortized = GPU seconds per instance; "
              "solve = the program's SOLVE_SECONDS per run.", "",
              "| Set | n | calls | repairs | output tokens | prompt tokens | llm (s) | amortized GPU (s) | "
              "validation (s) | " + " | ".join(f"solve {r} (s)" for r in runs) + " |",
              "|---" * (9 + len(runs)) + "|"]

    def mean(v):
        v = [x for x in v if x not in ("", None)]
        return sum(v) / len(v) if v else float("nan")

    for s, sub in sorted(by_set.items()):
        solve = [mean([x["solve_seconds"] for x in recs if x["run"] == r and x["set"] == s]) for r in runs]
        lines.append(f"| {s} | {len(sub)} | {mean([x['llm_calls'] for x in sub]):.2f} | "
                     f"{mean([x['repairs'] for x in sub]):.2f} | {mean([x['completion_tokens'] for x in sub]):.0f} | "
                     f"{mean([x['prompt_tokens'] for x in sub]):.0f} | {mean([x['llm_seconds'] for x in sub]):.1f} | "
                     f"{mean([x['amortized_gpu_seconds'] for x in sub]):.1f} | "
                     f"{mean([x['validation_seconds'] for x in sub]):.1f} | "
                     + " | ".join(f"{v:.3f}" for v in solve) + " |")
    lines += ["", "## Runtime per instance, LLM included (seconds, means)", "",
              f"Pipeline time if the instance ran alone: LLM (estimated from tokens at {rates[0]:.0f} tokens/s "
              f"single-stream decode, from {rates[2]} one-request log windows, and >= {rates[1]:.0f} tokens/s prefill) "
              "+ repair runs (validation runs of the failed programs) + solve. `first` = round 0's LLM time + its "
              "solve, no repairs. Amortized = with the LLM time replaced by GPU time per instance when many "
              "instances share the GPU.", "",
              "| Set | LLM | LLM amortized | repair runs | " + " | ".join(f"total {r}" for r in runs)
              + " | total first | " + " | ".join(f"amortized total {r}" for r in runs) + " |",
              "|---" * (4 + 2 * len(runs) + 1) + "|"]
    for s, sub in sorted(by_set.items()):
        tot = [mean([x["total_seconds"] for x in recs if x["run"] == r and x["set"] == s]) for r in runs + ["first"]]
        am = [mean([x["total_amortized_seconds"] for x in recs if x["run"] == r and x["set"] == s]) for r in runs]
        lines.append(f"| {s} | {mean([x['llm_seq_seconds'] for x in sub]):.1f} | "
                     f"{mean([x['amortized_gpu_seconds'] for x in sub]):.1f} | "
                     f"{mean([x['repair_run_seconds'] for x in sub]):.1f} | " + " | ".join(f"{v:.1f}" for v in tot)
                     + " | " + " | ".join(f"{v:.1f}" for v in am) + " |")
    lines += ["", "Generation status: " + ", ".join(f"{s}:{g}={n}" for (s, g), n in sorted(gen_status.items()))]
    tmp = os.path.join(a.out, f"summary.md.{os.getpid()}")
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, os.path.join(a.out, "summary.md"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
