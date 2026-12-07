"""Score AFL's final routes with DROVER's evaluator, once, after all runs.

Per instance and T:
- base feasibility: TSP, one closed tour over every node exactly once; CVRP, `cvrp_check_feasibility`
  (every customer once, capacity per route);
- the preference: `eval_cond` (TSP) / `eval_cvrp_cond` (CVRP, after `cvrp_align_direction`, as in the CVRP test
  step) with the instance's NodeIdx;
- cost from the coordinates (not AFL's printed cost) and the gap to the line's label route.
success = feasible and the preference holds. A failed pipeline, run or infeasible route scores 0 (penalized gap 100).

Runtime, two numbers per instance:
- wall_seconds: the instance's own wall time, first description call to last solver run. With many instances sharing
  one GPU this includes waiting for the others' requests (latency under the run's load).
- amortized_seconds: the GPU time per instance. A job's AFL phase (pcond.run's timing file) times its GPUs is split
  over the instances it finished in proportion to their LLM seconds (a job mixes sizes, and a TSP-1000 instance uses
  far more of the GPU than a TSP-50 one). Blank for runs without a timing file.

  python -m pcond.score --out <run dir> [--iterations 500,2000]   (writes scores.csv and summary.md there)
Run it where the drover package imports (its Cython extension built; see the README).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

# the repository root, for drover and llm_baselines.common (this module runs as pcond.score)
REPO = os.environ.get("DROVER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)

# score_tsp / score_cvrp are shared with the two-stage baseline
from llm_baselines.common.routing_score import score_cvrp, score_tsp


def amortized_times(out_dir: str) -> dict:
    """uid -> amortized GPU seconds, from the timing files of pcond.run (see the module docstring)."""
    res = {}
    for f in sorted(os.listdir(os.path.join(out_dir, "timing"))) if os.path.isdir(os.path.join(out_dir, "timing")) else []:
        if not f.endswith(".json"):
            continue
        t = json.load(open(os.path.join(out_dir, "timing", f)))
        gpu_s = (t["end"] - t["start"]) * t.get("gpus", 1)
        llm = {}
        for uid in t["instances"]:
            rp = os.path.join(out_dir, "work", uid, "result.json")
            llm[uid] = json.load(open(rp)).get("llm", {}).get("seconds", 0) if os.path.exists(rp) else 0
        total = sum(llm.values())
        for uid, v in llm.items():
            res[uid] = gpu_s * (v / total if total else 1 / len(llm))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", default="500,2000")
    a = ap.parse_args()
    iters = a.iterations.split(",")
    rows = [json.loads(ln) for ln in open(os.path.join(a.out, "instances.jsonl"))]
    amortized = amortized_times(a.out)
    out, not_run = [], 0
    for r in rows:
        meta = json.load(open(os.path.join(a.out, "meta", f"{r['uid']}.json")))
        rp = os.path.join(a.out, "work", r["uid"], "result.json")
        if not os.path.exists(rp):  # not run yet (another shard, or still to come); not counted as a failure
            not_run += 1
            continue
        res = json.load(open(rp))
        llm = res.get("llm", {})
        for t in iters:
            run = res.get("runs", {}).get(t)
            rec = {"uid": r["uid"], "set": r["set"], "ct": r["ct"], "T": t, "status": res["status"],
                   "run_ok": int(bool(run and run.get("ok"))), "feasible": 0, "success": 0, "score": 0.0,
                   "cost": "", "gt_cost": "", "gap": "", "msg": "",
                   "llm_calls": llm.get("calls", 0), "completion_tokens": llm.get("completion_tokens", 0),
                   "prompt_tokens": llm.get("prompt_tokens", 0), "llm_seconds": llm.get("seconds", 0),
                   "wall_seconds": res.get("times", {}).get("total", 0), "repairs": res.get("repairs", 0),
                   "run_seconds": run.get("seconds", "") if run else "",
                   "amortized_seconds": amortized.get(r["uid"], ""),
                   "caps": ";".join(k for k in res.get("stats", {}) if k.startswith("cap_"))}
            if rec["run_ok"]:
                try:
                    s, gt_cost = (score_tsp if meta["problem"] == "tsp" else score_cvrp)(meta, run["best_solution"])
                except (KeyError, ValueError) as e:
                    s, gt_cost = {"feasible": 0, "msg": f"unscorable: {e}"}, ""
                rec.update(s)
                rec["gt_cost"] = gt_cost
                if s.get("feasible"):
                    rec["gap"] = 100 * (s["cost"] - gt_cost) / gt_cost
            out.append(rec)
    with open(os.path.join(a.out, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def summarize(recs):
        n = len(recs)
        succ = [x for x in recs if x["success"]]
        return {"n": n, "sr": sum(x["success"] for x in recs) / n,
                "feasible": sum(x["feasible"] for x in recs) / n,
                "run_ok": sum(x["run_ok"] for x in recs) / n,
                "g_succ": sum(x["gap"] for x in succ) / len(succ) if succ else float("nan"),
                "pen_gap": sum(x["gap"] if x["success"] else 100.0 for x in recs) / n}

    lines = ["# AFL on PCond: scores", "",
             "SR = feasible and preference satisfied (DROVER's evaluator). g_succ = mean gap (%) to the label route "
             "over successful instances; pen_gap counts failures as 100. run_ok = the pipeline produced a route.", ""]
    for t in iters:
        lines += [f"## T = {t}", "", "| Set | CondType | n | SR | feasible | run_ok | g_succ | pen_gap |",
                  "|---|---|---|---|---|---|---|---|"]
        groups = defaultdict(list)
        for x in out:
            if x["T"] == t:
                groups[(x["set"], x["ct"])].append(x)
                groups[(x["set"], "all")].append(x)
        for (s, ct), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            m = summarize(recs)
            lines.append(f"| {s} | {ct} | {m['n']} | {m['sr']:.3f} | {m['feasible']:.3f} | {m['run_ok']:.3f} | "
                         f"{m['g_succ']:.2f} | {m['pen_gap']:.2f} |")
        lines.append("")
    first = [x for x in out if x["T"] == iters[0]]
    n = len(first)
    stat = defaultdict(int)
    for x in first:
        stat[x["status"]] += 1
    lines += ["## Cost per instance", "",
              f"- status: {dict(stat)}; not run yet (not scored): {not_run}",
              f"- LLM calls: mean {sum(x['llm_calls'] for x in first) / n:.1f}, "
              f"max {max(x['llm_calls'] for x in first)}",
              f"- completion tokens: mean {sum(x['completion_tokens'] for x in first) / n:.0f}, "
              f"max {max(x['completion_tokens'] for x in first)}; prompt tokens: mean "
              f"{sum(x['prompt_tokens'] for x in first) / n:.0f}",
              f"- wall time: mean {sum(x['wall_seconds'] for x in first) / n / 60:.1f} min, "
              f"max {max(x['wall_seconds'] for x in first) / 60:.1f} min",
              f"- runtime repairs: mean {sum(x['repairs'] for x in first) / n:.2f}; "
              f"instances with a cap hit: {sum(bool(x['caps']) for x in first)}"]
    lines += ["", "## Runtime per instance (T = " + iters[0] + " row)", "",
              "wall = the instance's own wall time (latency under the run's load); amortized = GPU time per instance "
              "(AFL phase x GPUs, split by LLM seconds); solver = seconds of the generated program's runs.", "",
              "| Set | n | wall mean (min) | wall median (min) | wall max (min) | amortized mean (s) | calls mean | "
              "output tokens mean | prompt tokens mean | solver mean (s) |", "|---|---|---|---|---|---|---|---|---|---|"]
    by_set = defaultdict(list)
    for x in first:
        by_set[x["set"]].append(x)
        by_set["all"].append(x)
    for s_, recs in sorted(by_set.items()):
        wall = sorted(x["wall_seconds"] for x in recs)
        am = [x["amortized_seconds"] for x in recs if x["amortized_seconds"] != ""]
        sol = [x["run_seconds"] for x in recs if x["run_seconds"] != ""]
        lines.append(f"| {s_} | {len(recs)} | {sum(wall) / len(wall) / 60:.1f} | {wall[len(wall) // 2] / 60:.1f} | "
                     f"{wall[-1] / 60:.1f} | {(sum(am) / len(am)) if am else float('nan'):.1f} | "
                     f"{sum(x['llm_calls'] for x in recs) / len(recs):.1f} | "
                     f"{sum(x['completion_tokens'] for x in recs) / len(recs):.0f} | "
                     f"{sum(x['prompt_tokens'] for x in recs) / len(recs):.0f} | "
                     f"{(sum(sol) / len(sol)) if sol else float('nan'):.1f} |")
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
