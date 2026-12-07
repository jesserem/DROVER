"""Stage 2: run each instance's final program with the official budgets, on dedicated cores.

Per instance with a program (work/<uid>/gen.json, from generate.py), one run per budget in config.json:
- natural: the label pipeline's budget for the set (common.SETS);
- drover: DROVER's time per instance at T_s = 25, the matched-time setting;
- <N>s: a fixed budget of N seconds;
- first: the round-0 program with the main run's budget, when the final program came from a repair (otherwise the
  main run is also the first one), for the numbers without repairs.
Each run records its host, as jobs on different CPU partitions can share a run (--sets / --shard).
Each run is pinned to cores of its own: one for LKH and OR-Tools, --gurobi_threads for Gurobi (MIS). When a job has
both, the Gurobi runs get --gurobi_cores of its cores (default half). Nothing
here checks the preference; score.py does, once, afterwards. Results: work/<uid>/runs/<label>/result.json. Runs
that have one are skipped, so a resubmission resumes. A run that fails on the Gurobi licence is not recorded, and
the job exits with status 3. (--mis_threads and --mis_cores are the flags' earlier names.)

  python -P -m llm_baselines.two_stage.execute --out <run dir> [--labels <runs>,first] [--sets ...] [--shard i/k]
      [--gurobi_threads 4] [--gurobi_cores 0]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_baselines.two_stage import runner
from llm_baselines.two_stage.common import solver_of


def tasks_of(row: dict, out: str, budgets: dict, main: str, labels) -> list[dict]:
    work = os.path.join(out, "work", row["uid"])
    gp = os.path.join(work, "gen.json")
    if not os.path.exists(gp):
        return []
    gen = json.load(open(gp))
    if gen.get("final_round") is None:
        return []
    final = os.path.join(work, f"r{gen['final_round']}", "program.py")
    progs = {lab: (final, secs) for lab, secs in budgets.items()}
    if gen["final_round"] != 0 and gen.get("first_round") == 0:
        progs["first"] = (os.path.join(work, "r0", "program.py"), budgets[main])
    return [{"uid": row["uid"], "problem": row["problem"], "solver": solver_of(row), "label": lab,
             "program": progs[lab][0], "time_limit": progs[lab][1], "instance": os.path.join(work, "instance.json"),
             "run_dir": os.path.join(work, "runs", lab)}
            for lab in labels if lab in progs and not os.path.exists(os.path.join(work, "runs", lab, "result.json"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="", help="runs to do (default: every run in config.json, and first)")
    ap.add_argument("--sets", default="")
    ap.add_argument("--uids", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--gurobi_threads", "--mis_threads", type=int, default=4, help="threads (and cores) per Gurobi run")
    ap.add_argument("--gurobi_cores", "--mis_cores", type=int, default=0,
                    help="cores for Gurobi runs next to LKH/OR-Tools runs (0 = half)")
    ap.add_argument("--gurobi_probe", type=int, default=1, help="skip the Gurobi runs if no Gurobi session opens")
    a = ap.parse_args()
    with open(os.path.join(a.out, "config.json")) as fh:
        config = json.load(fh)
    budgets, main = config["budgets"], config.get("main", "natural")
    rows = [json.loads(ln) for ln in open(os.path.join(a.out, "instances.jsonl"))]
    if a.sets:
        rows = [r for r in rows if r["set"] in set(a.sets.split(","))]
    if a.uids:
        rows = [r for r in rows if r["uid"] in set(a.uids.split(","))]
    if a.shard:
        i, k = map(int, a.shard.split("/"))
        rows = rows[i::k]
    labels = a.labels.split(",") if a.labels else list(next(iter(budgets.values()))) + ["first"]
    tasks = [t for r in rows for t in tasks_of(r, a.out, budgets[r["set"]], main, labels)]
    grb = [t for t in tasks if t["solver"] == "gurobi"]
    single = [t for t in tasks if t["solver"] != "gurobi"]  # LKH and OR-Tools: one core each
    cores = sorted(os.sched_getaffinity(0))
    err = runner.probe_gurobi() if grb and a.gurobi_probe else None
    if err:
        print(f"Gurobi is not usable; the {len(grb)} Gurobi runs are skipped:\n{err}", flush=True)
        grb = []
    n_grb = (a.gurobi_cores or len(cores) // 2 if single else len(cores)) if grb else 0
    threads = max(1, min(a.gurobi_threads, n_grb))
    grb_pool, single_pool = runner.CorePool(cores[:n_grb]), runner.CorePool(cores[n_grb:])
    print(f"{len(single)} LKH/OR-Tools runs on {len(cores) - n_grb} cores, {len(grb)} Gurobi runs on {n_grb} cores "
          f"({threads} threads each)", flush=True)
    t0, status, license_fail = time.time(), Counter(), 0

    def one(t, pool, k):
        with pool.take(k) as got:
            return runner.run(t["program"], t["problem"], t["instance"], t["run_dir"], t["time_limit"],
                              solver=t["solver"], cores=got, threads=k)

    with ThreadPoolExecutor(max(1, len(cores) - n_grb)) as ex_s, ThreadPoolExecutor(max(1, n_grb // threads)) as ex_g:
        futs = {ex_s.submit(one, t, single_pool, 1): t for t in single}
        futs.update({ex_g.submit(one, t, grb_pool, threads): t for t in grb})
        for n, fut in enumerate(as_completed(futs), 1):
            t, res = futs[fut], fut.result()
            if res["status"] == "license":  # not the program's fault: leave it for a resubmission
                license_fail += 1
                shutil.rmtree(t["run_dir"], ignore_errors=True)
            status[f"{t['label']}/{res['status']}"] += 1
            if n % 50 == 0 or n == len(futs):
                print(f"[{n}/{len(futs)}] {(time.time() - t0) / 60:.1f} min; {dict(sorted(status.items()))}",
                      flush=True)
    if license_fail:
        print(f"{license_fail} Gurobi runs failed on the licence and were not recorded; resubmit to run them.")
        sys.exit(3)


if __name__ == "__main__":
    main()
