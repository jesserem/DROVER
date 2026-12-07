"""Run AFL on the instances of a run directory (made by pcond.data), several at a time.

Each instance runs as its own process (pcond.run_instance) with its work directory as cwd, so AFL's cwd-relative
code/ folder cannot clash. Instances that already have a result.json are skipped (resume). The LLM server must be
up (pcond/slurm/afl_run.slurm starts it).

Timing: <out>/timing/<job>[_shard].json records this AFL phase (after the server is up): its start, the time of the
latest finished instance, the instances it finished and the GPUs it had. pcond.score turns it into the amortized
GPU time per instance, next to each instance's own wall time. The file is rewritten after every instance, so a job
that hits its time limit still leaves a usable record.

  python -P -m pcond.run --out <run dir> [--workers 16] [--uids a,b] [--sets tsp500] [--shard i/k] [--rerun]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# llm_baselines/afl, which holds pcond/; run_instance adds upstream AFL ($AFL_UPSTREAM, default afl/upstream)
AFL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_one(work: str, a) -> str:
    for stale in ("code", "llm_calls.jsonl", "llm_transcript.jsonl", "result.json", "afl.log"):
        p = os.path.join(work, stale)
        shutil.rmtree(p) if os.path.isdir(p) else (os.path.exists(p) and os.remove(p))
    env = {**os.environ, "PYTHONPATH": AFL_DIR, "PYTHONUNBUFFERED": "1",
           "AFL_LLM_LOG": os.path.join(work, "llm_calls.jsonl"), "AFL_LLM_SEED": str(a.seed)}
    if a.transcript:
        env["AFL_LLM_TRANSCRIPT"] = os.path.join(work, "llm_transcript.jsonl")
    cmd = [sys.executable, "-P", "-m", "pcond.run_instance", "--vrp", "instance.vrp", "--iterations", a.iterations,
           "--run_timeout", str(a.run_timeout), "--final_timeout", str(a.final_timeout), "--seed", str(a.seed)]
    with open(os.path.join(work, "afl.log"), "w") as log:
        try:
            subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=a.instance_timeout)
        except subprocess.TimeoutExpired:
            pass
    rp = os.path.join(work, "result.json")
    if not os.path.exists(rp):  # killed by the instance timeout, or crashed before writing
        with open(rp, "w") as f:
            json.dump({"status": "fail_timeout", "times": {"total": a.instance_timeout}}, f)
    return json.load(open(rp))["status"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--uids", default="", help="comma-separated subset")
    ap.add_argument("--sets", default="", help="comma-separated sets (e.g. tsp500); applied before --shard")
    ap.add_argument("--shard", default="", help="i/k: run only shard i of k (separate 1-GPU jobs, one server each)")
    ap.add_argument("--rerun", action="store_true", help="also rerun instances that have a result.json")
    ap.add_argument("--iterations", default="500,2000")
    ap.add_argument("--run_timeout", type=float, default=100)
    ap.add_argument("--final_timeout", type=float, default=900)
    ap.add_argument("--instance_timeout", type=float, default=4 * 3600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transcript", type=int, default=1, help="keep every prompt and reply (llm_transcript.jsonl)")
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(os.path.join(a.out, "instances.jsonl"))]
    if a.uids:
        keep = set(a.uids.split(","))
        rows = [r for r in rows if r["uid"] in keep]
    if a.sets:
        keep = set(a.sets.split(","))
        rows = [r for r in rows if r["set"] in keep]
    if a.shard:  # i/k: every k-th instance from i, so each shard gets a mix of the types (and sets)
        i, k = map(int, a.shard.split("/"))
        rows = rows[i::k]
    todo = [r for r in rows if a.rerun or not os.path.exists(os.path.join(a.out, "work", r["uid"], "result.json"))]
    print(f"{len(todo)} of {len(rows)} instances to run, {a.workers} at a time", flush=True)
    t0, status = time.time(), Counter()
    job = os.environ.get("SLURM_JOB_ID", "local")
    tdir = os.path.join(a.out, "timing")
    os.makedirs(tdir, exist_ok=True)
    tpath = os.path.join(tdir, job + (f"_{a.sets.replace(',', '+')}" if a.sets else "")
                         + (f"_shard{a.shard.replace('/', 'of')}" if a.shard else "") + ".json")
    timing = {"job": job, "sets": a.sets, "shard": a.shard, "host": socket.gethostname(), "workers": a.workers,
              "gpus": int(os.environ.get("AFL_GPUS", "1")), "start": t0, "end": t0, "instances": [], "statuses": {}}

    def save_timing():
        with open(tpath + ".tmp", "w") as f:
            json.dump(timing, f)
        os.replace(tpath + ".tmp", tpath)

    save_timing()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_one, os.path.join(a.out, "work", r["uid"]), a): r["uid"] for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            status[st] += 1
            timing["end"] = time.time()
            timing["instances"].append(futs[fut])
            timing["statuses"] = dict(status)
            save_timing()
            print(f"[{i}/{len(todo)}] {futs[fut]} {st}  ({(time.time() - t0) / 60:.1f} min; {dict(status)})",
                  flush=True)


if __name__ == "__main__":
    main()
