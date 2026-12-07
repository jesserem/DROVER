"""One instance through AFL: problem description -> code generation -> solution derivation, with the buffer off.

This is upstream AFL's main.py per-file flow (main.py:86-150) for a single file. Differences:
- No buffer: vrp_meta.json is never read or written, so every instance gets its own description and code.
- Loop caps (pcond/afl_ext.py). A failed run after the last repair ends the instance as `fail_run`.
- The program must also print its routes. A missing or unreadable `best_solution` line, or node IDs that are not
  in the .vrp file, is an error for AFL's repair loop, like AFL's own missing-cost message. This is a format
  check against the .vrp file only; nothing here knows the preference's type, its formal constraint or a label.
- Each repair starts from the current code (main.py:145 passed the first version every time).
- The program's random generators are seeded.

Run it with the work directory as cwd (pcond/run.py does): it writes code/, llm_calls.jsonl and result.json there.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback

AFL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Upstream AFL (describe.py, code_generation.py, ...), cloned and patched by ../setup.sh
AFL_UPSTREAM = os.environ.get("AFL_UPSTREAM") or os.path.join(AFL_DIR, "upstream")
sys.path.insert(0, AFL_DIR)
sys.path.insert(0, AFL_UPSTREAM)
# llm_backend reads its log paths at import
os.environ.setdefault("AFL_LLM_LOG", os.path.abspath("llm_calls.jsonl"))

from describe import describe_vrp  # noqa: E402
from code_generation import code_gen  # noqa: E402
from complete_code_revise import revise_code  # noqa: E402
from pcond import afl_ext  # noqa: E402
from pcond.llm_backend import LLMError  # noqa: E402

SEEDED = os.path.join(AFL_DIR, "pcond", "seeded_exec.py")
# Memory cap per generated program (address space). One program that allocated far beyond this took the whole job
# down (the OOM killer stopped vLLM). With the cap it fails on its own with a
# MemoryError, which AFL's repair loop sees like any other crash. Normal solvers need well under 1 GB at n = 1000.
SOLVER_MEM_BYTES = int(float(os.environ.get("AFL_SOLVER_MEM_GB", "8")) * 2**30)


def _limit_memory():
    resource.setrlimit(resource.RLIMIT_AS, (SOLVER_MEM_BYTES, SOLVER_MEM_BYTES))
_BEST = re.compile(r"the process is successful, the best cost is (\d+(\.\d+)?)")
_INIT = re.compile(r"the initial process is successful, the initial cost is (\d+(\.\d+)?)")


def file_ids(vrp_path: str) -> set[int]:
    """Node ids of the instance file's NODE_COORD_SECTION."""
    ids, inside = set(), False
    for line in open(vrp_path):
        t = line.split()
        if not t:
            continue
        if t[0] == "NODE_COORD_SECTION":
            inside = True
        elif inside and re.fullmatch(r"-?\d+", t[0]) and len(t) >= 3:
            ids.add(int(t[0]))
        elif inside:
            inside = False
    return ids


def parse_solution(stdout: str, valid: set[int]):
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip().startswith("best_solution:")]
    if not lines:
        return None, ("cannot find 'best_solution: ' in output; after the best cost line the program must print "
                      "`best_solution: ` followed by `json.dumps(best_solution)` (the list of routes).")
    try:
        sol = json.loads(lines[-1].split(":", 1)[1])
    except ValueError as e:
        return None, f"the best_solution line is not valid JSON ({e}); print `json.dumps(best_solution)`."
    if isinstance(sol, list) and sol and all(isinstance(x, int) for x in sol):
        sol = [sol]
    if not (isinstance(sol, list) and sol and all(isinstance(r, list) and all(isinstance(x, int) for x in r)
                                                  for r in sol)):
        return None, "best_solution must be a list of routes, each a list of integer node IDs."
    bad = sorted({x for r in sol for x in r} - valid)
    if bad:
        return None, (f"best_solution contains node IDs that are not in the .vrp file: {bad[:10]}; print the node "
                      f"IDs of the .vrp file, not list indices.")
    return sol, None


def run_program(code_file, vrp, iterations, timeout, seed, valid):
    t0 = time.time()
    cmd = [sys.executable, "-P", SEEDED, str(seed), code_file, "--path", vrp, "--iteration", str(iterations)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, preexec_fn=_limit_memory)
    except subprocess.TimeoutExpired:
        return {"ok": False, "seconds": round(time.time() - t0, 2),
                "error": f"time out: the program did not finish within {timeout} seconds."}
    out = {"seconds": round(time.time() - t0, 2)}
    stdout, stderr = r.stdout.strip(), r.stderr.strip()
    if r.returncode != 0:  # AFL's message (main.py:19-23)
        return {**out, "ok": False, "error": stdout[:5000] + stderr[:5000]}
    m1, m2 = _BEST.search(stdout), _INIT.search(stdout)
    if not (m1 and m2):  # AFL's message (main.py:38)
        return {**out, "ok": False,
                "error": "cannot find 'the process is successful, the best cost is' in output. Full stdout:\n"
                         + stdout[:5000]}
    sol, err = parse_solution(stdout, valid)
    if err:
        return {**out, "ok": False, "error": err + " Full stdout:\n" + stdout[-3000:]}
    return {**out, "ok": True, "best_cost": float(m1.group(1)), "initial_cost": float(m2.group(1)),
            "best_solution": sol}


def llm_summary(path):
    calls = [json.loads(ln) for ln in open(path)] if os.path.exists(path) else []
    by_agent = {}
    for c in calls:
        agent = c["tag"].split(":", 1)[-1]
        a = by_agent.setdefault(agent, {"calls": 0, "completion_tokens": 0})
        a["calls"] += 1
        a["completion_tokens"] += c.get("completion_tokens") or 0
    return {"calls": len(calls),
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
            "seconds": round(sum(c["seconds"] for c in calls), 1),
            "truncated": sum(c.get("finish_reason") == "length" for c in calls),
            "by_agent": by_agent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vrp", default="instance.vrp")
    ap.add_argument("--iterations", default="500,2000",
                    help="T values; the first is used in AFL's derivation loop (main.py default 500)")
    ap.add_argument("--run_timeout", type=float, default=100, help="seconds per derivation run (main.py: 50)")
    ap.add_argument("--final_timeout", type=float, default=900, help="seconds per run at the other T values")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    iters = [int(t) for t in a.iterations.split(",")]
    vrp = os.path.abspath(a.vrp)
    valid = file_ids(vrp)
    res = {"status": None, "times": {}, "runs": {}, "repairs": 0}
    t0 = time.time()
    try:
        _, desc, cons, name, inp, outp, obj, _ = describe_vrp(vrp, vrp_list=[])
        res["description"] = {"problem_desc": desc, "constraints": cons, "specific_name": name,
                              "input_def": inp, "output_def": outp, "objective": obj}
        res["times"]["describe"] = round(time.time() - t0, 1)
        if not (desc and cons and name and inp):
            res["status"] = "fail_description"
            return
        t1 = time.time()
        code_file = code_gen(vrp, desc, cons, name, inp, outp, obj)
        res["times"]["codegen"] = round(time.time() - t1, 1)
        if not os.path.exists(code_file):
            res["status"] = "fail_codegen"
            return
        res["code_file"] = os.path.relpath(code_file)
        # solution derivation (main.py:138-147), at the first T
        t2 = time.time()
        for attempt in range(afl_ext.MAX_RUN_REPAIRS + 1):
            run = run_program(code_file, vrp, iters[0], a.run_timeout, a.seed, valid)
            if run["ok"]:
                break
            if attempt == afl_ext.MAX_RUN_REPAIRS:
                afl_ext.cap_hit("run_repairs")
                break
            code = open(code_file, encoding="utf-8").read()
            revise_code(vrp, desc, cons, name, inp, outp, obj, code, run["error"])
            res["repairs"] += 1
        res["times"]["derivation"] = round(time.time() - t2, 1)
        res["runs"][str(iters[0])] = run
        if not run["ok"]:
            res["status"] = "fail_run"
            return
        for t in iters[1:]:
            res["runs"][str(t)] = run_program(code_file, vrp, t, a.final_timeout, a.seed, valid)
        res["status"] = "ok"
    except LLMError as e:
        res["status"], res["error"] = "fail_llm", str(e)
    except Exception:
        res["status"], res["error"] = "fail_exception", traceback.format_exc()[-3000:]
    finally:
        res["times"]["total"] = round(time.time() - t0, 1)
        res["stats"] = dict(afl_ext.STATS)
        res["llm"] = llm_summary(os.environ["AFL_LLM_LOG"])
        with open("result.json", "w") as f:
            json.dump(res, f, indent=1)
        print("RESULT", res["status"], json.dumps(res["times"]))


if __name__ == "__main__":
    main()
