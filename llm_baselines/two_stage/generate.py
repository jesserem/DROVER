"""Stage 1: the LLM writes the requirement into the base program, one conversation per instance.

Round 0 sends the base prompt (prompts.py). The program in the reply runs once on its instance with
the main run's budget (at most the validation cap) and its output is checked against the base problem only (runner.py,
validate.py). A reply without a program is sampled again with a new seed; a program that crashes, runs over its
time, prints no solution or an invalid one gets that message back in the same conversation (prompts.REPAIR), at
most --max_repairs times. The last round with a program is final; execute.py runs it with the official budgets.
Nothing here reads meta/: CondType, Extra, the label and our predicate stay out of the loop (PCond-CO, Def. 1).

Per instance: work/<uid>/r<k>/{messages.json, reply.json, program.py, validation/} and work/<uid>/gen.json.
Instances with a gen.json are skipped (resume), except LLM or harness failures. Any number of jobs, on any GPU
partitions, can work on one run at once: an instance is claimed first (work/<uid>/claim, class Claims), so each is
generated once, and the claims of jobs that ended are taken over. The validation runs use the budget of the run's
main run (config.json), capped at its validation_cap. The phase's GPU time goes to timing/gen_<job>[...].json, which
score.py splits over the instances (amortized GPU time, as in AFL's adapter).
Instances whose base program uses Gurobi (MIS) need a working Gurobi licence for their validation runs; without one
they are left for a later run.

  python -P -m llm_baselines.two_stage.generate --out <run dir> --base_url http://127.0.0.1:PORT/v1 --model <served name>
      [--workers 128] [--max_repairs 2] [--cores 12] [--gurobi_threads 1] [--sets tsp,cvrp] [--shard i/k]
      [--no_validate]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_baselines.two_stage import prompts, runner
from llm_baselines.two_stage.common import solver_of
from llm_baselines.two_stage.llm import Client, LLMError

_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)


def extract_code(text: str) -> str | None:
    """The longest fenced code block of the reply (the complete program the prompt asks for)."""
    blocks = [b for b in _BLOCK.findall(text or "") if b.strip()]
    return max(blocks, key=len).strip() + "\n" if blocks else None


def seed_of(uid: str, k: int) -> int:
    return int(hashlib.sha256(f"{uid}:{k}".encode()).hexdigest()[:8], 16)


def _dump(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def process(row: dict, a, client: Client, cores: runner.CorePool, seats, budgets: dict, validate: bool) -> dict:
    uid, problem, solver = row["uid"], row["problem"], solver_of(row)
    work = os.path.join(a.out, "work", uid)
    for stale in glob.glob(os.path.join(work, "r[0-9]*")):  # an interrupted earlier attempt
        shutil.rmtree(stale)
    inst_path = os.path.join(work, "instance.json")
    with open(inst_path) as fh:
        inst = json.load(fh)
    with open(os.path.join(work, "sentence.txt")) as fh:
        sentence = fh.read()
    base = prompts.base_messages(problem, sentence, inst, solver)
    messages, vbudget = base, min(budgets[row["set"]][a.main], a.validation_cap)
    rec = {"uid": uid, "status": None, "final_round": None, "first_round": None, "rounds": []}
    t0 = time.time()
    try:
        for k in range(a.max_repairs + 1):
            rdir = os.path.join(work, f"r{k}")
            os.makedirs(rdir)
            _dump(os.path.join(rdir, "messages.json"), messages)
            reply = client.chat(messages, seed=seed_of(uid, k))
            _dump(os.path.join(rdir, "reply.json"), reply)
            rnd = {"round": k, **{f: reply[f] for f in ("finish_reason", "prompt_tokens", "completion_tokens",
                                                        "seconds")}}
            rec["rounds"].append(rnd)
            code = extract_code(reply["content"])
            if code is None:  # nothing to run: the same conversation is sampled again
                rnd["status"] = "no_code"
                continue
            prog = os.path.join(rdir, "program.py")
            with open(prog, "w") as fh:
                fh.write(code)
            rec["final_round"] = k
            if rec["first_round"] is None and k == 0:
                rec["first_round"] = 0
            if not validate:
                rnd["status"] = "unvalidated"
                break
            k = min(a.gurobi_threads, a.cores) if solver == "gurobi" else 1
            with cores.take(k) as got:
                v = runner.run(prog, problem, inst_path, os.path.join(rdir, "validation"), vbudget, solver=solver,
                               cores=got, threads=k, seats=seats)
            rnd["status"], rnd["validation_seconds"] = v["status"], v["wall_seconds"]
            if v["status"] in ("ok", "license"):  # a licence failure is ours, not the program's: no repair
                break
            if k < a.max_repairs:
                messages = prompts.repair_messages(base, reply["content"], vbudget, v["error"])
        rec["status"] = "ok" if rec["final_round"] is not None else "no_code"
    except LLMError as e:
        rec["status"], rec["error"] = "fail_llm", str(e)
    except Exception:
        rec["status"], rec["error"] = "fail_exception", traceback.format_exc()[-3000:]
    rounds = rec["rounds"]
    rec.update(wall_seconds=round(time.time() - t0, 2), llm_calls=len(rounds),
               llm_seconds=round(sum(r["seconds"] for r in rounds), 2),
               prompt_tokens=sum(r["prompt_tokens"] or 0 for r in rounds),
               completion_tokens=sum(r["completion_tokens"] or 0 for r in rounds),
               validation_seconds=round(sum(r.get("validation_seconds", 0) for r in rounds), 2),
               repairs=sum(r.get("status") not in (None, "no_code", "ok", "license", "unvalidated")
                           for r in rounds[:-1]),
               truncated=sum(r["finish_reason"] == "length" for r in rounds))
    _dump(os.path.join(work, "gen.json"), rec)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True, help="the served model name")
    ap.add_argument("--workers", type=int, default=128, help="instances in flight")
    ap.add_argument("--max_repairs", type=int, default=2)
    ap.add_argument("--max_tokens", type=int, default=30000, help="per reply, thought included")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--cores", type=int, default=max(1, len(os.sched_getaffinity(0)) - 4),
                    help="cores for validation runs (the rest is left to the LLM server)")
    ap.add_argument("--gurobi_seats", type=int, default=0, help="cap on concurrent Gurobi runs (0 = none)")
    ap.add_argument("--gurobi_threads", type=int, default=1,
                    help="threads (and cores) per Gurobi validation run (execute.py's official runs use 4)")
    ap.add_argument("--no_validate", action="store_true", help="take the first program as final (no repairs)")
    ap.add_argument("--sets", default="", help="comma-separated subset of the run's sets")
    ap.add_argument("--uids", default="", help="comma-separated subset")
    ap.add_argument("--shard", default="", help="i/k: every k-th instance from i")
    a = ap.parse_args()
    with open(os.path.join(a.out, "config.json")) as fh:
        config = json.load(fh)
    a.validation_cap, a.main = config["validation_cap"], config.get("main", "natural")
    rows = [json.loads(ln) for ln in open(os.path.join(a.out, "instances.jsonl"))]
    if a.sets:
        rows = [r for r in rows if r["set"] in set(a.sets.split(","))]
    if a.uids:
        rows = [r for r in rows if r["uid"] in set(a.uids.split(","))]
    if a.shard:
        i, k = map(int, a.shard.split("/"))
        rows = rows[i::k]
    validate = not a.no_validate
    seats = None
    if validate and any(solver_of(r) == "gurobi" for r in rows):
        err = runner.probe_gurobi()
        if err:
            print(f"Gurobi is not usable, so its instances are left for a later run:\n{err}", flush=True)
            rows = [r for r in rows if solver_of(r) != "gurobi"]
        elif a.gurobi_seats:
            seats = runner.GurobiSeats(a.gurobi_seats)
    def done(uid):  # an LLM or harness failure (e.g. the server died) is redone by a resubmission
        p = os.path.join(a.out, "work", uid, "gen.json")
        return os.path.exists(p) and json.load(open(p))["status"] not in ("fail_llm", "fail_exception")

    client = Client(a.base_url, a.model, max_tokens=a.max_tokens, thinking=bool(a.thinking))
    cores = runner.CorePool(sorted(os.sched_getaffinity(0))[-a.cores:])
    job = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    claims = Claims(a.out, job)
    os.makedirs(os.path.join(a.out, "timing"), exist_ok=True)
    tpath = os.path.join(a.out, "timing", f"gen_{job}" + (f"_{a.sets.replace(',', '+')}" if a.sets else "")
                         + (f"_shard{a.shard.replace('/', 'of')}" if a.shard else "") + ".json")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip() if shutil.which("nvidia-smi") else ""
    t0, status, n = time.time(), Counter(), 0
    timing = {"job": job, "host": socket.gethostname(), "partition": os.environ.get("SLURM_JOB_PARTITION", ""),
              "gpu": gpu, "workers": a.workers, "gpus": 1, "start": t0, "end": t0, "instances": [], "statuses": {}}

    def claimed_process(r):
        if not claims.claim(r["uid"]):
            return None  # another running job has it
        return process(r, a, client, cores, seats, config["budgets"], validate)

    # Several jobs can share a run: each takes an instance only after claiming it, starts at its own random point
    # in the list, and takes over claims of jobs that have ended. Passes repeat (at most 3) until this job could
    # claim nothing more.
    for _ in range(3):
        todo = [r for r in rows if not done(r["uid"])]
        k = random.Random(job).randrange(len(todo)) if todo else 0
        todo = todo[k:] + todo[:k]
        print(f"{len(todo)} of {len(rows)} instances left, {a.workers} at a time; validation on {a.cores} cores",
              flush=True)
        took = 0
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(claimed_process, r): r["uid"] for r in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                took, n = took + 1, n + 1
                last = rec["rounds"][-1].get("status") if rec["rounds"] else None
                status[f"{rec['status']}/{last}"] += 1
                timing.update(end=time.time(), statuses=dict(status))
                timing["instances"].append(futs[fut])
                _dump(tpath, timing)
                print(f"[{n}] {futs[fut]} {rec['status']} rounds={len(rec['rounds'])} last={last} "
                      f"tokens={rec['completion_tokens']} ({(time.time() - t0) / 60:.1f} min; {dict(status)})",
                      flush=True)
        if not took:
            break
    claims.stop()


class Claims:
    """work/<uid>/claim holds the job that generates the instance. Every job touches alive/<job> every
    HEARTBEAT seconds and removes it when it ends. A claim whose job has not touched its file for STALE seconds
    is taken over; renaming it first, and checking what was renamed, keeps two jobs from taking over the same claim."""

    HEARTBEAT, STALE = 30, 180

    def __init__(self, out: str, job: str):
        self.out, self.job = out, job
        self.alive = os.path.join(out, "alive")
        os.makedirs(self.alive, exist_ok=True)
        self._beat = threading.Event()
        self._touch()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _touch(self):
        with open(os.path.join(self.alive, self.job), "w") as fh:
            fh.write(f"{socket.gethostname()} {time.time():.0f}\n")

    def _heartbeat(self):
        while not self._beat.wait(self.HEARTBEAT):
            self._touch()

    def stop(self):
        self._beat.set()
        try:
            os.remove(os.path.join(self.alive, self.job))
        except FileNotFoundError:
            pass

    def _is_live(self, owner: str) -> bool:
        try:
            return time.time() - os.path.getmtime(os.path.join(self.alive, owner)) < self.STALE
        except FileNotFoundError:
            return False

    def claim(self, uid: str) -> bool:
        path = os.path.join(self.out, "work", uid, "claim")
        for _ in range(3):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
            except FileExistsError:
                try:
                    owner = open(path).read().strip()
                except FileNotFoundError:
                    continue
                if owner == self.job:
                    return True
                if not owner or self._is_live(owner):
                    return False
                stale = f"{path}.stale.{self.job}"
                try:
                    os.rename(path, stale)
                except FileNotFoundError:
                    continue
                if open(stale).read().strip() != owner:  # another job took it over meanwhile: give it back
                    os.rename(stale, path)
                    return False
                continue
            os.write(fd, f"{self.job}\n".encode())
            os.close(fd)
            return True
        return False


if __name__ == "__main__":
    main()
