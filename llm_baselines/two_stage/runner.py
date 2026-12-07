"""Run one program on its instance and read the result (shared by generate.py and execute.py).

The program runs as `<solver python> -I run_wrapper.py program.py --instance instance.json --time_limit <s>` (Gurobi
adds --threads) in a fresh temporary directory that holds only copies of the program and its instance, pinned to
the cores it was given (taskset), and is stopped after twice its budget plus TIMEOUT_SLACK seconds. Its output is
checked by validate.py against the base problem only. `error` is the message a repair round shows the LLM: the
program's own error output, a timeout, or a base-problem violation, with every directory name removed, so the LLM
never learns where the run, the repository or the labels are (the raw output stays in run_dir).

Gurobi runs can be capped per job (seats). Licence failures get status "license": they are infrastructure errors,
never shown to the LLM, and the callers leave those runs for a resubmission instead of treating them as program
errors.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

from llm_baselines.two_stage.common import GRB_LICENSE_FILE, LKH_BIN, PYTHON, RUN_WRAPPER, SOLVERS
from llm_baselines.two_stage.validate import CHECK, parse_output

TIMEOUT_SLACK = 30.0
_LICENSE = re.compile(r"GurobiError[^\n]*(licen[cs]e|token|WLS|session)", re.I)


_DIRS = re.compile(r"(?<![\w.)\]])(?:/[^\s'\"/:()<>]+)+/")  # the directory part of an absolute path


def strip_paths(text: str) -> str:
    """Text for the LLM with the directories of absolute paths removed ("/x/y/program.py" -> "program.py")."""
    return _DIRS.sub("", text or "")


def _tail(text: str, k: int) -> str:
    text = strip_paths(text).strip()
    return text if len(text) <= k else "..." + text[-k:]


class CorePool:
    """Cores of this job, handed out k at a time (taskset pins each program to its own)."""

    def __init__(self, cores):
        self.free = list(cores)
        self.cv = threading.Condition()

    @contextlib.contextmanager
    def take(self, k: int = 1):
        with self.cv:
            while len(self.free) < k:
                self.cv.wait()
            got = [self.free.pop() for _ in range(k)]
        try:
            yield got
        finally:
            with self.cv:
                self.free.extend(got)
                self.cv.notify_all()


class GurobiSeats:
    """At most n Gurobi sessions at once in this job."""

    def __init__(self, n: int):
        self.sem = threading.Semaphore(n)

    @contextlib.contextmanager
    def seat(self):
        with self.sem:
            yield


def probe_gurobi() -> str | None:
    """None if a Gurobi session can be opened with Gurobi's Python environment, else the error."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    if GRB_LICENSE_FILE:
        env["GRB_LICENSE_FILE"] = GRB_LICENSE_FILE
    r = subprocess.run([PYTHON["gurobi"], "-I", "-c", "import gurobipy as gp; gp.Env(params={'OutputFlag': 0})"],
                       env=env, capture_output=True, text=True, timeout=120)
    return None if r.returncode == 0 else _tail(r.stderr, 500)


def run(program: str, problem: str, instance: str, run_dir: str, time_limit: float, *, solver: str | None = None,
        cores=None, threads: int = 1, seats: GurobiSeats | None = None) -> dict:
    """Run program on instance with a budget of time_limit seconds; the result is also saved as run_dir/result.json.
    solver: the base program's (common.SOLVERS; default: the problem's first)."""
    solver = solver or SOLVERS[problem][0]
    grb = solver == "gurobi"
    os.makedirs(run_dir, exist_ok=True)
    box = tempfile.mkdtemp(prefix="run_")  # the job's TMPDIR (node-local on many clusters) or /tmp
    shutil.copyfile(program, os.path.join(box, "program.py"))
    shutil.copyfile(instance, os.path.join(box, "instance.json"))
    cmd = [PYTHON[solver], "-I", RUN_WRAPPER, "program.py", "--instance", "instance.json",
           "--time_limit", f"{time_limit:g}"] + (["--threads", str(threads)] if grb else [])
    if cores:
        cmd = ["taskset", "-c", ",".join(map(str, cores))] + cmd
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": box, "LKH_BIN": LKH_BIN, "TMPDIR": box,
           "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TWO_STAGE_MEM_GB": os.environ.get("TWO_STAGE_MEM_GB", "8")}
    if grb and GRB_LICENSE_FILE:
        env["GRB_LICENSE_FILE"] = GRB_LICENSE_FILE
    timeout = 2 * time_limit + TIMEOUT_SLACK
    try:
        with (seats.seat() if seats is not None and grb else contextlib.nullcontext()):
            t0 = time.time()
            p = subprocess.Popen(cmd, cwd=box, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 start_new_session=True)
            try:
                stdout, stderr = p.communicate(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                stdout, stderr = p.communicate()
                timed_out = True
            wall = time.time() - t0
    finally:
        shutil.rmtree(box, ignore_errors=True)
    with open(os.path.join(run_dir, "stdout.txt"), "w") as fh:
        fh.write(stdout or "")
    with open(os.path.join(run_dir, "stderr.txt"), "w") as fh:
        fh.write(stderr or "")
    sol, seconds, out_err = parse_output(stdout or "")
    res = {"status": "", "time_limit": time_limit, "wall_seconds": round(wall, 3), "solve_seconds": seconds,
           "returncode": p.returncode, "solution": None, "error": None, "cores": cores,
           "host": socket.gethostname()}
    if grb and _LICENSE.search(stderr or ""):
        res["status"], res["error"] = "license", _tail(stderr, 500)
    elif timed_out:
        res["status"] = "timeout"
        res["error"] = (f"the program did not finish within {timeout:.0f} seconds although --time_limit was "
                        f"{time_limit:g}, so it was stopped. All solving must end within --time_limit.")
    elif p.returncode != 0:
        res["status"] = "crash"
        res["error"] = f"the program stopped with an error (exit code {p.returncode}):\n{_tail(stderr, 3000)}"
    elif out_err:
        res["status"] = "no_output"
        res["error"] = f"{out_err} End of the program's output:\n{_tail(stdout, 1500)}"
    elif sol is None:
        res["status"] = "no_solution"
        res["error"] = f"the program printed `SOLUTION: null`: it found no solution within --time_limit {time_limit:g}."
    else:
        with open(instance) as fh:
            checked, msg = CHECK[problem](sol, json.load(fh))
        if msg:
            res["status"], res["error"] = "invalid", "the printed solution is not a valid solution: " + msg
        else:
            res["status"], res["solution"] = "ok", checked
    with open(os.path.join(run_dir, "result.json"), "w") as fh:
        json.dump(res, fh)
    return res
