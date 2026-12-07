"""Run one generated program: <solver python> -I run_wrapper.py <program.py> [program arguments]

-I keeps the program's directory, PYTHON* variables and the user's site-packages off sys.path, so the program sees
only its solver environment. The address space is capped here (TWO_STAGE_MEM_GB, default 8): a runaway program
then fails with a MemoryError instead of taking the node down (AFL's runs, 2026-10-26); the cap also holds for
the solvers it starts (LKH). The program runs as __main__, as `python program.py` would run it.
"""
import os
import resource
import runpy
import sys

_cap = int(float(os.environ.get("TWO_STAGE_MEM_GB", "8")) * 2**30)
resource.setrlimit(resource.RLIMIT_AS, (_cap, _cap))
prog = os.path.abspath(sys.argv[1])
sys.argv = [prog] + sys.argv[2:]
runpy.run_path(prog, run_name="__main__")
