"""Run an AFL-generated program with Python's (and numpy's) random generators seeded, for reproducible runs.

  python -P seeded_exec.py <seed> <program.py> [program args...]
"""
import random
import runpy
import sys

seed, prog = int(sys.argv[1]), sys.argv[2]
random.seed(seed)
try:
    import numpy
    numpy.random.seed(seed)
except ImportError:
    pass
sys.argv = [prog] + sys.argv[3:]
runpy.run_path(prog, run_name="__main__")
