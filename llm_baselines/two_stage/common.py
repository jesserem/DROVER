"""Shared paths, test sets and solver budgets of the LLM two-stage baseline (llm_baselines/two_stage)."""
from __future__ import annotations

import os
import sys

from llm_baselines.common.paths import pcond_file, zero_shot_file

HERE = os.path.dirname(os.path.abspath(__file__))
# The solver of each problem's base program, the label pipeline's solver.
SOLVERS = {"tsp": ("lkh",), "cvrp": ("ortools",), "mis": ("gurobi",)}
BASE_PROGRAMS = {(p, s): os.path.join(HERE, "base_programs", f) for (p, s), f in
                 {("tsp", "lkh"): "tsp_lkh.py", ("cvrp", "ortools"): "cvrp_ortools.py",
                  ("mis", "gurobi"): "mis_gurobi.py"}.items()}
RUN_WRAPPER = os.path.join(HERE, "run_wrapper.py")


def solver_of(row: dict) -> str:
    """The solver of an instance row (instances.jsonl)."""
    return row.get("solver") or SOLVERS[row["problem"]][0]


def reference_path(solver: str) -> str:
    """The solver's complete interface (make_reference.py), which the prompt carries."""
    return os.path.join(HERE, "base_programs", f"reference_{solver}.txt")


# The solvers, as the label pipeline ran them: the LKH-3 binary (LKH-3.0.13; LKH_BIN, else `LKH` on the PATH) and the
# Python environments the generated programs run in, per solver: TWO_STAGE_PY_ROUTING for LKH (numpy) and OR-Tools
# (ortools 9.15), TWO_STAGE_PY_MIS for Gurobi (gurobipy 13.0.2). Both default to this Python.
LKH_BIN = os.environ.get("LKH_BIN", "LKH")
_ROUTING_PY = os.environ.get("TWO_STAGE_PY_ROUTING", sys.executable)
PYTHON = {"lkh": _ROUTING_PY, "ortools": _ROUTING_PY,
          "gurobi": os.environ.get("TWO_STAGE_PY_MIS", sys.executable)}
# Gurobi's licence file, passed to the Gurobi runs (empty: Gurobi's default search, without $HOME, which runs replace).
# A WLS licence ran 16 sessions at once on one node; it may limit the number of machines.
GRB_LICENSE_FILE = os.environ.get("GRB_LICENSE_FILE", "")


def _split_files(size_dir: tuple) -> dict:
    return {"test": [pcond_file(*size_dir, "test")], "val": [pcond_file(*size_dir, "val")]}


# Test sets ($DATA_DIR, llm_baselines/common/paths.py). files: split -> files; prefix: uid prefix (AFL's for the sets AFL
# ran, so uids match across baselines); types: CondTypes kept (None = all but 1); e06: drop the corrupted sentences
# (llm_baselines/common/sentence_filter.py; relabelled TSP/CVRP).
# natural: the solver budget of the label pipeline (seconds; the program gets it as --time_limit).
#   TSP: LKH with the oracle's 1000 (N <= 100) / 5000 trials and 10 runs, as in the base program; the time limit
#   only caps it, at about 3x the oracle's time (Tab. 1: 0.27 / 0.38 / 4.2 / 10.8 s; Tab. 2: 0.29 / 0.41 s).
#   CVRP: OR-Tools 5 / 5 / 20 / 90 s, the budgets the label jobs used; zero-shot labels used 5 s.
#   MIS: Gurobi 30 / 60 s (Tab. 4, the generation logs); the zero-shot labels used CP-SAT with a 60 s limit.
# drover: DROVER's time per instance at T_s = 25 (Tabs. 1-4); the zero-shot sets reuse their base model's time.
# The zero-shot sets have a test split only.
SETS = {
    "tsp": dict(problem="tsp", files=_split_files(("tsp", "tsp50")),
                prefix="tsp50_a", e06=True, natural=1.0, drover=0.12),
    "tsp100": dict(problem="tsp", files=_split_files(("tsp", "tsp100")),
                   prefix="tsp100_a", e06=True, natural=1.5, drover=0.17),
    "tsp500": dict(problem="tsp", files=_split_files(("tsp", "tsp500")),
                   prefix="tsp500_a", e06=True, natural=15.0, drover=0.22),
    "tsp1000": dict(problem="tsp", files=_split_files(("tsp", "tsp1000")),
                    prefix="tsp1000_a", e06=True, natural=35.0, drover=0.25),
    # CondType 28 in the zero-shot files is the trained pair 4 AND 10, not a held-out type
    "tsp_zs": dict(problem="tsp", files={"test": [zero_shot_file("tsp50")]},
                   prefix="tsp50_b", types=(14, 21, 27, 29), natural=1.0, drover=0.17),
    "tsp_zs100": dict(problem="tsp", files={"test": [zero_shot_file("tsp100")]},
                      prefix="tsp100_b", types=(14, 21, 27, 29), natural=1.5, drover=0.22),
    "cvrp": dict(problem="cvrp", files=_split_files(("cvrp", "cvrp50")),
                 prefix="cvrp50_a", e06=True, natural=5.0, drover=0.21),
    "cvrp100": dict(problem="cvrp", files=_split_files(("cvrp", "cvrp100")),
                    prefix="cvrp100_a", e06=True, natural=5.0, drover=0.21),
    "cvrp200": dict(problem="cvrp", files=_split_files(("cvrp", "cvrp200")),
                    prefix="cvrp200_a", e06=True, natural=20.0, drover=0.22),
    "cvrp500": dict(problem="cvrp", files=_split_files(("cvrp", "cvrp500")),
                    prefix="cvrp500_a", e06=True, natural=90.0, drover=0.29),
    # the four zero-shot CVRP types (k_of_m_edges, vehicle_or, group_or, edge_or_3) on CVRP-50 and CVRP-100
    "cvrp_zs": dict(problem="cvrp", files={"test": [zero_shot_file("cvrp50")]},
                    prefix="cvrp50_b", natural=5.0, drover=0.21),
    "cvrp_zs100": dict(problem="cvrp", files={"test": [zero_shot_file("cvrp100")]},
                       prefix="cvrp100_b", natural=5.0, drover=0.21),
    "mis": dict(problem="mis", files=_split_files(("mis", "rb200_300")),
                prefix="mis200_a", natural=30.0, drover=0.025),
    "mis800": dict(problem="mis", files=_split_files(("mis", "rb800_1200")),
                   prefix="mis800_a", natural=60.0, drover=0.21),
    # the four zero-shot MIS types (forced_or_count, forced_or_exact, forced2_or_count, forced2_or_exact) on
    # RB-[200-300] and RB-[800-1200]
    "mis_zs": dict(problem="mis", files={"test": [zero_shot_file("mis_rb200_300")]},
                   prefix="mis200_b", natural=60.0, drover=0.025),
    "mis_zs800": dict(problem="mis", files={"test": [zero_shot_file("mis_rb800_1200")]},
                      prefix="mis800_b", natural=60.0, drover=0.21),
}
# Validation runs inside the generation job (repair decisions only) use min(natural, VALIDATION_CAP) seconds.
VALIDATION_CAP = 10.0
