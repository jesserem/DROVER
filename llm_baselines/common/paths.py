"""Where the repository and the PCond datasets are.

DROVER_ROOT: the repository root (default: two levels above this folder). It is put on sys.path by the scripts
that import the `drover` package or `llm_baselines.common` without a package context.
DATA_DIR: the datasets, laid out as on Hugging Face (default: $DROVER_ROOT/data):
    $DATA_DIR/pcond_{tsp,cvrp,mis}/<size>/{train,val,test}.txt   e.g. pcond_tsp/tsp50/test.txt
    $DATA_DIR/zero_shot/<set>/test.txt                          e.g. zero_shot/cvrp50/test.txt
"""
from __future__ import annotations

import os
from pathlib import Path

DROVER_ROOT = os.environ.get("DROVER_ROOT") or str(Path(__file__).resolve().parents[2])
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(DROVER_ROOT, "data")


def pcond_file(problem: str, size: str, split: str = "test") -> str:
    """$DATA_DIR/pcond_<problem>/<size>/<split>.txt, e.g. pcond_file("tsp", "tsp50")."""
    return os.path.join(DATA_DIR, f"pcond_{problem}", size, f"{split}.txt")


def zero_shot_file(name: str, split: str = "test") -> str:
    """$DATA_DIR/zero_shot/<name>/<split>.txt, e.g. zero_shot_file("cvrp50")."""
    return os.path.join(DATA_DIR, "zero_shot", name, f"{split}.txt")
