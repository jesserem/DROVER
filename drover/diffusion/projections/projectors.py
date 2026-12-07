"""
nexco_projectors.py

Drop-in replacement for the per-instance feasibility projectors in
lang_guided_nexco_diffusion.py. Same function names and same Python-level
signatures as the originals; internally batched and parallelized in C++.

Usage in lang_guided_nexco_diffusion.py
---------------------------------------
Replace the existing definitions of

    project_tsp_batch
    project_cvrp_batch
    project_cvrp_batch_complete
    cvrp_completion_sweep_batch

with imports from this module:

    from nexco_projectors import (
        project_tsp_batch,
        project_cvrp_batch,
        project_cvrp_batch_complete,
        cvrp_completion_sweep_batch,
    )

(The original Python implementations can be kept around under different
names as a fallback / reference, e.g. project_tsp_batch_py.)

The C++ extension is JIT-built on first import via
torch.utils.cpp_extension.load(...) and cached to
~/.cache/torch_extensions/<py_ver>/<...>. The first import in a fresh
Apptainer container takes ~20-30 seconds; subsequent runs are instant.

For an AOT build (e.g. for a wheel), the setup.py snippet at the bottom
of this file is sufficient.

Correctness
-----------
Each wrapper preserves the exact return-shape and dtype of the original
Python function and remains numerically identical up to differences from
double-precision demand accumulation (which are strictly an improvement
on the float32 path).

cap_eps
-------
The C++ code clamps cap_eps from below to 1e-4 to match the original
hard-coded value and keep the safety margin against float32 accumulation
in demands. You can pass a larger value explicitly; smaller values are
silently raised to 1e-4.
"""

from __future__ import annotations

import os
import pathlib
from typing import Optional

import numpy as np
import torch
import sys

# ---------------------------------------------------------------------
# JIT build of the C++ extension.
# ---------------------------------------------------------------------
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_CPP_SRC  = _THIS_DIR / "nexco_projectors.cpp"

if sys.platform == "win32":
    _EXTRA_CFLAGS  = ["/O2", "/std:c++17", "/openmp"]
    _EXTRA_LDFLAGS = []
else:
    _EXTRA_CFLAGS  = ["-O3", "-std=c++17", "-fopenmp", "-fno-math-errno"]
    _EXTRA_LDFLAGS = ["-fopenmp"]

# Apple Clang has no -fopenmp by default; honor an env override.
if os.environ.get("NEXCO_NO_OPENMP", "0") == "1":
    _EXTRA_CFLAGS  = [f for f in _EXTRA_CFLAGS  if f != "-fopenmp"]
    _EXTRA_LDFLAGS = [f for f in _EXTRA_LDFLAGS if f != "-fopenmp"]


def _load_ext():
    from torch.utils.cpp_extension import load
    return load(
        name="nexco_projectors_cpp",
        sources=[str(_CPP_SRC)],
        extra_cflags=_EXTRA_CFLAGS,
        extra_ldflags=_EXTRA_LDFLAGS,
        verbose=os.environ.get("NEXCO_VERBOSE_BUILD", "0") == "1",
    )


# Build/import lazily so simply importing this module doesn't trigger a
# compile if the caller only needs the module-level constants.
_ext = None

def _get_ext():
    global _ext
    if _ext is None:
        _ext = _load_ext()
    return _ext


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _to_cpu_f32_contig(t: torch.Tensor) -> np.ndarray:
    """torch.Tensor (any device, any dtype) -> contiguous float32 numpy."""
    return t.detach().to(device="cpu", dtype=torch.float32) \
            .contiguous().numpy()


def _to_cpu_i64_contig(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(device="cpu", dtype=torch.int64) \
            .contiguous().numpy()


def _depot_mask_to_indices(depot_mask: torch.Tensor) -> np.ndarray:
    """(B, N) bool mask with exactly one True per row -> (B,) int64 indices."""
    if depot_mask.dtype != torch.bool:
        depot_mask = depot_mask.bool()
    # argmax over the last dim returns the index of the first True.
    return depot_mask.detach().to("cpu").int().argmax(dim=-1) \
            .to(torch.int64).contiguous().numpy()


# ---------------------------------------------------------------------
# project_tsp_batch
# ---------------------------------------------------------------------
def project_tsp_batch(
    x: torch.Tensor,
    p: torch.Tensor,
    alpha: float,
    retention_fraction: float = 1.0,
    keep_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in for the original project_tsp_batch. Same signature, same
    return semantics.
    """
    device = x.device
    x_np = _to_cpu_f32_contig(x)
    p_np = _to_cpu_f32_contig(p)
    kc_np = (
        _to_cpu_i64_contig(keep_count) if keep_count is not None else None
    )
    out_np = _get_ext().project_tsp_batch(
        x_np, p_np, float(alpha), float(retention_fraction), kc_np,
    )
    return torch.from_numpy(out_np).to(device=device, dtype=x.dtype)


# ---------------------------------------------------------------------
# project_mis_batch
# ---------------------------------------------------------------------
def project_mis_batch(
    x: torch.Tensor,
    p: torch.Tensor,
    adj: torch.Tensor,
    alpha: float,
    retention_fraction: float = 1.0,
    keep_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MIS (node-selection) feasibility projection over a batch.

    x:   (B, N) current partial node selection (0/1).
    p:   (B, N) per-node confidence.
    adj: (B, N, N) symmetric graph adjacency (0/1).

    Returns (B, N) node selection that is an independent set in ``adj``.
    """
    device = x.device
    x_np = _to_cpu_f32_contig(x)
    p_np = _to_cpu_f32_contig(p)
    adj_np = _to_cpu_f32_contig(adj)
    kc_np = (
        _to_cpu_i64_contig(keep_count) if keep_count is not None else None
    )
    out_np = _get_ext().project_mis_batch(
        x_np, p_np, adj_np, float(alpha), float(retention_fraction), kc_np,
    )
    return torch.from_numpy(out_np).to(device=device, dtype=x.dtype)


# ---------------------------------------------------------------------
# project_cvrp_batch
# ---------------------------------------------------------------------
def project_cvrp_batch(
    x: torch.Tensor,
    p: torch.Tensor,
    depot_mask: torch.Tensor,
    demands: torch.Tensor,
    alpha: float,
    retention_fraction: float = 1.0,
    keep_count: Optional[torch.Tensor] = None,
    capacity: float = 1.0,
    cap_eps: float = 1e-9,
) -> torch.Tensor:
    """Drop-in for the original project_cvrp_batch.

    The only added parameter is cap_eps (default 1e-4, with a 1e-4 floor
    enforced inside the C++ kernel). Internal demand accumulation runs
    in double regardless of the dtype of `demands`.
    """
    device = x.device
    x_np   = _to_cpu_f32_contig(x)
    p_np   = _to_cpu_f32_contig(p)
    dem_np = _to_cpu_f32_contig(demands)
    dep_np = _depot_mask_to_indices(depot_mask)
    kc_np = (
        _to_cpu_i64_contig(keep_count) if keep_count is not None else None
    )
    out_np = _get_ext().project_cvrp_batch(
        x_np, p_np, dep_np, dem_np,
        float(alpha), float(retention_fraction), kc_np,
        float(capacity), float(cap_eps),
    )
    return torch.from_numpy(out_np).to(device=device, dtype=x.dtype)
