"""
nexco_two_opt.py

C++ 2-opt refinement kernels for the NEXCO eval path. Same JIT-build
convention as nexco_projectors.py (sister module in this directory):

    from drover.diffusion.projections.two_opt import (
        two_opt_tsp_batch,
        two_opt_cvrp_batch,
    )

First import builds the C++ extension via torch.utils.cpp_extension.load
and caches it under ~/.cache/torch_extensions/...

Conventions match nexco_projectors.cpp:
    * coords / demands as float32 numpy arrays, row-major contiguous,
    * routes as int64 numpy arrays,
    * cap_eps clamped from below to 1e-4 inside the C++ kernel.
"""

from __future__ import annotations

import os
import pathlib
import sys
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------
# JIT build of the C++ extension. Mirrors nexco_projectors.py.
# ---------------------------------------------------------------------
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_CPP_SRC  = _THIS_DIR / "nexco_two_opt.cpp"

if sys.platform == "win32":
    _EXTRA_CFLAGS  = ["/O2", "/std:c++17", "/openmp"]
    _EXTRA_LDFLAGS = []
else:
    _EXTRA_CFLAGS  = ["-O3", "-std=c++17", "-fopenmp", "-fno-math-errno"]
    _EXTRA_LDFLAGS = ["-fopenmp"]

if os.environ.get("NEXCO_NO_OPENMP", "0") == "1":
    _EXTRA_CFLAGS  = [f for f in _EXTRA_CFLAGS  if f != "-fopenmp"]
    _EXTRA_LDFLAGS = [f for f in _EXTRA_LDFLAGS if f != "-fopenmp"]


def _load_ext():
    from torch.utils.cpp_extension import load
    return load(
        name="nexco_two_opt_cpp",
        sources=[str(_CPP_SRC)],
        extra_cflags=_EXTRA_CFLAGS,
        extra_ldflags=_EXTRA_LDFLAGS,
        verbose=os.environ.get("NEXCO_VERBOSE_BUILD", "0") == "1",
    )


_ext = None

def _get_ext():
    global _ext
    if _ext is None:
        _ext = _load_ext()
    return _ext


# ---------------------------------------------------------------------
# TSP 2-opt
# ---------------------------------------------------------------------
def two_opt_tsp_batch(
    points: np.ndarray,
    tours:  np.ndarray,
    max_iters: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Best-improvement 2-opt over a batch of TSP closed tours.

    Args:
        points:    (V, 2) coords, any float dtype (cast to float32 internally).
        tours:     (B, V + 1) closed tours, any int dtype (cast to int64).
        max_iters: per-tour swap cap.

    Returns:
        (tours_out, iters): improved tours (int64) and per-tour swap counts.
    """
    p_np = np.ascontiguousarray(points, dtype=np.float32)
    t_np = np.ascontiguousarray(tours, dtype=np.int64)
    if t_np.ndim != 2:
        raise ValueError(f"tours must be 2-D (B, L); got shape {t_np.shape}")
    out, iters = _get_ext().two_opt_tsp_batch(p_np, t_np, int(max_iters))
    return out, iters


# ---------------------------------------------------------------------
# CVRP 2-opt
# ---------------------------------------------------------------------
def two_opt_cvrp_batch(
    points:  np.ndarray,
    demands: np.ndarray,
    routes:  List[np.ndarray],
    depot_idx: int = 0,
    capacity: float = 1.0,
    cap_eps: float = 1e-4,
    max_iters: int = 1000,
) -> Tuple[List[np.ndarray], List[int]]:
    """Best-improvement 2-opt over a batch of CVRP flat depot-bounded routes.

    Routes are variable-length, packed flat for the C++ kernel and
    unpacked on the way out so the Python-side API stays list-shaped.

    Args:
        points:    (V, 2) coords.
        demands:   (V,) demands (depot's slot is ignored).
        routes:    list of `B` int arrays, each starting and ending at depot_idx.
        depot_idx: depot node id (default 0).
        capacity:  vehicle capacity (default 1.0 — matches the eval-time scale).
        cap_eps:   capacity tolerance; clamped from below to 1e-4 in C++.
        max_iters: per-route swap cap.

    Returns:
        (improved_routes, iters_per_route).
    """
    p_np = np.ascontiguousarray(points, dtype=np.float32)
    d_np = np.ascontiguousarray(demands, dtype=np.float32)

    if not routes:
        return [], []

    # Pack into a single flat int64 buffer + offsets.
    lengths = np.fromiter((len(r) for r in routes), dtype=np.int64,
                          count=len(routes))
    offsets = np.zeros(len(routes) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.empty(int(offsets[-1]), dtype=np.int64)
    for b, r in enumerate(routes):
        flat[offsets[b]:offsets[b + 1]] = np.asarray(r, dtype=np.int64)

    flat_out, iters = _get_ext().two_opt_cvrp_batch(
        p_np, d_np, flat, offsets,
        int(depot_idx), float(capacity), float(cap_eps), int(max_iters),
    )

    out_routes: List[np.ndarray] = []
    for b in range(len(routes)):
        out_routes.append(
            np.array(flat_out[offsets[b]:offsets[b + 1]], dtype=np.int64)
        )
    return out_routes, list(iters)
