"""
CVRP analogue of `utils/tsp_utils.py`.

Provides:
  - `cvrp_cython_merge`        — single-call wrapper around the cython
                                 greedy-edge-insertion solver.
  - `merge_cvrp_routes`        — heatmap → list of routes (parallel sampling).
  - `cvrp_split_subroutes`     — depot-split a flat CVRP route.
  - `cvrp_subroute_two_opt`    — standard TSP 2-opt restricted to one subroute.
  - `cvrp_intra_route_two_opt` — capacity-preserving 2-opt over all subroutes.
  - `batched_cvrp_two_opt`     — per-instance loop wrapper.
  - `cvrp_route_cost`,
    `cvrp_check_feasibility`,
    `CVRPEvaluator`,
    `CVRPEvaluator_mp`         — cost / feasibility evaluators mirroring the
                                 TSP versions.

Design choices vs. `tsp_utils.py`:
  * The cython kernel already returns a flat depot-bounded route (`[0, c_1,
    ..., 0, c_k, ..., 0]`) and a feasible-by-construction subroute split,
    so we do *not* re-walk a real_adj_mat with `n.max()` like
    `merge_tours` does for TSP — that walk would break on the depot's
    high degree.
  * 2-opt is **intra-subroute only**. This is the simplest move that
    cannot violate vehicle capacity: each subroute's demand is invariant
    under intra-subroute reversals. MaskCO's `cvrp_two_opt` (in
    `MaskCO/lib/cvrp.hpp`) goes further with cross-subroute swaps under
    a soft capacity penalty; we skip that for clarity and let the model
    + cycle-search handle it. The intra path is what `merge_tours` +
    `batched_two_opt_torch` give for TSP and matches that abstraction.
  * Routes are variable-length per instance (number of trips depends on
    the demand pattern), so the batched 2-opt is a Python loop over
    instances. The inner kernel is fully vectorised numpy on the
    distance matrix.

The cython kernel is at `utils/cython_merge_cvrp/`. Build it with:

    cd utils/cython_merge_cvrp && python setup.py build_ext --inplace
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
import scipy.spatial


# ============================================================================
# Cost evaluation
# ============================================================================


def cvrp_cython_merge(
    coords: np.ndarray,
    adj_mat: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    no_dist_div: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Single-instance CVRP heatmap-to-route via greedy edge insertion.

    Args:
        coords:    (V, 2) float — V = N+1, index 0 is depot.
        adj_mat:   (V, V) float — predicted edge probability/score heatmap.
        demands:   (V,)  float — demands[0] must be 0.
        capacity:  scalar — vehicle capacity in the same units as demands.
        no_dist_div: if True, sort edges by `A[i,j]` alone (skip dividing
            by Euclidean distance). Mirrors the TSP `--no_dist_div` flag.

    Returns:
        route (np.int32) shape (L,)  — flat `[0, ..., 0]` route.
        adj_out (np.float64) (V, V)  — symmetric 0/1 adjacency of the route.
        merge_iterations (int)       — edges considered before termination.
    """
    from drover.decoding.cython_merge_cvrp.cython_merge_cvrp import merge_cvrp_cython

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        route, adj_out, merge_iterations = merge_cvrp_cython(
            coords.astype(np.float64),
            adj_mat.astype(np.float64),
            demands.astype(np.float64),
            float(capacity),
            no_dist_div,
        )
    return np.asarray(route), np.asarray(adj_out), int(merge_iterations)


def cvrp_check_feasibility(
    route: Sequence[int],
    demands: np.ndarray,
    capacity: float,
    n_customers: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Verify a CVRP route:
      - Starts and ends with depot 0.
      - Every customer 1..N visited exactly once (where N = n_customers
        or `len(demands) - 1` if not given).
      - Each subroute's total demand <= capacity (with 1e-9 slack).

    Returns `(is_feasible, message)`.
    """
    arr = np.asarray(route, dtype=np.int64)
    # Drop "-1" pad sentinels (ML4CO fixed-width route padding) so a padded
    # ground-truth route is judged on its real visits only.
    arr = arr[arr >= 0]
    N = int(n_customers) if n_customers is not None else int(len(demands) - 1)

    if arr.size < 2 or arr[0] != 0 or arr[-1] != 0:
        return False, f"route must start and end with depot 0; got {arr[:3]}…{arr[-3:]}"

    visited = np.zeros(N + 1, dtype=bool)
    visited[0] = True
    cur_load = 0.0
    n_subroutes = 0
    for i in range(1, arr.size):
        node = int(arr[i])
        if node == 0:
            if cur_load > capacity + 1e-9:
                return False, f"capacity violated: subroute load {cur_load} > {capacity}"
            if cur_load > 0:
                n_subroutes += 1
            cur_load = 0.0
        else:
            if node < 1 or node > N:
                return False, f"node {node} out of range 1..{N}"
            if visited[node]:
                return False, f"customer {node} visited twice"
            visited[node] = True
            cur_load += float(demands[node])

    if not visited.all():
        missing = np.where(~visited)[0]
        return False, f"missing customers {missing.tolist()}"
    return True, f"feasible with {n_subroutes} subroutes"


def cvrp_evaluate(dist_mat: np.ndarray, route: Sequence[int]) -> float:
    """Cost from a precomputed (V, V) distance matrix — mirrors `tsp_evaluate`."""
    arr = np.asarray(route, dtype=np.int64)
    # Drop "-1" pad sentinels (ML4CO fixed-width route padding): a negative
    # id wraps to row/col V-1 of the distance matrix and inflates the cost.
    arr = arr[arr >= 0]
    if arr.size < 2:
        return 0.0
    return float(dist_mat[arr[:-1], arr[1:]].sum())


class CVRPEvaluator(object):
    """
    Mirrors `tsp_utils.TSPEvaluator`: holds a (V, V) Euclidean distance
    matrix and evaluates routes against it. Optional `demands` / `capacity`
    enable feasibility checking via `evaluate_with_feasibility`.
    """

    def __init__(
        self,
        points: np.ndarray,
        demands: Optional[np.ndarray] = None,
        capacity: Optional[float] = None,
    ):
        self.points = np.asarray(points, dtype=np.float64)
        self.dist_mat = scipy.spatial.distance_matrix(self.points, self.points)
        self.demands = (
            np.asarray(demands, dtype=np.float64) if demands is not None else None
        )
        self.capacity = float(capacity) if capacity is not None else None

    def evaluate(self, route: Sequence[int]) -> float:
        return cvrp_evaluate(self.dist_mat, route)


# ============================================================================
# Direction alignment for direction-sensitive constraints
# ============================================================================

def cvrp_align_direction(
    route: Sequence[int],
    cond_type: int,
    extra_str: str,
    node_idx: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Reverse the appropriate subroute so the decoded route satisfies a
    direction-sensitive CVRP constraint, when feasible.

    The cython merge produces a route whose subroute *set* matches the
    optimal pattern but whose internal directions are arbitrary (the model's
    heatmap is undirected, so the merge picks tie-broken directions via
    stable argsort). For direction-invariant constraint types this is fine.
    For ``CVRP_FIRST_IN_ROUTE`` / ``CVRP_LAST_IN_ROUTE`` the constraint
    refers to a customer's *position* within its trip, which depends on
    direction — but reversing any single subroute is a zero-cost operation
    (CVRP cost is direction-invariant for a depot-bounded chain). This
    function performs that free reversal when it would satisfy the pending
    constraint, and is a no-op for every other ``cond_type``.

    Args:
        route: depot-bounded flat CVRP route (1-based customer ids,
            depot = 0). Pass-through for unrecognised types.
        cond_type: ``ConditionType`` integer value.
        extra_str: the Extra string from the dataset sample, e.g.
            ``"19 first"`` or ``"12 last"``. For non-relabelled data the
            customer id is 1-based, matching the route's id space. For
            relabel.py datasets it is a random NodeIdx *label*, which must
            be inverted to its canonical id (see ``node_idx``) before it
            can be matched against the canonical route.
        node_idx: optional per-instance NodeIdx field from relabel.py
            (``node_idx[j]`` = label of canonical customer ``j + 1``,
            depot excluded). When given, the anchor parsed from
            ``extra_str`` is inverted label -> canonical so it lives in
            the same id space as ``route`` — mirroring the inversion
            ``eval_cvrp_cond`` already applies to the constraint. ``None``
            (legacy / unlabelled) keeps the previous identity behaviour.

    Returns:
        np.int64 1-D array. If no realignment was needed (or the constraint
        cannot be reached even with reversal), the original route is
        returned unchanged.
    """
    # Local imports to avoid pulling ConditionType / re into the module
    # surface (this helper is decode-time, not in any tight loop).
    from drover.conditions.condition_type import ConditionType
    import re as _re

    arr = np.asarray(route, dtype=np.int64).reshape(-1)
    if arr.size < 4:
        return arr

    ct = int(cond_type)
    if ct not in (
        ConditionType.CVRP_FIRST_IN_ROUTE.value,
        ConditionType.CVRP_LAST_IN_ROUTE.value,
    ):
        return arr

    # Parse anchor customer id from Extra (1-based). For relabel.py data
    # this is a NodeIdx *label*; invert it to the canonical id so it lives
    # in the same space as `route` (the same inversion eval_cvrp_cond does
    # via _make_to_canonical). Without this the anchor is never found in the
    # canonical route, the subroute is never reversed, and FIRST/LAST get
    # spuriously scored as ~50% failures on relabelled datasets.
    nums = _re.findall(r'-?\d+', extra_str or "")
    if not nums:
        return arr
    anchor = int(nums[0])
    if anchor <= 0:
        return arr
    if node_idx is not None:
        from drover.conditions.tsp import build_label_to_canonical
        try:
            inv = build_label_to_canonical(node_idx)
        except ValueError:
            # Corrupt / non-injective NodeIdx — can't invert; leave route
            # as-is rather than mis-aligning on a bogus mapping.
            return arr
        if anchor not in inv:
            # Label absent from NodeIdx (data inconsistency): no safe
            # alignment, return unchanged (eval will score truthfully).
            return arr
        anchor = inv[anchor]

    # Locate the subroute containing the anchor and its position within it.
    depot_positions = [i for i, v in enumerate(arr.tolist()) if int(v) == 0]
    if len(depot_positions) < 2:
        return arr
    for d_lo, d_hi in zip(depot_positions[:-1], depot_positions[1:]):
        sub = arr[d_lo:d_hi + 1]                  # [0, c1, ..., ck, 0]
        inner = sub[1:-1]
        if anchor not in inner.tolist():
            continue
        if inner.size == 0:
            return arr
        is_first = ct == ConditionType.CVRP_FIRST_IN_ROUTE.value
        # Already satisfied — leave the trip alone.
        if is_first and int(inner[0]) == anchor:
            return arr
        if (not is_first) and int(inner[-1]) == anchor:
            return arr
        # Reversal would satisfy the constraint iff the anchor is at the
        # opposite end. (Mid-trip anchors cannot be reached by a single
        # reversal — leave them alone; eval will return success_rate=0,
        # which is the truthful answer for that decoded route.)
        if is_first and int(inner[-1]) == anchor:
            arr[d_lo:d_hi + 1] = np.concatenate([
                np.array([0], dtype=arr.dtype),
                inner[::-1],
                np.array([0], dtype=arr.dtype),
            ])
            return arr
        if (not is_first) and int(inner[0]) == anchor:
            arr[d_lo:d_hi + 1] = np.concatenate([
                np.array([0], dtype=arr.dtype),
                inner[::-1],
                np.array([0], dtype=arr.dtype),
            ])
            return arr
        # Anchor sits in the middle of the trip — no single-reversal fix.
        return arr
    return arr


__all__ = [
    "cvrp_align_direction",
    "cvrp_check_feasibility",
    "cvrp_evaluate",
    "CVRPEvaluator",
]
