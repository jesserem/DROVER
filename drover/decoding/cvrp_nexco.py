from typing import List, Tuple

import numpy as np
import torch

from drover.decoding.cvrp import cvrp_cython_merge


NEXCO_DIAG_KEYS = [
    "diag_edge_recall",      # |pred ∩ gt| / |gt|
    "diag_edge_precision",   # |pred ∩ gt| / |pred|
    "diag_completeness",     # fraction of customers with degree ≥ 1
    "diag_n_unvisited",      # customers with degree 0
    "diag_n_dangling",       # customers with degree 1 — forces fallback
    "diag_n_overdegree",     # customers with degree > 2 — projector bug if > 0
    "diag_n_routes",         # depot_degree / 2
    "diag_n_pred_edges",
    "diag_used_fallback",    # 1.0 if cython fallback was needed for this instance
]


# ─────────────────────────────────────────────────────────────────────────────
# Route walking from a binary CVRP adjacency
# ─────────────────────────────────────────────────────────────────────────────

def nexco_walk_routes(
    adj: np.ndarray,
    depot_idx: int = 0,
) -> Tuple[List[List[int]], List[int], int]:
    """Walk depot-anchored routes from a binary CVRP adjacency.
 
    Handles SINGLETON ROUTES correctly: a customer c at degree 1 attached
    only to the depot represents depot -> c -> depot under the binary
    undirected adjacency convention (the single edge encodes both legs of
    the trip). Such customers close their route cleanly without being
    flagged as truncated.
 
    Returns:
        routes:           list of routes, each ``[depot, c1, …, ck, depot]``
        unvisited:        customers never reached by the walk
        truncated_count:  routes that terminated via a *real* structural
                          dead-end (a path of two or more customers that
                          can't close back to the depot). Singleton routes
                          are NOT counted here.
    """
    V = adj.shape[0]
    state = (adj > 0.5).astype(np.int32)
    # Precompute degrees -- needed to recognise singletons cheaply.
    deg = state.sum(axis=1).astype(np.int32)
    used = np.zeros_like(state)
    routes: List[List[int]] = []
    visited = {depot_idx}
    truncated = 0

    while True:
        depot_neighbours = [
            c for c in range(V)
            if c != depot_idx and state[depot_idx, c] > 0 and used[depot_idx, c] == 0
        ]
        if not depot_neighbours:
            break

        c0 = depot_neighbours[0]

        # ───── Singleton fast path ─────────────────────────────────────────
        # If c0 has only ONE edge total (the depot edge we're about to use),
        # this is a singleton route depot -> c0 -> depot. The binary adj
        # encodes both legs as a single edge; emit the route and consume
        # the edge without flagging truncation.
        if deg[c0] == 1 and state[c0, depot_idx] == 1:
            used[depot_idx, c0] = used[c0, depot_idx] = 1
            visited.add(c0)
            routes.append([depot_idx, c0, depot_idx])
            continue
        # ────────────────────────────────────────────────────────────────

        used[depot_idx, c0] = used[c0, depot_idx] = 1
        route = [depot_idx, c0]
        visited.add(c0)
        prev, curr = depot_idx, c0
        was_truncated = False

        while True:
            nbrs = [
                n for n in range(V)
                if state[curr, n] > 0 and used[curr, n] == 0 and n != prev
            ]
            if not nbrs:
                # Real dead end — multi-customer path that can't close to depot.
                # (Singletons can't reach here; they take the fast path above.)
                route.append(depot_idx)
                was_truncated = True
                break
            # Prefer the depot when it's an option (clean closure).
            nxt = depot_idx if depot_idx in nbrs else nbrs[0]
            used[curr, nxt] = used[nxt, curr] = 1
            route.append(nxt)
            if nxt == depot_idx:
                break
            visited.add(nxt)
            prev, curr = curr, nxt

            if len(route) > V + 1:
                route.append(depot_idx)
                was_truncated = True
                break

        routes.append(route)
        if was_truncated:
            truncated += 1

    unvisited = sorted(set(range(V)) - visited)
    return routes, unvisited, truncated


def nexco_decode_final_state(
    final_state: np.ndarray,
    points: np.ndarray,
    demands: np.ndarray,
    capacity: float = 1.0,
    depot_idx: int = 0,
    no_dist_div: bool = False,
) -> Tuple[np.ndarray, str]:
    """Decode the NEXCO final state to a flat ``[0, …, 0]`` route.
 
    Fast path: walk the binary adjacency. Used when every customer is
    reached and no route is dead-end-truncated.
 
    Fallback: feed ``state + 1e-6`` (symmetrised) to the cython greedy-edge
    solver. The +1e-6 ensures inactive edges have non-zero score so the
    sort doesn't degenerate; active edges (score 1+ε) still always beat
    inactive ones (score ε), so existing commitments are preserved and
    the rest is filled by distance.
 
    Returns:
        flat_route:   ``np.int64`` array ``[0, …, 0]``
        decode_path:  ``'walk'`` or ``'fallback'``
    """
    routes, unvisited, truncated = nexco_walk_routes(final_state, depot_idx)

    if not unvisited and truncated == 0 and routes:
        flat = [depot_idx]
        for r in routes:
            flat.extend(r[1:])  # skip leading depot of subsequent routes
        return np.asarray(flat, dtype=np.int64), "walk"

    score_mat = final_state.astype(np.float64) + 1e-6
    score_mat = score_mat + score_mat.T  # cython expects symmetric input
    flat, _adj_out, _iters = cvrp_cython_merge(
        coords=points.astype(np.float64),
        adj_mat=score_mat,
        demands=demands.astype(np.float64),
        capacity=float(capacity),
        no_dist_div=no_dist_div,
    )
    return np.asarray(flat, dtype=np.int64), "fallback"


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics for the binary final state
# ─────────────────────────────────────────────────────────────────────────────

def nexco_state_diagnostics(
    final_state: torch.Tensor,
    gt_adj: torch.Tensor,
    used_fallback: bool,
) -> dict:
    """Diagnostics for a NEXCO 0/1 final state.
 
    Args:
        final_state: ``(V, V)`` binary adjacency from the last NAE step.
        gt_adj:      ``(V, V)`` binary GT adjacency.
        used_fallback: whether the cython fallback was needed.
    """
    V = final_state.shape[0]
    state = (final_state > 0.5).float()
    gt = (gt_adj > 0).float()

    # Count edges in the upper triangle to avoid double-counting symmetric pairs.
    state_u = torch.triu(state, diagonal=1)
    gt_u = torch.triu(gt, diagonal=1)
    n_pred = state_u.sum().item()
    n_gt = gt_u.sum().item()
    n_correct = (state_u * gt_u).sum().item()

    recall = n_correct / max(n_gt, 1.0)
    precision = n_correct / max(n_pred, 1.0)

    # Customer degrees (skip depot row).
    cust_degrees = state[1:].sum(dim=-1)
    n_unvisited = int((cust_degrees == 0).sum().item())
    n_dangling = int((cust_degrees == 1).sum().item())
    n_overdegree = int((cust_degrees > 2).sum().item())
    completeness = 1.0 - (n_unvisited / max(V - 1, 1))

    depot_degree = int(state[0].sum().item())
    n_routes = depot_degree / 2.0

    return {
        "diag_edge_recall":    float(recall),
        "diag_edge_precision": float(precision),
        "diag_completeness":   float(completeness),
        "diag_n_unvisited":    int(n_unvisited),
        "diag_n_dangling":     int(n_dangling),
        "diag_n_overdegree":   int(n_overdegree),
        "diag_n_routes":       float(n_routes),
        "diag_n_pred_edges":   int(n_pred),
        "diag_used_fallback":  1.0 if used_fallback else 0.0,
    }
