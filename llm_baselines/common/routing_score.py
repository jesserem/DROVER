"""Score routing solutions with DROVER's evaluator (AFL's scorer), shared by the AFL and two-stage baselines.

- base feasibility: TSP, one closed tour over every node exactly once; CVRP, `cvrp_check_feasibility`
  (every customer once, capacity per route);
- the preference: `eval_cond` (TSP) / `eval_cvrp_cond` (CVRP, after `cvrp_align_direction`, as in the CVRP test
  step) with the instance's NodeIdx;
- cost from the coordinates and the gap to the line's label route.
`meta` is `pcond_routing.instance`'s output; routes use the instance's node ids.
"""
from __future__ import annotations

import math

from drover.conditions.cvrp import eval_cvrp_cond
from drover.conditions.tsp import eval_cond
from drover.decoding.cvrp import cvrp_align_direction, cvrp_check_feasibility


def _length(pts, seq):
    return sum(math.dist(pts[i], pts[j]) for i, j in zip(seq[:-1], seq[1:]))


def score_tsp(meta, routes):
    pos = {lab: j for j, lab in enumerate(meta["ids"])}
    pts = meta["coords"]
    gt = [v - 1 for v in meta["label_route"]]
    gt_cost = _length(pts, gt)
    routes = [r for r in routes if r]
    if len(routes) != 1:
        return {"feasible": 0, "msg": f"{len(routes)} routes; a TSP tour is one route"}, gt_cost
    seq = list(routes[0])
    if len(seq) > 1 and seq[0] == seq[-1]:
        seq = seq[:-1]
    if sorted(seq) != sorted(meta["ids"]):
        return {"feasible": 0, "msg": "not every node exactly once"}, gt_cost
    tour = [pos[v] for v in seq]
    k = tour.index(0)
    tour = tour[k:] + tour[:k] + [0]   # merge_tours' closed form, as DROVER's tours reach eval_cond
    ok, s = eval_cond(tour, (meta["extra"],), meta["ct"], node_idx=meta["node_idx"])
    return {"feasible": 1, "success": int(ok), "score": s, "cost": _length(pts, tour)}, gt_cost


def score_cvrp(meta, routes):
    pos = {lab: j + 1 for j, lab in enumerate(meta["ids"])}
    pts = [meta["depot"]] + meta["coords"]
    gt = [v for v in meta["label_route"] if v >= 0]
    gt_cost = _length(pts, gt)
    flat = [0]
    for r in routes:
        cust = [v for v in r if v != 0]
        if cust:
            flat += [pos[v] for v in cust] + [0]
    ok_feas, msg = cvrp_check_feasibility(flat, [0] + meta["demands"], meta["capacity"])
    if not ok_feas:
        return {"feasible": 0, "msg": msg}, gt_cost
    aligned = list(cvrp_align_direction(flat, meta["ct"], meta["extra"], node_idx=meta["node_idx"]))
    ok, s = eval_cvrp_cond(aligned, (meta["extra"],), meta["ct"], node_idx=meta["node_idx"])
    return {"feasible": 1, "success": int(ok), "score": s, "cost": _length(pts, flat)}, gt_cost

