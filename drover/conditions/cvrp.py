"""
CVRP analog of eval_util.py.

Routes are encoded as flat lists with a sentinel depot value separating
per-vehicle paths, e.g.

    [DEPOT, c1, c2, c3, DEPOT, c4, c5, DEPOT, c6, c7, c8, DEPOT]

representing 3 vehicles. The trailing depot may or may not be present;
this module accepts either form. Customer ids are integers != DEPOT.

The condition-data strings stored alongside training/eval samples use
1-based customer ids, matching the convention in eval_util.py for TSP.
The dispatcher `eval_cvrp_cond` performs the `c - 1` shift internally so
that the route argument is in the SAME encoding as your model emits.

NOTE on the depot value
-----------------------
This file uses `DEPOT = 0` by default (matching the generators in
cvrp_subroute.py / cvrp_same_route.py / etc.). If your downstream
representation shifts customers down by one and uses some other depot
sentinel, set the `depot` keyword on each helper or call site.
"""

from __future__ import annotations

import ast
import re
from itertools import combinations, product
from typing import List, Optional, Sequence, Tuple, Union


# Reuse the TSP parsers — they're already robust enough for our string formats.
from drover.conditions.tsp import extract_list, parse_and_condition, _make_to_canonical
from drover.conditions.condition_type import ConditionType


DEPOT_DEFAULT = 0


# ===========================================================================
# Route splitting and edge extraction
# ===========================================================================

def split_cvrp_routes(
    flat: Sequence[int],
    depot: int = DEPOT_DEFAULT,
) -> List[List[int]]:
    """Split a flat CVRP solution into a list of per-vehicle routes.

    Each returned route contains ONLY customer ids (depot endpoints stripped).
    Empty routes (consecutive depots) are dropped.

    Examples
    --------
    >>> split_cvrp_routes([0, 1, 2, 0, 3, 4, 0])
    [[1, 2], [3, 4]]
    >>> split_cvrp_routes([0, 5, 0])
    [[5]]
    >>> split_cvrp_routes([])
    []
    """
    if len(flat) == 0:
        return []
    routes: List[List[int]] = []
    cur: List[int] = []
    for v in flat:
        if v == depot:
            if cur:
                routes.append(cur)
                cur = []
        else:
            cur.append(int(v))
    if cur:
        routes.append(cur)
    return routes


def vehicle_assignment(
    routes: List[List[int]],
) -> dict:
    """Map customer id -> 0-based vehicle index. Customers not appearing in
    any route are absent from the dict."""
    veh: dict = {}
    for v_idx, r in enumerate(routes):
        for c in r:
            veh[int(c)] = v_idx
    return veh


def cvrp_intra_route_edges(
    routes: List[List[int]],
    *,
    undirected: bool = True,
) -> set:
    """Edges between consecutive CUSTOMERS within the same route.
    Depot-incident edges are intentionally excluded — none of the CVRP
    constraints in this module reference them, and treating them naively
    creates spurious matches across vehicles."""
    edges: set = set()
    for r in routes:
        for a, b in zip(r[:-1], r[1:]):
            a, b = int(a), int(b)
            if a == b:
                continue
            if undirected:
                edges.add((min(a, b), max(a, b)))
            else:
                edges.add((a, b))
    return edges


# ===========================================================================
# CVRP_SUBROUTE: contiguous segment in some route, in order
# ===========================================================================

def has_cvrp_subroute(
    routes: List[List[int]],
    segment: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: 1 iff `segment` appears as an exact contiguous
    sub-sequence in some single route.

    Score: max overlap of any contiguous window in any route with the
    segment, normalised by segment length. (Captures "almost there".)
    """
    seg = [int(c) for c in segment]
    k = len(seg)
    if k == 0:
        return 1, 1.0

    # Strict: segment is a contiguous sub-sequence (forward or reversed) of some route.
    seg_rev = seg[::-1]
    for r in routes:
        if len(r) < k:
            continue
        for i in range(len(r) - k + 1):
            window = r[i:i + k]
            if window == seg or window == seg_rev:
                # Found exact (forward or reverse).
                return 1, 1.0

    # Soft score: longest common adjacent run of segment elements found in any
    # route, divided by k. Use sliding-window match counts (positional).
    best = 0
    seg_set = set(seg)
    for r in routes:
        if len(r) < k:
            # Best we can do is whatever fits; use full route length window.
            window_len = len(r)
            if window_len == 0:
                continue
            # count members of seg present in route, capped by k
            present = sum(1 for c in r if c in seg_set)
            best = max(best, min(present, k))
            continue
        for i in range(len(r) - k + 1):
            window = r[i:i + k]
            forward_hits = sum(1 for j in range(k) if window[j] == seg[j])
            reverse_hits = sum(1 for j in range(k) if window[j] == seg_rev[j])
            best = max(best, forward_hits, reverse_hits)
    score = best / k
    return 0, float(score)


# ===========================================================================
# CVRP_SAME_ROUTE: a set of customers all on the same vehicle
# ===========================================================================

def has_cvrp_same_route(
    routes: List[List[int]],
    members: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: 1 iff every member shares a single vehicle.

    Score: largest fraction of members co-located on any one vehicle,
    relative to the total member count. So if 4 of 5 members are on one
    vehicle and the 5th is elsewhere, score = 0.8.
    """
    members = [int(c) for c in members]
    k = len(members)
    if k == 0:
        return 1, 1.0

    members_set = set(members)
    # For each route, count how many members it covers; take the max.
    best = 0
    for r in routes:
        present = len(members_set.intersection(r))
        if present > best:
            best = present
    score = best / k
    success = 1 if best == k else 0
    return success, float(score)


# ===========================================================================
# CVRP_DIFFERENT_ROUTES: a set of customers on pairwise different vehicles
# ===========================================================================

def has_cvrp_different_routes(
    routes: List[List[int]],
    members: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: 1 iff every member is on a distinct vehicle and
    every member is visited.

    Score: number of distinct vehicle-indices used by visited members,
    divided by the member count. So if 3 of 4 members each get their own
    vehicle and the 4th is unvisited, score = 3/4 = 0.75. If all 4 share
    the same vehicle, score = 1/4 = 0.25.
    """
    members = [int(c) for c in members]
    k = len(members)
    if k == 0:
        return 1, 1.0

    veh = vehicle_assignment(routes)
    visited_vehicles = [veh[c] for c in members if c in veh]
    distinct = len(set(visited_vehicles))
    score = distinct / k
    # Strict success: all visited AND all distinct.
    success = 1 if (len(visited_vehicles) == k and distinct == k) else 0
    return success, float(score)


# ===========================================================================
# CVRP_ROUTE_COUNT: at most K vehicles used
# ===========================================================================

def has_cvrp_route_count(
    routes: List[List[int]],
    K: int,
) -> Tuple[int, float]:
    """Strict success: 1 iff used vehicles <= K.

    Score: 1 if satisfied; otherwise max(0, K / used) — a fractional
    measure of how much we exceeded the cap (e.g., used 6 with K=4
    gives 4/6 = 0.667).
    """
    used = len(routes)
    if used <= K:
        return 1, 1.0
    return 0, float(K / max(used, 1))


# ===========================================================================
# CVRP_FIRST_IN_ROUTE / CVRP_LAST_IN_ROUTE: position within a route
# ===========================================================================

def _has_cvrp_depot_adjacent(
    routes: List[List[int]],
    x: int,
) -> Tuple[int, float]:
    """Shared implementation for CVRP_FIRST_IN_ROUTE / CVRP_LAST_IN_ROUTE.

    CVRP here is UNDIRECTED, so "first in route" and "last in route" both
    reduce to the same physical condition: there is an edge between the
    depot and `x`, i.e. `x` sits at *either* endpoint of its route. A route
    `[0, a, b, c, 0]` may be traversed in either direction, so both `a`
    (edge 0-a) and `c` (edge c-0) are depot-adjacent.

    Strict success: 1 iff `x` is at position 0 or the last position of its
    route. Single-customer routes trivially satisfy this.

    Score (linear decay by distance to the *nearer* endpoint, normalised by
    the worst-case distance n - 1):
      1.0 if x is at either endpoint,
      lower the deeper x sits in the interior,
      0.0 if x is unvisited.
    """
    x = int(x)
    for r in routes:
        if x in r:
            pos = r.index(x)
            n = len(r)
            if pos == 0 or pos == n - 1:
                return 1, 1.0
            # Distance to whichever endpoint is closer (n >= 3 here).
            d = min(pos, n - 1 - pos)
            score = 1.0 - d / (n - 1)
            return 0, float(score)
    return 0, 0.0


def has_cvrp_first_in_route(
    routes: List[List[int]],
    x: int,
) -> Tuple[int, float]:
    """Strict success: 1 iff there is an edge between the depot and `x`
    (undirected CVRP — `x` at either endpoint of its route qualifies).
    See `_has_cvrp_depot_adjacent` for the score definition."""
    return _has_cvrp_depot_adjacent(routes, x)


def has_cvrp_last_in_route(
    routes: List[List[int]],
    x: int,
) -> Tuple[int, float]:
    """Strict success: 1 iff there is an edge between the depot and `x`
    (undirected CVRP — `x` at either endpoint of its route qualifies).
    Identical to `has_cvrp_first_in_route` by undirected symmetry."""
    return _has_cvrp_depot_adjacent(routes, x)


# ===========================================================================
# CVRP_FORBIDDEN_EDGE: listed customer-customer edges absent from all routes
# ===========================================================================

def has_cvrp_no_forbidden_edges(
    routes: List[List[int]],
    forbidden: Sequence[Tuple[int, int]],
) -> Tuple[int, float]:
    """Strict success: 1 iff none of `forbidden` appear as intra-route
    customer-customer edges. Depot-touching pairs are excluded.

    Score: fraction of forbidden edges actually absent from the routes.
    No forbidden edges -> (1, 1.0).
    """
    if not forbidden:
        return 1, 1.0
    forbid_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in forbidden}
    intra = cvrp_intra_route_edges(routes, undirected=True)
    violations = sum(1 for e in forbid_set if e in intra)
    total = len(forbid_set)
    score = (total - violations) / total
    success = 1 if violations == 0 else 0
    return success, float(score)


# ===========================================================================
# CVRP_ENFORCED_EDGES: listed customer-customer edges present in some route
# ===========================================================================

def has_cvrp_required_edges(
    routes: List[List[int]],
    required: Sequence[Tuple[int, int]],
) -> Tuple[int, float]:
    """Strict success: 1 iff every required edge appears as a consecutive
    customer-customer pair in some route. Depot-touching pairs are excluded.

    Score: fraction of required edges actually present.
    No required edges -> (1, 1.0).
    """
    if not required:
        return 1, 1.0
    req_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in required}
    intra = cvrp_intra_route_edges(routes, undirected=True)
    present = sum(1 for e in req_set if e in intra)
    total = len(req_set)
    score = present / total
    success = 1 if present == total else 0
    return success, float(score)


# ===========================================================================
# CVRP_OR_CONSTRAINT: anchor adjacent to one of two options
# ===========================================================================

def has_cvrp_or_constraint(
    routes: List[List[int]],
    anchor: int,
    options: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: 1 iff `anchor` is adjacent (intra-route) to at
    least one node in `options`.

    Score: 1.0 if satisfied, otherwise 0.0. (Binary by nature — there's
    no graceful soft middle ground for an OR adjacency.)
    """
    anchor = int(anchor)
    options_set = {int(o) for o in options}
    for r in routes:
        for u, v in zip(r[:-1], r[1:]):
            if u == anchor and v in options_set:
                return 1, 1.0
            if v == anchor and u in options_set:
                return 1, 1.0
    return 0, 0.0


# ===========================================================================
# Zero-shot compositions (CondTypes 60-67): DNFs over the trained primitives
# ===========================================================================
#
# Each zero-shot type holds iff every primitive of at least one branch holds.
# The branches are shared with the label generator
# (data_generation_cvrp/cvrp_zero_shot.py), so labels and test scoring use
# the same predicate. Extras are Python literals with customer ids (or
# NodeIdx labels; `to_c` maps them to canonical ids). Edges are [a, b].
#
#   60 EDGE_2CNF               [[e1, e2], [e3, e4]]    (e1 or e2) and (e3 or e4)
#   61 K_OF_M_EDGES            [[e1, e2, e3], k]       at least k of the edges
#   62 DISJUNCTIVE_SUBROUTE    [[a, b, c], [d, e, f]]  one segment contiguous, in order
#   63 EDGE_BUNDLES            [[e1, e2], [e3, e4]]    (e1 and e2) or (e3 and e4)
#   64 TOGETHER_APART          [[a, b], [c]]           a, b share a vehicle; c is not on it
#   65 VEHICLE_OR              [k, a, b]               k shares a vehicle with a or with b
#   66 ROUTE_START             [a, b, c]               a route opens a, b, c (either end)
#   67 K_OF_M_FIRST            [[a, b, c], k]          at least k are depot-adjacent
#   68 GROUP_OR                [[a, b], [c, d]]        a, b share a vehicle, or c, d do
#   69 K_OF_M_SAME             [x, [a, b, c], k]       at least k of them share x's vehicle
#   70 EDGE_OR                 [e1, e2]                e1 or e2
#   71 FIRST_OR                [a, b]                  a or b is depot-adjacent
#   72 NOT_BOTH_EDGES          [e1, e2]                not both e1 and e2
#   73 DIFFERENT_OR            [k, a, b]               k is not on one vehicle with both a and b
#   74 SAME_OR_EDGE            [[k, a], [b, c]]        k, a share a vehicle, or edge (b, c) is used
#   75 SUBROUTE_OR_SAME        [[a, b, c], [d, e]]     segment a-b-c contiguous, or d, e share a vehicle
#   76 PAIR_AMONG_THREE        [a, b, c]               at least two of them share a vehicle
#   77 K_OF_M_SAME_PAIRS       [[a, b], [c, d], [e, f]] at least two pairs each share a vehicle
#   78 VEHICLE_OR_3            [k, a, b, c]            k shares a vehicle with a, b or c
#   79 GROUP_OR_3              [[a, b], [c, d], [e, f]] some pair shares a vehicle
#   80 EDGE_OR_3               [e1, e2, e3]            at least one of the edges

_SUBROUTE = ConditionType.CVRP_SUBROUTE.value
_SAME = ConditionType.CVRP_SAME_ROUTE.value
_DIFFERENT = ConditionType.CVRP_DIFFERENT_ROUTES.value
_FIRST = ConditionType.CVRP_FIRST_IN_ROUTE.value
_FORBIDDEN = ConditionType.CVRP_FORBIDDEN_EDGE.value
_ENFORCED = ConditionType.CVRP_ENFORCED_EDGES.value

_PRIMITIVE_CHECKS = {
    _SUBROUTE: has_cvrp_subroute,
    _SAME: has_cvrp_same_route,
    _DIFFERENT: has_cvrp_different_routes,
    _FIRST: has_cvrp_first_in_route,
    _FORBIDDEN: has_cvrp_no_forbidden_edges,
    _ENFORCED: has_cvrp_required_edges,
}


def cvrp_zero_shot_branches(condition_type: int, extra, to_c=int) -> list:
    """DNF of a zero-shot type: a list of branches, each a list of
    ``(primitive CondType, args)`` with canonical customer ids."""
    ct = int(condition_type)
    ids = lambda xs: [to_c(x) for x in xs]
    edges = lambda es: [tuple(ids(e)) for e in es]

    if ct == ConditionType.CVRP_EDGE_2CNF.value:
        return [[(_ENFORCED, edges(choice))] for choice in product(*extra)]
    if ct == ConditionType.CVRP_K_OF_M_EDGES.value:
        cands, k = extra
        return [[(_ENFORCED, edges(sub))] for sub in combinations(cands, int(k))]
    if ct == ConditionType.CVRP_DISJUNCTIVE_SUBROUTE.value:
        return [[(_SUBROUTE, ids(seg))] for seg in extra]
    if ct == ConditionType.CVRP_EDGE_BUNDLES.value:
        return [[(_ENFORCED, edges(bundle))] for bundle in extra]
    if ct == ConditionType.CVRP_TOGETHER_APART.value:
        together, apart = ids(extra[0]), ids(extra[1])
        # The members share one vehicle, so "c is not on it" is "c is on a
        # different vehicle than the first member".
        return [[(_SAME, together)] + [(_DIFFERENT, [together[0], c]) for c in apart]]
    if ct == ConditionType.CVRP_VEHICLE_OR.value:
        k, a, b = ids(extra)
        return [[(_SAME, [k, a])], [(_SAME, [k, b])]]
    if ct == ConditionType.CVRP_ROUTE_START.value:
        seg = ids(extra)
        # Contiguous segment whose head is depot-adjacent: the route opens
        # with the segment, or (undirected) closes with its reversal.
        return [[(_SUBROUTE, seg), (_FIRST, seg[0])]]
    if ct == ConditionType.CVRP_K_OF_M_FIRST.value:
        cands, k = extra
        return [[(_FIRST, c) for c in sub] for sub in combinations(ids(cands), int(k))]
    if ct == ConditionType.CVRP_GROUP_OR.value:
        return [[(_SAME, ids(group))] for group in extra]
    if ct == ConditionType.CVRP_K_OF_M_SAME.value:
        x, cands, k = extra
        return [[(_SAME, [to_c(x)] + list(sub))] for sub in combinations(ids(cands), int(k))]
    if ct == ConditionType.CVRP_EDGE_OR.value:
        return [[(_ENFORCED, edges([e]))] for e in extra]
    if ct == ConditionType.CVRP_FIRST_OR.value:
        return [[(_FIRST, c)] for c in ids(extra)]
    if ct == ConditionType.CVRP_NOT_BOTH_EDGES.value:
        # not (e1 and e2) == (e1 absent) or (e2 absent)
        return [[(_FORBIDDEN, edges([e]))] for e in extra]
    if ct == ConditionType.CVRP_DIFFERENT_OR.value:
        # not (k with a and k with b) == (k apart from a) or (k apart from b)
        k, a, b = ids(extra)
        return [[(_DIFFERENT, [k, a])], [(_DIFFERENT, [k, b])]]
    if ct == ConditionType.CVRP_SAME_OR_EDGE.value:
        pair, edge = extra
        return [[(_SAME, ids(pair))], [(_ENFORCED, edges([edge]))]]
    if ct == ConditionType.CVRP_SUBROUTE_OR_SAME.value:
        seg, pair = extra
        return [[(_SUBROUTE, ids(seg))], [(_SAME, ids(pair))]]
    if ct == ConditionType.CVRP_PAIR_AMONG_THREE.value:
        return [[(_SAME, list(pair))] for pair in combinations(ids(extra), 2)]
    if ct == ConditionType.CVRP_K_OF_M_SAME_PAIRS.value:
        return [[(_SAME, ids(p)) for p in sub] for sub in combinations(extra, 2)]
    if ct == ConditionType.CVRP_VEHICLE_OR_3.value:
        k, *opts = ids(extra)
        return [[(_SAME, [k, o])] for o in opts]
    if ct == ConditionType.CVRP_GROUP_OR_3.value:
        return [[(_SAME, ids(p))] for p in extra]
    if ct == ConditionType.CVRP_EDGE_OR_3.value:
        return [[(_ENFORCED, edges([e]))] for e in extra]
    raise NotImplementedError(f"Not a CVRP zero-shot type: {ct}")


def has_cvrp_zero_shot(
    routes: List[List[int]],
    branches: list,
) -> Tuple[int, float]:
    """Strict success: 1 iff every primitive of some branch holds.

    Score: the best branch's mean primitive score.
    """
    best = 0.0
    for branch in branches:
        results = [_PRIMITIVE_CHECKS[ct](routes, args) for ct, args in branch]
        if all(s == 1 for s, _ in results):
            return 1, 1.0
        best = max(best, sum(sc for _, sc in results) / len(results))
    return 0, float(best)


# ===========================================================================

def extract_position_extra(s: str) -> Tuple[int, str]:
    """Parse the Extra field for FIRST/LAST_IN_ROUTE, written by
    cvrp_route_position.py as e.g.  '7 first'  or  '12 last'."""
    s = s.strip()
    m = re.match(r'^\s*(-?\d+)\s+(first|last)\s*$', s, re.IGNORECASE)
    if m:
        return int(m.group(1)), m.group(2).lower()
    # Fallback: just an integer (caller can supply position from CondType id).
    nums = re.findall(r'-?\d+', s)
    if not nums:
        raise ValueError(f"Could not parse position-extra: {s!r}")
    return int(nums[0]), ""


# ===========================================================================
# Top-level dispatcher
# ===========================================================================

def eval_cvrp_cond(
    flat_route: Sequence[int],
    condition: Sequence[str],
    condition_type: Union[int, ConditionType],
    *,
    depot: int = DEPOT_DEFAULT,
    node_idx: Optional[Sequence[int]] = None,
) -> Tuple[int, float]:
    """Evaluate one CVRP condition on a flat-route encoding.

    Parameters
    ----------
    flat_route
        Flat list (or 1-D array) of integers: depot-separated customer ids,
        in the SAME id space the condition strings reference (the raw 1-based
        ids the generator emits — depot=0 and customers=1..N, matching what
        `merge_cvrp_routes` and the dataset GT both produce). The constraint
        ids are compared against the route ids without any internal shift,
        so route and constraint MUST share the same id space.
    condition
        A 1-element sequence whose [0] entry is the Extra string from the
        sample line (the same payload the TSP eval_util consumes).
    condition_type
        Either a ConditionType member, an int, or anything with `.value` /
        `.item()` (matches eval_util.eval_cond's normalisation).
    depot
        Sentinel value separating routes in flat_route. Defaults to 0 to
        match the dataset/merge convention; pass another value only if you
        have shifted the entire id space and need a non-conflicting depot
        sentinel.
    node_idx
        Optional per-instance ``NodeIdx`` field written by relabel.py: a
        length-N permutation where ``node_idx[j]`` is the random label of
        canonical customer ``j + 1`` (depot excluded — relabel.py never
        relabels the depot). When given, every *customer* id in the
        (relabelled) Extra is inverted back to its canonical id before the
        constraint is checked; non-customer parameters (CVRP_ROUTE_COUNT's K)
        are left untouched. ``flat_route`` itself stays canonical and is not
        modified. When ``None`` (legacy), behaviour is unchanged.

    Returns
    -------
    (strict_success, score) : (int, float)
        strict_success in {0, 1}; score in [0, 1].
    """
    # Normalise condition_type (mirrors eval_util.eval_cond).
    if hasattr(condition_type, 'item'):
        condition_type = condition_type.item()
    if hasattr(condition_type, 'value'):
        condition_type = condition_type.value
    condition_type = int(condition_type)

    # STANDARD passes through unchanged.
    if condition_type == ConditionType.STANDARD.value:
        return 1, 1.0

    # Relabel support: invert each Extra customer label back to its canonical
    # id. Legacy callers (node_idx=None) get an identity transform, so
    # behaviour is byte-for-byte unchanged when no NodeIdx is supplied.
    # eval_cvrp_cond compares ids directly (no -1 shift), so to_c yields the
    # canonical id in the SAME 1-based space the route uses.
    to_c = _make_to_canonical(node_idx)

    # All CVRP-specific types operate on the per-vehicle split.
    routes = split_cvrp_routes(flat_route, depot=depot)

    # AND fans out into sub-conditions of mixed CVRP / TSP types. We dispatch
    # CVRP types here and delegate any TSP-only sub-types back to eval_util.
    # (NOTE: AND is currently not emitted by the CVRP generators, but the
    # plumbing is symmetric to TSP for forward compatibility.)
    if condition_type == ConditionType.AND.value:
        sub_conditions = parse_and_condition(condition[0])
        results = []
        for sub_ctype, sub_cdata in sub_conditions:
            sub_ctype = int(sub_ctype)
            if _is_cvrp_type(sub_ctype):
                results.append(
                    eval_cvrp_cond(
                        flat_route, [sub_cdata], sub_ctype,
                        depot=depot, node_idx=node_idx,
                    )
                )
            else:
                # Defer to TSP evaluator. We pass the flat route as-is; if any
                # TSP sub-condition is present in a CVRP setting that's user
                # error to handle upstream.
                from drover.conditions.tsp import eval_cond as _tsp_eval_cond
                results.append(
                    _tsp_eval_cond(
                        flat_route, [sub_cdata], sub_ctype, node_idx=node_idx
                    )
                )
        all_success = int(all(r[0] == 1 for r in results))
        avg_score = sum(r[1] for r in results) / max(len(results), 1)
        return int(all_success), float(avg_score)

    # Routes from `merge_cvrp_routes` and the dataset's GT use 1-based
    # customer ids (depot=0, customers=1..N), and the constraint Extra
    # strings are also 1-based (the generators emit raw 1-based ids). We
    # therefore keep BOTH sides in 1-based id space — the previous `c - 1`
    # shift on the constraint side moved it to 0-based and silently
    # mismatched the route, returning spurious failures even on GT routes.
    if condition_type == ConditionType.CVRP_SUBROUTE.value:
        seg = [to_c(c) for c in extract_list(condition[0])]
        success, score = has_cvrp_subroute(routes, seg)

    elif condition_type == ConditionType.CVRP_SAME_ROUTE.value:
        members = [to_c(c) for c in extract_list(condition[0])]
        success, score = has_cvrp_same_route(routes, members)

    elif condition_type == ConditionType.CVRP_DIFFERENT_ROUTES.value:
        members = [to_c(c) for c in extract_list(condition[0])]
        success, score = has_cvrp_different_routes(routes, members)

    elif condition_type == ConditionType.CVRP_ROUTE_COUNT.value:
        # Extra is a single int K (a vehicle-count parameter, NOT a customer
        # id) — never relabelled, so `to_c` is intentionally not applied.
        K = int(extract_list(condition[0])[0]) if condition[0].strip().startswith("[") \
            else int(re.findall(r'-?\d+', condition[0])[0])
        success, score = has_cvrp_route_count(routes, K)

    elif condition_type in (
        ConditionType.CVRP_FIRST_IN_ROUTE.value,
        ConditionType.CVRP_LAST_IN_ROUTE.value,
    ):
        x_raw, pos_str = extract_position_extra(condition[0])
        x = to_c(x_raw)
        # Trust the CondType id over the position string when both are present.
        if condition_type == ConditionType.CVRP_FIRST_IN_ROUTE.value:
            success, score = has_cvrp_first_in_route(routes, x)
        else:
            success, score = has_cvrp_last_in_route(routes, x)

    elif condition_type == ConditionType.CVRP_FORBIDDEN_EDGE.value:
        forbidden = [(to_c(a), to_c(b)) for a, b in extract_list(condition[0])]
        success, score = has_cvrp_no_forbidden_edges(routes, forbidden)

    elif condition_type == ConditionType.CVRP_ENFORCED_EDGES.value:
        required = [(to_c(a), to_c(b)) for a, b in extract_list(condition[0])]
        success, score = has_cvrp_required_edges(routes, required)

    elif condition_type == ConditionType.CVRP_OR_CONSTRAINT.value:
        text_list = extract_list(condition[0])
        anchor = to_c(text_list[0])
        options = [to_c(opt) for opt in text_list[1:]]
        success, score = has_cvrp_or_constraint(routes, anchor, options)

    elif condition_type in _CVRP_ZERO_SHOT_TYPE_VALUES:
        branches = cvrp_zero_shot_branches(
            condition_type, ast.literal_eval(condition[0].strip()), to_c
        )
        success, score = has_cvrp_zero_shot(routes, branches)

    else:
        raise NotImplementedError(
            f"Unsupported CVRP condition type: {condition_type}. "
            f"Supported: {sorted(_CVRP_TYPE_VALUES)}"
        )

    return int(success), float(score)


# ===========================================================================
# Internal: which condition-type ints belong to the CVRP family
# ===========================================================================

_CVRP_TYPE_VALUES = frozenset({
    ConditionType.CVRP_SUBROUTE.value,
    ConditionType.CVRP_SAME_ROUTE.value,
    ConditionType.CVRP_DIFFERENT_ROUTES.value,
    ConditionType.CVRP_ROUTE_COUNT.value,
    ConditionType.CVRP_FIRST_IN_ROUTE.value,
    ConditionType.CVRP_LAST_IN_ROUTE.value,
    ConditionType.CVRP_FORBIDDEN_EDGE.value,
    ConditionType.CVRP_ENFORCED_EDGES.value,
    ConditionType.CVRP_OR_CONSTRAINT.value,
})

_CVRP_ZERO_SHOT_TYPE_VALUES = frozenset({
    ConditionType.CVRP_EDGE_2CNF.value,
    ConditionType.CVRP_K_OF_M_EDGES.value,
    ConditionType.CVRP_DISJUNCTIVE_SUBROUTE.value,
    ConditionType.CVRP_EDGE_BUNDLES.value,
    ConditionType.CVRP_TOGETHER_APART.value,
    ConditionType.CVRP_VEHICLE_OR.value,
    ConditionType.CVRP_ROUTE_START.value,
    ConditionType.CVRP_K_OF_M_FIRST.value,
    ConditionType.CVRP_GROUP_OR.value,
    ConditionType.CVRP_K_OF_M_SAME.value,
    ConditionType.CVRP_EDGE_OR.value,
    ConditionType.CVRP_FIRST_OR.value,
    ConditionType.CVRP_NOT_BOTH_EDGES.value,
    ConditionType.CVRP_DIFFERENT_OR.value,
    ConditionType.CVRP_SAME_OR_EDGE.value,
    ConditionType.CVRP_SUBROUTE_OR_SAME.value,
    ConditionType.CVRP_PAIR_AMONG_THREE.value,
    ConditionType.CVRP_K_OF_M_SAME_PAIRS.value,
    ConditionType.CVRP_VEHICLE_OR_3.value,
    ConditionType.CVRP_GROUP_OR_3.value,
    ConditionType.CVRP_EDGE_OR_3.value,
})
_CVRP_TYPE_VALUES = _CVRP_TYPE_VALUES | _CVRP_ZERO_SHOT_TYPE_VALUES


def _is_cvrp_type(ct: int) -> bool:
    return int(ct) in _CVRP_TYPE_VALUES
