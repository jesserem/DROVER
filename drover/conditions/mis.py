"""
MIS analog of eval_util.py / cvrp_eval_util.py.

Unlike TSP (a route) or CVRP (a depot-separated flat route), an MIS sample's
"solution" is a SET of selected vertices, recovered from the per-position 0/1
`label` vector the dataset stores. Evaluating an MIS constraint therefore needs
three things, all of which `parse_line` in test_dataset_correctness.py extracts
from one line:

    * n         : number of graph vertices (positions 0..n-1)
    * edges     : the undirected graph G as a list of (u, v) positional pairs
    * selected  : the chosen independent set S (positional 0-based vertex ids)

Id spaces
---------
The graph (edges + label vector) is ALWAYS positional, 0..n-1. The constraint
`Extra` string, however, is written in the EXTERNAL id space defined by the
per-instance `NodeIdx` prefix: `node_idx[i]` is the external id of position i.
So every *vertex* id in the Extra is inverted back to its 0-based position
before the constraint is checked (`_make_to_position`). Non-vertex parameters
(the cardinality quota k and its sense '>=' / '==' / '<=') are never relabelled.

When `node_idx is None` (a `--no-node_idx` dataset) the Extra already holds
positional 0-based ids, so the inversion is the identity.

Every MIS constraint is feasible only on an INDEPENDENT set, so each checker
folds an independence test into its verdict, exactly mirroring the `verify()`
predicates in the data_generation_mis generators:

    101 MIS_FORCED_INCLUSION  : S independent  AND  F ⊆ S
    102 MIS_FORBIDDEN_NODES   : S independent  AND  S ∩ B = ∅
    103 MIS_MUTUAL_EXCLUSION  : S independent  AND  |S ∩ g| ≤ 1 for every group g
    104 MIS_NODES_AT_LEAST_K  : S independent  AND  |S ∩ M| ≥ k
    105 MIS_NODES_EXACTLY_K   : S independent  AND  |S ∩ M| = k
    106 MIS_NODES_AT_MOST_K   : S independent  AND  |S ∩ M| ≤ k
    107 MIS_DISJUNCTIVE_OPEN  : S independent  AND  S ⊆ one region of {N_1..N_m, L}
                               (L = V minus the union of named sets, the remainder)

Returns, like the TSP/CVRP evaluators, an `(strict_success, score)` pair with
`strict_success ∈ {0, 1}` and `score ∈ [0, 1]`.
"""

from __future__ import annotations

import ast
from itertools import combinations
from typing import Dict, List, Sequence, Set, Tuple, Union

from drover.conditions.tsp import extract_list
from drover.conditions.condition_type import ConditionType


# ===========================================================================
# Graph helpers
# ===========================================================================

def build_adjacency(n: int, edges: Sequence[Tuple[int, int]]) -> Dict[int, Set[int]]:
    """Undirected adjacency dict over positions 0..n-1. Self-loops are dropped."""
    adj: Dict[int, Set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        u, v = int(u), int(v)
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return adj


def independence_detail(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
) -> Tuple[bool, float]:
    """Return (is_independent, score).

    `is_independent` is True iff no edge of G has both endpoints in S.
    `score` is the fraction of selected vertices that have NO selected
    neighbour (1.0 for an empty set), a graceful "how close to independent"
    measure for partially-violating model outputs.
    """
    S = set(int(v) for v in selected)
    if not S:
        return True, 1.0
    dirty = {u for u in S if adj.get(u, set()) & S}
    is_indep = len(dirty) == 0
    score = 1.0 - len(dirty) / len(S)
    return is_indep, float(score)


# ===========================================================================
# Per-constraint checkers. Each takes a prebuilt adjacency dict + the selected
# set (both positional, 0-based) plus the already-inverted constraint payload.
# ===========================================================================

def has_mis_forced_inclusion(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    forced: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: S independent AND every forced vertex is selected.

    Score: mean of the independence score and the fraction of forced vertices
    actually present in S.
    """
    S = set(int(v) for v in selected)
    F = [int(v) for v in forced]
    is_indep, indep_score = independence_detail(adj, S)
    if not F:
        inc_score = 1.0
        constraint_ok = True
    else:
        present = sum(1 for v in F if v in S)
        inc_score = present / len(F)
        constraint_ok = present == len(F)
    success = 1 if (is_indep and constraint_ok) else 0
    return success, float((indep_score + inc_score) / 2.0)


def has_mis_forbidden_nodes(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    forbidden: Sequence[int],
) -> Tuple[int, float]:
    """Strict success: S independent AND no forbidden vertex is selected.

    Score: mean of the independence score and the fraction of forbidden
    vertices that are correctly absent from S.
    """
    S = set(int(v) for v in selected)
    B = [int(v) for v in forbidden]
    is_indep, indep_score = independence_detail(adj, S)
    if not B:
        abs_score = 1.0
        constraint_ok = True
    else:
        absent = sum(1 for v in B if v not in S)
        abs_score = absent / len(B)
        constraint_ok = absent == len(B)
    success = 1 if (is_indep and constraint_ok) else 0
    return success, float((indep_score + abs_score) / 2.0)


def has_mis_mutual_exclusion(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    groups: Sequence[Sequence[int]],
) -> Tuple[int, float]:
    """Strict success: S independent AND every group contributes ≤ 1 vertex.

    Score: mean of the independence score and the fraction of groups that
    respect the one-pick limit.
    """
    S = set(int(v) for v in selected)
    is_indep, indep_score = independence_detail(adj, S)
    if not groups:
        grp_score = 1.0
        constraint_ok = True
    else:
        satisfied = sum(1 for g in groups if len(S & {int(v) for v in g}) <= 1)
        grp_score = satisfied / len(groups)
        constraint_ok = satisfied == len(groups)
    success = 1 if (is_indep and constraint_ok) else 0
    return success, float((indep_score + grp_score) / 2.0)


def has_mis_k_of_m(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    sense: str,
    k: int,
    members: Sequence[int],
) -> Tuple[int, float]:
    """k-of-m cardinality side constraint on a designated set M.

    Strict success: S independent AND the count c = |S ∩ M| satisfies the
    quota: c ≥ k for sense '>=', c = k for '==', c ≤ k for '<='. Mirrors
    `verify()` in mis_k_of_m.py (104 at_least / 105 exactly / 106 at_most).

    Score: mean of the independence score and a graceful cardinality score
    that degrades smoothly as c drifts from the quota.
    """
    S = set(int(v) for v in selected)
    M = set(int(v) for v in members)
    k = int(k)
    is_indep, indep_score = independence_detail(adj, S)
    c = len(S & M)

    if sense == ">=":
        constraint_ok = c >= k
        card_score = 1.0 if c >= k else (c / k if k > 0 else 1.0)
    elif sense == "<=":
        constraint_ok = c <= k
        card_score = 1.0 if c <= k else (k / c if c > 0 else 1.0)
    elif sense == "==":
        constraint_ok = c == k
        card_score = 1.0 if c == k else max(0.0, 1.0 - abs(c - k) / max(k, 1))
    else:
        raise ValueError(f"Unknown k-of-m sense: {sense!r}")

    success = 1 if (is_indep and constraint_ok) else 0
    return success, float((indep_score + card_score) / 2.0)


def has_mis_disjunctive_open(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    n: int,
    named: Sequence[Sequence[int]],
) -> Tuple[int, float]:
    """Open disjunctive regions (107).

    The named sets N_1..N_m plus the unmentioned remainder L = V \\ ⋃ N_i
    partition the vertex set V = {0..n-1}. Strict success: S independent AND
    confined to exactly one region of {N_1, ..., N_m, L}. An empty S is
    trivially confined. Mirrors `verify()` in mis_disjunctive_open.py.

    Score: mean of the independence score and the confinement score (the
    fraction of S that lies in its single most-populated region).
    """
    S = set(int(v) for v in selected)
    is_indep, indep_score = independence_detail(adj, S)

    if not S:
        return (1 if is_indep else 0), float((indep_score + 1.0) / 2.0)

    # Build the full partition: each named set, then the leftover remainder L.
    regions = [set(int(v) for v in g) for g in named]
    union_named: Set[int] = set().union(*regions) if regions else set()
    leftover = set(range(int(n))) - union_named
    regions = regions + [leftover]

    # Home region index for every position (the partition is exhaustive).
    home: Dict[int, int] = {}
    for idx, r in enumerate(regions):
        for v in r:
            home[v] = idx

    # Tally how many selected vertices fall in each region they touch. A
    # selected vertex outside [0, n) has no home and counts as a violation.
    counts: Dict[int, int] = {}
    for v in S:
        if v in home:
            counts[home[v]] = counts.get(home[v], 0) + 1
    in_partition = sum(counts.values())

    confined = (len(counts) == 1) and (in_partition == len(S))
    dominant = max(counts.values()) if counts else 0
    conf_score = dominant / len(S)

    success = 1 if (is_indep and confined) else 0
    return success, float((indep_score + conf_score) / 2.0)


# ===========================================================================
# Zero-shot compositions (CondTypes 120-127): DNFs over the trained primitives
# ===========================================================================
#
# Each zero-shot type holds iff every primitive of at least one branch holds
# (each primitive check also requires S to be independent). The branches are
# shared with the label generator (data_generation_mis/mis_zero_shot.py), so
# labels and test scoring use the same predicate. Extras are Python literals
# with NodeIdx labels; `to_pos` maps them to positions. Counts are parameters.
#
#   120 EXCLUSION_OR             [[a, b, c], [d, e, f]]   <= 1 of G1, or <= 1 of G2
#   121 FORCED_BUNDLE_OR         [[a, b], [c, d]]         a and b selected, or c and d
#   122 IMPLICATION              [a, b]                   a selected -> b selected
#   123 FORCED_AND_FORBIDDEN     [[F...], [B...]]         F selected and B not selected
#   124 RANGE_COUNT              [k_lo, k_hi, [M...]]     k_lo <= |S cap M| <= k_hi
#   125 FORBIDDEN_BUNDLE_OR      [[a, b], [c, d]]         a and b out, or c and d out
#   126 COUNT_OR                 [k, [M1...], [M2...]]    >= k of M1, or >= k of M2
#   127 FORBIDDEN_AND_AT_LEAST   [a, k, [M...]]           a not selected and >= k of M
#   128 ANCHORED_OR              [a, [b, c]]              a selected, and b or c selected
#   129 GROUP_COVER              [[G1...], [G2...], ...]  >= 1 of every group
#   130 FORCED_AND_AT_LEAST      [[F...], k, [M...]]      F selected and >= k of M
#   131 COUNT_AND                [k, [M1...], [M2...]]    >= k of M1 and >= k of M2
#   132 K_OF_GROUPS              [k, [[G1...], ...]]      >= 1 of at least k of the groups
#   133 EXACTLY_ONE_EACH         [[G1...], [G2...], ...]  exactly 1 of every group
#   134 FORCED_OR_COUNT          [a, k, [M...]]           a selected, or >= k of M
#   135 FORCED_OR_PAIR           [a, [b, c]]              a selected, or b and c selected
#   136 PAIR_OR_COUNT            [[a, b], k, [M...]]      a and b selected, or >= k of M
#   137 K_OF_PAIRS               [[a, b], [c, d], ...]    some pair fully selected
#   138 FORCED_OR_EXACT          [a, k, [M...]]           a selected, or exactly k of M
#   139 FORBIDDEN_OR_COUNT       [[B...], k, [M...]]      all of B left out, or >= k of M
#   140 FORCED2_OR_COUNT         [[a, b], k, [M...]]      a selected, or b selected, or >= k of M
#   141 FORCED_OR_RANGE          [a, k_lo, k_hi, [M...]]  a selected, or k_lo <= |S cap M| <= k_hi
#   142 FORCED2_OR_EXACT         [[a, b], k, [M...]]      a selected, or b selected, or exactly k of M

_FORCED = ConditionType.MIS_FORCED_INCLUSION.value
_FORBIDDEN = ConditionType.MIS_FORBIDDEN_NODES.value
_EXCLUSION = ConditionType.MIS_MUTUAL_EXCLUSION.value
_AT_LEAST = ConditionType.MIS_NODES_AT_LEAST_K.value
_AT_MOST = ConditionType.MIS_NODES_AT_MOST_K.value

_PRIMITIVE_CHECKS = {
    _FORCED: lambda adj, S, nodes: has_mis_forced_inclusion(adj, S, nodes),
    _FORBIDDEN: lambda adj, S, nodes: has_mis_forbidden_nodes(adj, S, nodes),
    _EXCLUSION: lambda adj, S, group: has_mis_mutual_exclusion(adj, S, [group]),
    _AT_LEAST: lambda adj, S, km: has_mis_k_of_m(adj, S, ">=", km[0], km[1]),
    _AT_MOST: lambda adj, S, km: has_mis_k_of_m(adj, S, "<=", km[0], km[1]),
}


def mis_zero_shot_branches(condition_type: int, extra, to_pos=int) -> list:
    """DNF of a zero-shot type: a list of branches, each a list of
    ``(primitive CondType, args)`` with 0-based positions. Args are a node
    list, or ``(k, nodes)`` for the counting primitives."""
    ct = int(condition_type)
    pos = lambda xs: [to_pos(x) for x in xs]

    if ct == ConditionType.MIS_EXCLUSION_OR.value:
        return [[(_EXCLUSION, pos(g))] for g in extra]
    if ct == ConditionType.MIS_FORCED_BUNDLE_OR.value:
        return [[(_FORCED, pos(g))] for g in extra]
    if ct == ConditionType.MIS_IMPLICATION.value:
        a, b = pos(extra)
        return [[(_FORBIDDEN, [a])], [(_FORCED, [b])]]
    if ct == ConditionType.MIS_FORCED_AND_FORBIDDEN.value:
        forced, forbidden = extra
        return [[(_FORCED, pos(forced)), (_FORBIDDEN, pos(forbidden))]]
    if ct == ConditionType.MIS_RANGE_COUNT.value:
        k_lo, k_hi, members = extra
        m = pos(members)
        return [[(_AT_LEAST, (int(k_lo), m)), (_AT_MOST, (int(k_hi), m))]]
    if ct == ConditionType.MIS_FORBIDDEN_BUNDLE_OR.value:
        return [[(_FORBIDDEN, pos(g))] for g in extra]
    if ct == ConditionType.MIS_COUNT_OR.value:
        k, m1, m2 = extra
        return [[(_AT_LEAST, (int(k), pos(m)))] for m in (m1, m2)]
    if ct == ConditionType.MIS_FORBIDDEN_AND_AT_LEAST.value:
        a, k, members = extra
        return [[(_FORBIDDEN, [to_pos(a)]), (_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_ANCHORED_OR.value:
        a, options = extra
        return [[(_FORCED, [to_pos(a), to_pos(o)])] for o in options]
    if ct == ConditionType.MIS_GROUP_COVER.value:
        return [[(_AT_LEAST, (1, pos(g))) for g in extra]]
    if ct == ConditionType.MIS_FORCED_AND_AT_LEAST.value:
        forced, k, members = extra
        return [[(_FORCED, pos(forced)), (_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_COUNT_AND.value:
        k, m1, m2 = extra
        return [[(_AT_LEAST, (int(k), pos(m1))), (_AT_LEAST, (int(k), pos(m2)))]]
    if ct == ConditionType.MIS_K_OF_GROUPS.value:
        k, groups = extra
        return [[(_AT_LEAST, (1, pos(g))) for g in sub] for sub in combinations(groups, int(k))]
    if ct == ConditionType.MIS_EXACTLY_ONE_EACH.value:
        return [[p for g in extra for p in ((_AT_LEAST, (1, pos(g))), (_AT_MOST, (1, pos(g))))]]
    if ct == ConditionType.MIS_FORCED_OR_COUNT.value:
        a, k, members = extra
        return [[(_FORCED, [to_pos(a)])], [(_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_FORCED_OR_PAIR.value:
        a, pair = extra
        return [[(_FORCED, [to_pos(a)])], [(_FORCED, pos(pair))]]
    if ct == ConditionType.MIS_PAIR_OR_COUNT.value:
        pair, k, members = extra
        return [[(_FORCED, pos(pair))], [(_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_K_OF_PAIRS.value:
        return [[(_FORCED, pos(p))] for p in extra]
    if ct == ConditionType.MIS_FORCED_OR_EXACT.value:
        a, k, members = extra
        m = pos(members)
        return [[(_FORCED, [to_pos(a)])], [(_AT_LEAST, (int(k), m)), (_AT_MOST, (int(k), m))]]
    if ct == ConditionType.MIS_FORBIDDEN_OR_COUNT.value:
        bundle, k, members = extra
        return [[(_FORBIDDEN, pos(bundle))], [(_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_FORCED2_OR_COUNT.value:
        (a, b), k, members = extra
        return [[(_FORCED, [to_pos(a)])], [(_FORCED, [to_pos(b)])], [(_AT_LEAST, (int(k), pos(members)))]]
    if ct == ConditionType.MIS_FORCED_OR_RANGE.value:
        a, k_lo, k_hi, members = extra
        m = pos(members)
        return [[(_FORCED, [to_pos(a)])], [(_AT_LEAST, (int(k_lo), m)), (_AT_MOST, (int(k_hi), m))]]
    if ct == ConditionType.MIS_FORCED2_OR_EXACT.value:
        (a, b), k, members = extra
        m = pos(members)
        return [[(_FORCED, [to_pos(a)])], [(_FORCED, [to_pos(b)])],
                [(_AT_LEAST, (int(k), m)), (_AT_MOST, (int(k), m))]]
    raise NotImplementedError(f"Not an MIS zero-shot type: {ct}")


def has_mis_zero_shot(
    adj: Dict[int, Set[int]],
    selected: Sequence[int],
    branches: list,
) -> Tuple[int, float]:
    """Strict success: 1 iff every primitive of some branch holds.

    Score: the best branch's mean primitive score.
    """
    best = 0.0
    for branch in branches:
        results = [_PRIMITIVE_CHECKS[ct](adj, selected, args) for ct, args in branch]
        if all(s == 1 for s, _ in results):
            return 1, 1.0
        best = max(best, sum(sc for _, sc in results) / len(results))
    return 0, float(best)


# ===========================================================================
# Extra-string parsing helpers
# ===========================================================================

def extract_groups(s: str) -> List[List[int]]:
    """Parse the MUTUAL_EXCLUSION Extra, a list of groups, e.g.
    '[[459, 867]]' -> [[459, 867]] or '[[1,2],[3,4,5]]' -> [[1,2],[3,4,5]]."""
    parsed = extract_list(s)
    if not parsed:
        return []
    # extract_list already validated every leaf is numeric; normalise the
    # shape to a list-of-lists (tolerate a single flat group like '[1, 2]').
    if all(isinstance(g, (list, tuple)) for g in parsed):
        return [[int(x) for x in g] for g in parsed]
    return [[int(x) for x in parsed]]


def extract_k_of_m_spec(s: str) -> Tuple[str, int, List[int]]:
    """Parse the k-of-m Extra, written by the generator as
    ``str([sense, k, m_labels])``, e.g. "['>=', 3, [12, 45, 78]]" ->
    ('>=', 3, [12, 45, 78]).

    Returns ``(sense, k, members)`` with `sense` normalised to one of
    {'>=', '==', '<='}. `members` are vertex ids in the Extra id space (the
    caller relabels them to positions); `sense` and `k` are parameters.
    """
    val = ast.literal_eval(s.strip())
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"Could not parse k-of-m spec: {s!r}")
    sense = str(val[0]).strip()
    k = int(val[1])
    members = [int(x) for x in val[2]]
    if sense in (">=", "ge", "≥"):
        sense = ">="
    elif sense in ("<=", "le", "≤"):
        sense = "<="
    elif sense in ("==", "=", "eq"):
        sense = "=="
    else:
        raise ValueError(f"Unknown k-of-m sense in spec: {s!r}")
    return sense, k, members


# ===========================================================================
# Relabel support (NodeIdx inversion to 0-based positions)
# ===========================================================================

def _make_to_position(node_idx):
    """Return ``f(extra_id) -> 0_based_position``.

    `node_idx` (the per-line NodeIdx prefix) maps position i -> external id
    ``node_idx[i]``; this inverts it. When ``node_idx is None`` the Extra
    already holds positional 0-based ids, so the transform is the identity.

    The mapping is NOT trusted: a non-injective NodeIdx, a non-integer label,
    or an Extra id with no NodeIdx entry raises ValueError so the caller
    surfaces the data error rather than silently mis-scoring.
    """
    if node_idx is None:
        return lambda v: int(v)
    inv: Dict[int, int] = {}
    for i, raw in enumerate(node_idx):
        try:
            label = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"NodeIdx[{i}] is not an integer: {raw!r}")
        if label in inv:
            raise ValueError(
                f"NodeIdx is not injective: label {label} maps to positions "
                f"{inv[label]} and {i}"
            )
        inv[label] = i

    def to_position(v):
        iv = int(v)
        if iv not in inv:
            raise ValueError(
                f"Extra references id {iv} with no NodeIdx entry "
                f"(generator / dataset inconsistency)"
            )
        return inv[iv]

    return to_position


# ===========================================================================
# Top-level dispatcher
# ===========================================================================

def eval_mis_cond(
    payload: Union[dict, Tuple],
    condition: Sequence[str],
    condition_type: Union[int, ConditionType],
    *,
    node_idx=None,
) -> Tuple[int, float]:
    """Evaluate one MIS condition.

    Parameters
    ----------
    payload
        The parsed graph + solution, as the dict produced by
        ``parse_line``: ``{"n": int, "edges": [(u, v), ...], "selected": [...]}``,
        all positional 0-based. (A 3-tuple ``(n, edges, selected)`` is also
        accepted.)
    condition
        A 1-element sequence whose [0] entry is the Extra string.
    condition_type
        A ConditionType member / int / tensor-or-numpy scalar (normalised like
        ``eval_util.eval_cond``).
    node_idx
        The per-line NodeIdx label list, or None. Vertex ids in the Extra are
        inverted back to 0-based positions with it; non-vertex parameters
        (distance-k separation, degree bound) are left untouched.

    Returns
    -------
    (strict_success, score) : (int, float)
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

    if isinstance(payload, dict):
        n = int(payload["n"])
        edges = payload["edges"]
        selected = payload["selected"]
    else:
        n, edges, selected = payload
        n = int(n)

    adj = build_adjacency(n, edges)
    selected = [int(v) for v in selected]
    to_pos = _make_to_position(node_idx)
    extra = condition[0]

    if condition_type == ConditionType.MIS_FORCED_INCLUSION.value:
        forced = [to_pos(v) for v in extract_list(extra)]
        success, score = has_mis_forced_inclusion(adj, selected, forced)

    elif condition_type == ConditionType.MIS_FORBIDDEN_NODES.value:
        forbidden = [to_pos(v) for v in extract_list(extra)]
        success, score = has_mis_forbidden_nodes(adj, selected, forbidden)

    elif condition_type == ConditionType.MIS_MUTUAL_EXCLUSION.value:
        groups = [[to_pos(v) for v in g] for g in extract_groups(extra)]
        success, score = has_mis_mutual_exclusion(adj, selected, groups)

    elif condition_type in (
        ConditionType.MIS_NODES_AT_LEAST_K.value,
        ConditionType.MIS_NODES_EXACTLY_K.value,
        ConditionType.MIS_NODES_AT_MOST_K.value,
    ):
        # sense + k are parameters (NOT relabelled); the designated set M is
        # made of vertex ids, so each member is inverted to a position.
        sense, k, members = extract_k_of_m_spec(extra)
        members = [to_pos(v) for v in members]
        success, score = has_mis_k_of_m(adj, selected, sense, k, members)

    elif condition_type == ConditionType.MIS_DISJUNCTIVE_OPEN.value:
        named = [[to_pos(v) for v in g] for g in extract_groups(extra)]
        success, score = has_mis_disjunctive_open(adj, selected, n, named)

    elif condition_type in _MIS_ZERO_SHOT_TYPE_VALUES:
        branches = mis_zero_shot_branches(
            condition_type, ast.literal_eval(extra.strip()), to_pos
        )
        success, score = has_mis_zero_shot(adj, selected, branches)

    else:
        raise NotImplementedError(
            f"Unsupported MIS condition type: {condition_type}. "
            f"Supported: {sorted(_MIS_TYPE_VALUES)}"
        )

    return int(success), float(score)


# ===========================================================================
# Internal: which condition-type ints belong to the MIS family
# ===========================================================================

_MIS_TYPE_VALUES = frozenset({
    ConditionType.MIS_FORCED_INCLUSION.value,
    ConditionType.MIS_FORBIDDEN_NODES.value,
    ConditionType.MIS_MUTUAL_EXCLUSION.value,
    ConditionType.MIS_NODES_AT_LEAST_K.value,
    ConditionType.MIS_NODES_EXACTLY_K.value,
    ConditionType.MIS_NODES_AT_MOST_K.value,
    ConditionType.MIS_DISJUNCTIVE_OPEN.value,
})

_MIS_ZERO_SHOT_TYPE_VALUES = frozenset({
    ConditionType.MIS_EXCLUSION_OR.value,
    ConditionType.MIS_FORCED_BUNDLE_OR.value,
    ConditionType.MIS_IMPLICATION.value,
    ConditionType.MIS_FORCED_AND_FORBIDDEN.value,
    ConditionType.MIS_RANGE_COUNT.value,
    ConditionType.MIS_FORBIDDEN_BUNDLE_OR.value,
    ConditionType.MIS_COUNT_OR.value,
    ConditionType.MIS_FORBIDDEN_AND_AT_LEAST.value,
    ConditionType.MIS_ANCHORED_OR.value,
    ConditionType.MIS_GROUP_COVER.value,
    ConditionType.MIS_FORCED_AND_AT_LEAST.value,
    ConditionType.MIS_COUNT_AND.value,
    ConditionType.MIS_K_OF_GROUPS.value,
    ConditionType.MIS_EXACTLY_ONE_EACH.value,
    ConditionType.MIS_FORCED_OR_COUNT.value,
    ConditionType.MIS_FORCED_OR_PAIR.value,
    ConditionType.MIS_PAIR_OR_COUNT.value,
    ConditionType.MIS_K_OF_PAIRS.value,
    ConditionType.MIS_FORCED_OR_EXACT.value,
    ConditionType.MIS_FORBIDDEN_OR_COUNT.value,
    ConditionType.MIS_FORCED2_OR_COUNT.value,
    ConditionType.MIS_FORCED_OR_RANGE.value,
    ConditionType.MIS_FORCED2_OR_EXACT.value,
})
_MIS_TYPE_VALUES = _MIS_TYPE_VALUES | _MIS_ZERO_SHOT_TYPE_VALUES


def _is_mis_type(ct: int) -> bool:
    return int(ct) in _MIS_TYPE_VALUES
