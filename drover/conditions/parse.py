"""Parse one PCond data line (TSP, CVRP or MIS) into its label solution, CondType, Extra and NodeIdx.

`parse_line` and its helpers, unchanged from the dataset correctness checker the PCond files were verified with.
"""

import re

import numpy as np

from drover.conditions.condition_type import ConditionType
from drover.conditions.cvrp import _is_cvrp_type
from drover.utils.instance_name import split_instance_name


# ===========================================================================
# Per-line parser. Auto-detects TSP vs CVRP from the CondType.
# ===========================================================================

# CVRP routes are fed to eval_cvrp_cond verbatim: raw 1-based customer ids
# with depot=0. eval_cvrp_cond keeps BOTH the route and the (canonical, or
# NodeIdx-inverted) Extra in 1-based id space and does no internal shift, so
# the route must NOT be remapped. (An earlier version shifted customers to
# 0-based with depot=-1 to match a since-removed `c-1` shift in
# eval_cvrp_cond; that remap is now a pure off-by-one and is dropped.)
CVRP_RUNTIME_DEPOT = 0


def _parse_cond_tail(tail: str):
    """Parse a 'command ...' tail's CondType + Extra. Returns (cond_type, extra_str)."""
    cond_type = ConditionType.STANDARD.value
    extra_str = ""
    tail = tail.strip()
    if not tail:
        return cond_type, extra_str
    ct_parts = re.split(r'\bCondType\s+', tail, maxsplit=1)
    if len(ct_parts) == 2:
        ct_rest = ct_parts[1].strip()
        m = re.match(r'^(\d+)\s+Extra\s*(.*)', ct_rest, re.DOTALL)
        if m:
            cond_type = int(m.group(1))
            extra_str = m.group(2).strip()
        else:
            try:
                cond_type = int(ct_rest.split()[0])
            except (ValueError, IndexError):
                pass
    return cond_type, extra_str


def _parse_mis_line(line: str):
    """
    Parse one MIS data line into (payload, cond_type, extra_str, kind, node_idx).

    MIS line schema (all graph ids positional 0..n-1):

        [NodeIdx <id_0 ... id_{n-1}>] <fwd edges> <rev edges> <self-loops> \
            label <n labels> [command <text> CondType <ct> Extra <extra>]

    There is NO marker between the NodeIdx ints and the edge ints, but n is
    recoverable as the number of `label` tokens, so the first n tokens after
    "NodeIdx " are the labels and the remainder (up to " label ") are edges.

    `payload` is a dict {"n", "edges" (positional (u,v) pairs), "selected"
    (positional 0-based ids where label==1)}. `kind` is "STANDARD" for the
    unconditional CondType-1 base lines and "MIS" otherwise.
    """
    # Split off the conditioning tail (the MIS command may itself contain
    # " output "/keywords, so split on the first " command " only).
    if " command " in line:
        graph_part, tail = line.split(" command ", 1)
    else:
        graph_part, tail = line, ""
    cond_type, extra_str = _parse_cond_tail(tail)

    if " label " not in graph_part:
        raise ValueError("MIS line missing ' label ' separator")
    left, label_str = graph_part.split(" label ", 1)
    labels = [int(t) for t in label_str.split() if t]
    n = len(labels)
    if n == 0:
        raise ValueError("MIS line has an empty label vector")
    selected = [i for i, v in enumerate(labels) if v == 1]

    left = left.strip()
    node_idx = None
    if left.startswith("NodeIdx "):
        toks = left[len("NodeIdx "):].split()
        if len(toks) < n:
            raise ValueError("MIS NodeIdx prefix shorter than the label vector")
        node_idx = [int(x) for x in toks[:n]]
        edge_toks = toks[n:]
    else:
        edge_toks = left.split()

    ints = [int(t) for t in edge_toks if t]
    if len(ints) % 2 != 0:
        raise ValueError("MIS edge block has an odd number of tokens")
    eset = set()
    for i in range(0, len(ints), 2):
        u, v = ints[i], ints[i + 1]
        if u != v:  # drop self-loops; keep one copy per undirected edge
            eset.add((min(u, v), max(u, v)))
    edges = sorted(eset)

    payload = {"n": n, "edges": edges, "selected": selected}
    kind = "STANDARD" if cond_type == ConditionType.STANDARD.value else "MIS"
    return payload, cond_type, extra_str, kind, node_idx


def parse_line(line: str):
    """
    Parse one data line into (tour_or_route, cond_type, extra_str, kind,
    node_idx).

    `kind` is one of: "STANDARD", "TSP", "CVRP".
    For STANDARD lines, returns the route encoded as TSP would (0-based ids
    with no depot remap), since the constraint check is a no-op anyway.

    `node_idx` is the per-instance relabel.py NodeIdx label list (or None for
    non-relabelled lines). When present it is passed straight through to
    eval_cond / eval_cvrp_cond, which invert the label-space Extra back to
    canonical before checking the (canonical) route.

    Raises on malformed lines.
    """
    line = line.strip()
    if not line:
        return None

    # --- optional trailing " NAME <stem>" tag (TSPLIB-derived lines) --------
    # Must go before any Extra parsing: stems such as "kroA100" contain
    # digits, and ast.literal_eval("[1, 2] NAME kroA100") raises.
    line, _instance_name = split_instance_name(line)

    # --- MIS detection ------------------------------------------------------
    # MIS lines carry a per-position 0/1 `label` vector instead of an `output`
    # route. We cannot key off the absence of " output " because an MIS command
    # may use the "In the output, " opener; instead we test whether " label "
    # appears in the GRAPH part (everything before the first " command "). TSP /
    # CVRP graph parts never contain " label ", and an MIS command lives in the
    # tail, so this is an unambiguous discriminator.
    _head = line.split(" command ", 1)[0]
    if " label " in _head:
        return _parse_mis_line(line)

    # --- optional NodeIdx prefix (relabel.py) -------------------------------
    # Relabelled lines start with "NodeIdx m1 ... mN <record...>". The graph
    # (coords/route) stays canonical; only command/Extra are in label space.
    # Strip the prefix here and capture the labels so the rest of the parser
    # is untouched and non-relabelled files behave exactly as before.
    node_idx = None
    if line.startswith("NodeIdx "):
        body = line[len("NodeIdx "):]
        if " depots " in body:
            # CVRP: labels precede the 'depots' marker.
            label_str, rest_body = body.split(" depots ", 1)
            node_idx = [int(x) for x in label_str.split()]
            line = "depots " + rest_body
        else:
            head, after_out = body.split(" output ", 1)
            if " points " in head:
                # Current format: a 'points' marker separates the N int
                # labels from the 2N coord floats (unambiguous).
                label_str, coord_str = head.split(" points ", 1)
                node_idx = [int(x) for x in label_str.split()]
                head_rest = coord_str
            else:
                # Legacy format: <N int labels> <2N coord floats> so the
                # pre-output head has exactly 3N tokens.
                toks = head.split()
                n_nodes = len(toks) // 3
                node_idx = [int(x) for x in toks[:n_nodes]]
                head_rest = " ".join(toks[n_nodes:])
            line = head_rest + " output " + after_out

    # --- coordinates (not needed for constraint checking) ---
    # maxsplit=1: command text can contain " output " (e.g. enforced_edges
    # phrasing "The output must route through..."), splitting without a limit
    # would leave parts[1] truncated before the CondType token.
    parts = line.split(" output ", 1)
    if len(parts) < 2:
        raise ValueError("Missing ' output ' separator")
    rest = parts[1]
    # CVRP lines are identified by the 'depots' graph marker (the NodeIdx
    # prefix was already stripped above, so CVRP records start with it).
    # Needed below to pick the right route id-space for STANDARD lines.
    is_cvrp_line = parts[0].startswith("depots ") or " depots " in parts[0]

    # --- tour / flat-route ---
    if " command " in rest:
        tour_str, rest = rest.split(" command ", 1)
    else:
        tour_str, rest = rest, ""
    # Drop "-1" pad tokens: upstream ML4CO files trail routes with "-1 -1" as
    # a fixed-width pad (present on STANDARD/CondType-1 lines of the relabeled
    # CVRP datasets). Left in, they survive into gt_tour/gt_route and wrap to
    # the last node under numpy indexing, corrupting gt costs and gaps.
    raw_tokens = [int(t) for t in tour_str.split() if t and t != "-1"]

    # --- CondType + Extra ---
    cond_type = ConditionType.STANDARD.value
    extra_str = ""

    rest = rest.strip()
    if rest:
        ct_parts = re.split(r'\bCondType\s+', rest, maxsplit=1)
        if len(ct_parts) == 2:
            ct_rest = ct_parts[1].strip()
            m = re.match(r'^(\d+)\s+Extra\s*(.*)', ct_rest, re.DOTALL)
            if m:
                cond_type = int(m.group(1))
                extra_str = m.group(2).strip()
            else:
                try:
                    cond_type = int(ct_rest.split()[0])
                except ValueError:
                    pass

    # Decide TSP vs CVRP encoding.
    if cond_type == ConditionType.STANDARD.value:
        kind = "STANDARD"
        if is_cvrp_line:
            # STANDARD lines in CVRP file format keep the CVRP id-space
            # (depot=0, 1-based customers) — consumers like read_cvrp /
            # cvrp_route_cost index [depot; points] with the route verbatim.
            # The TSP-style "-1" shift would send every depot visit to
            # coords[-1] (numpy wrap-around) and shift all customer ids.
            tour = np.array(raw_tokens, dtype=np.int64)
        else:
            tour = np.array(raw_tokens, dtype=np.int64) - 1
    elif _is_cvrp_type(cond_type):
        kind = "CVRP"
        # CVRP route fed verbatim (raw 1-based customers, depot=0): the id
        # space eval_cvrp_cond expects. No shift — see CVRP_RUNTIME_DEPOT note.
        tour = np.array(raw_tokens, dtype=np.int64)
    else:
        kind = "TSP"
        tour = np.array(raw_tokens, dtype=np.int64) - 1

    return tour, cond_type, extra_str, kind, node_idx
