"""PCond lines <-> LLMCoSolver text-attributed instances (TAIs).

The text follows LLMCoSolver's generators (``Envs/{TSP,CVRP,MIS}Env.py``,
``tag_prompt_and_transform_to_json*``) and its Alpaca prompt (``main_train.py``)
string for string, with four changes the PCond task needs:

  * Nodes are named by the line's NodeIdx ids, the ids the preference sentence
    uses, instead of 0..N-1. The CVRP depot stays node 0. Zero-shot lines carry
    no NodeIdx; their Extra uses canonical 1-based ids, so nodes are named 1..N.
  * The preference sentence is added, unchanged, to the Instruction
    ("Additional requirement: <sentence>"). CondType-1 rows get no clause.
  * The target is the PCond label (it satisfies the preference) instead of an
    LKH / Gurobi solution; its Objective is computed on the integer text
    coordinates, as LLMCoSolver computes it.
  * MIS drops "(0..n-1)" from the Instruction, since nodes carry ids.

``parse_answer`` maps an answer back to the canonical solution our evaluators
take (TSP: closed 0-based tour; CVRP: flat route, depot 0, customers 1..M;
MIS: positional 0/1 vector), or ``None`` if it is infeasible for the base
problem.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Repository root (for the drover package's parser and evaluators, and llm_baselines.common). Jobs that run a copy
# of this folder set DROVER_ROOT.
ROOT = Path(os.environ.get("DROVER_ROOT") or Path(__file__).resolve().parents[2])
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drover.conditions.parse import parse_line  # noqa: E402
from drover.utils.instance_name import split_instance_name  # noqa: E402

# main_train.py's template without the response slot (eval.py's version).
PROMPT = ("Below is an instruction describing a combinatorial optimization problem. It is paired with an input "
          "that provides the data of the instance. \n    Your task is to produce a feasible solution that optimizes "
          "(minimizes or maximizes) the given objective.\n\n    ### Instruction:{}\n\n    ### Input:{}\n\n"
          "    ### Response:")
RESPONSE_TEMPLATE = "### Response:"
K_NN = 2
PROBLEMS = ("tsp", "cvrp", "mis")

_CMD_RE = re.compile(r" command (.*?) CondType (\d+)(?: Extra (.*))?$")
_INT_RE = re.compile(r"-?\d+")


@dataclass
class Instance:
    problem: str
    line_idx: int
    cond_type: int
    extra: str
    command: str
    node_idx: list | None          # passed to the canonical evaluators as is
    ids: list                      # node names in the text, indexed like the coordinate rows
    points: np.ndarray | None = None   # TSP (N,2) / CVRP customers (M,2), floats in [0,1]
    depot: np.ndarray | None = None
    demands: np.ndarray | None = None
    capacity: float | None = None
    label: np.ndarray | None = None    # TSP closed tour / CVRP flat route / MIS selected positions
    n: int = 0                          # MIS nodes
    edges: list = field(default_factory=list)  # MIS positional (u, v), u < v
    pos_of: dict = field(default_factory=dict)  # text id -> canonical position


# ---------------------------------------------------------------------------
# Parsing PCond lines
# ---------------------------------------------------------------------------

def _tsp_points(line: str) -> np.ndarray:
    head = line.split(" output ", 1)[0]
    if " points " in head:
        toks = head.split(" points ", 1)[1].split()
    elif head.startswith("NodeIdx "):          # legacy: N labels then 2N coordinates
        toks = head.split()[1:]
        toks = toks[len(toks) // 3:]
    else:                                      # zero-shot files: coordinates only
        toks = head.split()
    return np.asarray(toks, dtype=np.float64).reshape(-1, 2)


def _cvrp_geometry(line: str):
    head = line.split(" output ", 1)[0]
    depot = head.split(" depots ", 1)[1].split(" points ", 1)[0]
    points = head.split(" points ", 1)[1].split(" demands ", 1)[0]
    demands = head.split(" demands ", 1)[1].split(" capacity ", 1)[0]
    capacity = float(head.split(" capacity ", 1)[1].split()[0])
    return (np.asarray(depot.split(), dtype=np.float64), np.asarray(points.split(), dtype=np.float64).reshape(-1, 2),
            np.asarray(demands.split(), dtype=np.float64), capacity)


def parse_instance(line: str, problem: str, line_idx: int = -1) -> Instance:
    line = line.rstrip("\n")
    core, _ = split_instance_name(line)
    sol, ct, extra, kind, node_idx = parse_line(line)
    m = _CMD_RE.search(core)
    command = m.group(1).strip() if m else ""
    inst = Instance(problem, line_idx, int(ct), extra or "", command, node_idx, [])
    if problem == "tsp":
        inst.points = _tsp_points(core)
        n = len(inst.points)
        inst.ids = [int(x) for x in node_idx] if node_idx is not None else list(range(1, n + 1))
        inst.label = np.asarray(sol, dtype=np.int64)
        inst.pos_of = {v: i for i, v in enumerate(inst.ids)}
    elif problem == "cvrp":
        inst.depot, inst.points, inst.demands, inst.capacity = _cvrp_geometry(core)
        m_cust = len(inst.points)
        inst.ids = [0] + ([int(x) for x in node_idx] if node_idx is not None else list(range(1, m_cust + 1)))
        inst.label = np.asarray(sol, dtype=np.int64)
        inst.pos_of = {v: i for i, v in enumerate(inst.ids)}   # depot 0 -> 0, customer id -> 1..M
    elif problem == "mis":
        inst.n = int(sol["n"])
        inst.edges = sorted({(min(u, v), max(u, v)) for (u, v) in sol["edges"] if u != v})
        inst.ids = [int(x) for x in node_idx] if node_idx is not None else list(range(inst.n))
        inst.label = np.asarray(sorted(int(s) for s in sol["selected"]), dtype=np.int64)
        inst.pos_of = {v: i for i, v in enumerate(inst.ids)}
    else:
        raise ValueError(problem)
    if len(inst.pos_of) != len(inst.ids):
        raise ValueError(f"line {line_idx}: node ids are not unique")
    return inst


# ---------------------------------------------------------------------------
# Rendering (LLMCoSolver's Envs, with the changes listed above)
# ---------------------------------------------------------------------------

def _int_xy(xy: np.ndarray) -> np.ndarray:
    # LLMCoSolver: torch.tensor(instance * 1000).int(), i.e. truncation.
    return (np.asarray(xy, dtype=np.float64) * 1000).astype(np.int64)


def _node_lines(ids, xy, demands=None) -> str:
    dist, nbr = cKDTree(xy).query(xy, K_NN + 1)   # first hit is the node itself, as in Envs
    parts = []
    for i in range(len(ids)):
        nb = ", ".join(f"{ids[j]}: {d:.1f}" for j, d in zip(nbr[i, 1:], dist[i, 1:]))
        dem = f", demand: {int(demands[i])}" if demands is not None else ""
        parts.append(f"Node {ids[i]}, coordinates: [{xy[i, 0]}, {xy[i, 1]}]{dem}, neighbors: [{nb}];")
    s = "".join(parts)
    return s[:-1] + "."


def _closed_length(xy: np.ndarray, seq) -> float:
    p = xy[np.asarray(seq)].astype(np.float64)
    d = float(np.linalg.norm(p[1:] - p[:-1], axis=1).sum())
    return d + float(np.linalg.norm(p[-1] - p[0]))      # LLMCoSolver's calculate_total_distance


def _requirement(command: str, sep: str) -> str:
    return f"Additional requirement: {command}{sep}" if command else ""


def _cvrp_routes(flat) -> list:
    routes, cur = [], []
    for v in flat:
        v = int(v)
        if v == 0:
            if cur:
                routes.append(cur)
            cur = []
        elif v > 0:
            cur.append(v)
    if cur:
        routes.append(cur)
    return routes


def render(inst: Instance) -> tuple[str, str, str]:
    """(instruction, input, output) in LLMCoSolver's format."""
    if inst.problem == "tsp":
        n = len(inst.ids)
        xy = _int_xy(inst.points)
        instruction = (
            f"Solve the Traveling Salesman Problem (TSP) for the given list of {n} cities. "
            "Each city is represented as a node with coordinates (x, y). "
            "Identify the shortest route that visits every city exactly once and returns to the starting city. "
            + _requirement(inst.command, " ")
            + f"The input includes city coordinates, the {K_NN} nearest neighbors for each city, and their respective "
            "distances. Provide the solution in the following format:\n\n"
            "1. Route: List the nodes in the order they are visited.\n"
            "2. Objective: The objective value (total travel distance).")
        tour = [int(p) for p in inst.label]
        output = ("Route: " + str([inst.ids[p] for p in tour])
                  + ", Objective: " + f"{_closed_length(xy, tour):.3f}")
        return instruction, _node_lines(inst.ids, xy), output

    if inst.problem == "cvrp":
        m = len(inst.points)
        xy = _int_xy(np.concatenate([inst.depot[None], inst.points]))
        demands = np.concatenate([[0.0], inst.demands])
        cap = int(inst.capacity) if float(inst.capacity).is_integer() else inst.capacity
        instruction = (
            f"Solve the Capacitated Vehicle Routing Problem (CVRP) with {m} customers "
            "and 1 depot (node 0). Each customer node has a demand. "
            f"All vehicles have the same capacity {cap}. You must assign each customer to exactly one route "
            "and ensure that the sum of demands on each route does not exceed the vehicle capacity. "
            "Minimize the total distance traveled.\n\n"
            + _requirement(inst.command, "\n\n")
            + f"The input includes city coordinates, the {K_NN} nearest neighbors for each city, and their respective "
            "distances. Provide the solution in the following format:\n"
            "1. A list of routes, each route as an ordered list of visited nodes (start/end at the depot).\n"
            "2. Objective: The total distance of all routes.")
        routes = _cvrp_routes(inst.label)
        obj = sum(_closed_length(xy, [0] + r + [0]) for r in routes)
        text_routes = [[0] + [inst.ids[c] for c in r] + [0] for r in routes]
        output = f"Routes: {text_routes}, Objective: {obj:.2f}"
        return instruction, _node_lines(inst.ids, xy, demands), output

    # MIS: edges and neighbour lines in id space, both ascending by id, as the
    # generator lists them ascending by index.
    ids = inst.ids
    edges = sorted((min(ids[u], ids[v]), max(ids[u], ids[v])) for u, v in inst.edges)
    adj = {v: [] for v in sorted(ids)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    deg = {v: len(nb) for v, nb in adj.items()}
    entries = []
    for v in sorted(ids):
        top = sorted(((u, deg[u]) for u in adj[v]), key=lambda x: x[1], reverse=True)[:K_NN]
        if K_NN == 2 and len(top) == 2:
            (n1, d1), (n2, d2) = top
            entries.append(f"N{v}:[{n1},{n2},#{d1},#{d2}]")
        else:
            pairs = []
            for u, d in top:
                pairs.extend([u, f"#{d}"])
            entries.append(f"N{v}:[{','.join(map(str, pairs))}]")
    instruction = (
        f"Given an undirected graph with {inst.n} nodes "
        f"and edges specified below. For each node, we also provide up to {K_NN} neighbors connected to it. "
        "Find a maximum independent set: the largest set of vertices "
        "where no two vertices share an edge.\n\n"
        + _requirement(inst.command, "\n\n")
        + f"The input includes the edges of the graph and the top-{K_NN} neighbors for each node in format "
        f"N[a,b,#c,#d], where a and b are the top-{K_NN} neighbors, "
        "#c is degree of a, and #d is degree of b. Format:\n"
        "1. Set: The list of vertices in the maximum independent set.\n"
        "2. Objective: The size of that set.")
    inp = f"Edges: {str(edges).replace(' ', '')}\n" + ";".join(entries)
    sel = sorted(ids[i] for i in inst.label)
    return instruction, inp, f"Set: {sel}, Objective: {len(sel)}"


def prompt_and_response(inst: Instance) -> tuple[str, str]:
    instruction, inp, output = render(inst)
    return PROMPT.format(instruction, inp), output


# ---------------------------------------------------------------------------
# Parsing answers (LLMCoSolver's regexes, strict base-feasibility checks)
# ---------------------------------------------------------------------------

def parse_answer(inst: Instance, text: str):
    """(canonical solution, reason); solution is None if infeasible for the base problem."""
    pos = inst.pos_of
    if inst.problem == "tsp":
        m = re.search(r"Route:\s*\[([^\]]*)\]", text)
        if not m:
            return None, "unparsable"
        seq = [int(x) for x in _INT_RE.findall(m.group(1))]
        n = len(inst.ids)
        if any(v not in pos for v in seq):
            return None, "unknown node"
        if len(seq) < 2 or seq[0] != seq[-1]:
            return None, "not closed"
        p = [pos[v] for v in seq[:-1]]
        if len(p) != n or len(set(p)) != n:
            return None, "not a permutation"
        k = p.index(0)                       # rotate to start at canonical node 0, keep direction
        p = p[k:] + p[:k]
        return np.asarray(p + [p[0]], dtype=np.int64), "ok"

    if inst.problem == "cvrp":
        m = re.search(r"Routes:\s*\[\s*(.*)\]", text, re.DOTALL)
        if not m:
            return None, "unparsable"
        try:
            routes = ast.literal_eval(f"[{m.group(1).strip()}]")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return None, "unparsable"
        if not routes or not all(isinstance(r, list) and all(isinstance(v, int) for v in r) for r in routes):
            return None, "unparsable"
        flat, seen = [0], []
        for r in routes:
            if len(r) < 2 or r[0] != 0 or r[-1] != 0:
                return None, "route not at depot"
            if any(v not in pos for v in r):
                return None, "unknown node"
            cust = [pos[v] for v in r if v != 0]
            if cust and inst.demands[np.asarray(cust) - 1].sum() > inst.capacity + 1e-9:
                return None, "capacity"
            seen.extend(cust)
            for v in r[1:]:
                p = pos[v]
                if not (p == 0 and flat[-1] == 0):
                    flat.append(p)
        m_cust = len(inst.points)
        if len(seen) != m_cust or set(seen) != set(range(1, m_cust + 1)):
            return None, "not every customer once"
        return np.asarray(flat, dtype=np.int64), "ok"

    m = re.search(r"Set:\s*\[([^\]]*)\]", text) or re.search(r"\[([^\]]*)\]", text)
    if not m:
        return None, "unparsable"
    vals = [int(x) for x in _INT_RE.findall(m.group(1))]
    if any(v not in pos for v in vals):
        return None, "unknown node"
    sel = np.zeros(inst.n, dtype=np.int64)
    sel[[pos[v] for v in vals]] = 1
    for u, v in inst.edges:
        if sel[u] and sel[v]:
            return None, "not independent"
    return sel, "ok"


# ---------------------------------------------------------------------------
# Objectives on the original float coordinates (what the scorer compares)
# ---------------------------------------------------------------------------

def tour_cost(points: np.ndarray, tour) -> float:
    p = points[np.asarray(tour, dtype=np.int64)]
    d = float(np.linalg.norm(p[1:] - p[:-1], axis=1).sum())
    return d if tour[0] == tour[-1] else d + float(np.linalg.norm(p[-1] - p[0]))


def cvrp_cost(depot: np.ndarray, points: np.ndarray, flat) -> float:
    xy = np.concatenate([depot[None], points])
    r = np.asarray(flat, dtype=np.int64)
    r = r[r >= 0]
    return float(np.linalg.norm(xy[r[1:]] - xy[r[:-1]], axis=1).sum()) if r.size > 1 else 0.0


def objective(inst: Instance, sol) -> float:
    if inst.problem == "tsp":
        return tour_cost(inst.points, sol)
    if inst.problem == "cvrp":
        return cvrp_cost(inst.depot, inst.points, sol)
    return float(np.sum(sol))


def label_objective(inst: Instance) -> float:
    if inst.problem == "mis":
        return float(len(inst.label))
    if inst.problem == "cvrp":
        return cvrp_cost(inst.depot, inst.points, inst.label)
    return tour_cost(inst.points, inst.label)


def read_instances(path: str, problem: str, limit: int | None = None) -> list[Instance]:
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and len(out) >= limit:
                break
            if line.strip():
                out.append(parse_instance(line, problem, i))
    return out
