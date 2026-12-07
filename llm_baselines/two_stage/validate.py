"""Read a program's output and check it against the base problem only.

PCond-CO (Def. 1) lets the solver know the standard objective and hard constraints, but gives it no membership
oracle for the preference-feasible region. These checks are the hard constraints and nothing more: a tour over
every node once (TSP), routes that serve every customer once within the capacity (CVRP), an independent set (MIS),
all in the instance file's ids. They read the program's own instance file; the preference, its type and the label
are never involved. Their messages go back to the LLM in a repair round (generate.py).
"""
from __future__ import annotations

import json
import re
from collections import Counter

_SOLUTION = re.compile(r"^\s*SOLUTION:(.*)$", re.M)
_SECONDS = re.compile(r"^\s*SOLVE_SECONDS:\s*([0-9.eE+-]+)\s*$", re.M)


def _show(values, k=10):
    values = sorted(values)
    return ", ".join(map(str, values[:k])) + (f" and {len(values) - k} more" if len(values) > k else "")


def parse_output(stdout: str):
    """(solution or None, solve seconds or None, error or None). A printed `null` is (None, s, None)."""
    found = _SOLUTION.findall(stdout)
    m = _SECONDS.findall(stdout)
    seconds = float(m[-1]) if m else None
    if not found:
        return None, seconds, "the program printed no `SOLUTION:` line."
    try:
        return json.loads(found[-1].strip()), seconds, None
    except ValueError as e:
        return None, seconds, f"the `SOLUTION:` line is not valid JSON ({e}): {found[-1].strip()[:300]}"


def _int_list(x):
    if not isinstance(x, list):
        return None
    out = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
            return None
        out.append(int(v))
    return out


def check_tsp(sol, inst: dict):
    """A tour: every node id exactly once (a repeated first node at the end is accepted)."""
    ids = [node["id"] for node in inst["nodes"]]
    tour = _int_list(sol)
    if tour is None:
        return None, "SOLUTION must be a list of node ids."
    if len(tour) == len(ids) + 1 and tour[0] == tour[-1]:
        tour = tour[:-1]
    known = set(ids)
    unknown = set(tour) - known
    if unknown:
        return None, f"the tour contains ids that are not nodes of the instance: {_show(unknown)}."
    dup = {v for v, c in Counter(tour).items() if c > 1}
    missing = known - set(tour)
    if dup or missing:
        parts = ([f"visits {_show(dup)} more than once"] if dup else []) + \
                ([f"does not visit {_show(missing)}"] if missing else [])
        return None, "the tour must visit every node exactly once, but it " + " and ".join(parts) + "."
    return tour, None


def check_cvrp(sol, inst: dict):
    """Routes of customer ids (depot id 0 dropped wherever it appears): every customer once, capacity per route."""
    dem = {c["id"]: c["demand"] for c in inst["customers"]}
    depot, cap = inst["depot"]["id"], inst["capacity"]
    if isinstance(sol, list) and sol and all(not isinstance(r, list) for r in sol):  # one flat list, depot-split
        flat, sol, cur = _int_list(sol), [], []
        if flat is None:
            return None, "SOLUTION must be a list of routes, each a list of customer ids."
        for v in flat + [depot]:
            if v == depot:
                if cur:
                    sol.append(cur)
                cur = []
            else:
                cur.append(v)
    if not isinstance(sol, list):
        return None, "SOLUTION must be a list of routes, each a list of customer ids."
    routes = []
    for r in sol:
        r = _int_list(r)
        if r is None:
            return None, "SOLUTION must be a list of routes, each a list of customer ids."
        r = [v for v in r if v != depot]
        if r:
            routes.append(r)
    seen = [v for r in routes for v in r]
    unknown = set(seen) - set(dem)
    if unknown:
        return None, f"the routes contain ids that are not customers of the instance: {_show(unknown)}."
    dup = {v for v, c in Counter(seen).items() if c > 1}
    missing = set(dem) - set(seen)
    if dup or missing:
        parts = ([f"serve {_show(dup)} more than once"] if dup else []) + \
                ([f"do not serve {_show(missing)}"] if missing else [])
        return None, "every customer must be served exactly once, but the routes " + " and ".join(parts) + "."
    over = [(k, sum(dem[v] for v in r)) for k, r in enumerate(routes) if sum(dem[v] for v in r) > cap]
    if over:
        k, load = over[0]
        return None, (f"{len(over)} route(s) exceed the vehicle capacity {cap}, e.g. route {routes[k]} with total "
                      f"demand {load}.")
    return routes, None


def check_mis(sol, inst: dict):
    """An independent set of node ids."""
    sel = _int_list(sol)
    if sel is None:
        return None, "SOLUTION must be a list of node ids."
    unknown = set(sel) - set(inst["nodes"])
    if unknown:
        return None, f"the selection contains ids that are not nodes of the instance: {_show(unknown)}."
    chosen = set(sel)
    clash = [(u, v) for u, v in inst["edges"] if u in chosen and v in chosen]
    if clash:
        return None, (f"selected nodes must not share an edge, but {len(clash)} edge(s) join two selected nodes, "
                      f"e.g. {clash[0][0]}-{clash[0][1]}.")
    return sorted(chosen), None


CHECK = {"tsp": check_tsp, "cvrp": check_cvrp, "mis": check_mis}
