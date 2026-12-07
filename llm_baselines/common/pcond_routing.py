"""PCond TSP / CVRP test lines -> instance data (AFL's adapter parser), shared by the AFL and two-stage baselines.

`parse_line` reads one line into keyword -> tokens plus the sentence, CondType and Extra; `instance` turns those
fields into the canonical instance data (coordinates, node ids, label route; CVRP depot, demands, capacity). The
node ids are the NodeIdx labels, the ids the preference sentence uses (the TSP zero-shot files without NodeIdx use
1..N). Standard library only.
"""
from __future__ import annotations

import re


def kind(problem: str) -> str:
    return "cvrp" if problem.startswith("cvrp") else "tsp"

_CMD = re.compile(r" command (.*?) CondType (\d+)(?: Extra (.*))?$")


def parse_line(line: str) -> dict:
    """Fields of one test line: keyword -> list of tokens, plus sentence / ct / extra."""
    line = re.sub(r" NAME \S+$", "", line.rstrip("\n"))   # the CVRP zero-shot files end with their own line name
    m = _CMD.search(line)
    head = line[:m.start()] if m else line
    # the zero-shot files start with the coordinates, without a "points" keyword
    out, key = {"points": []}, "points"
    for tok in head.split():
        if re.fullmatch(r"[A-Za-z_]+", tok):
            key = tok
            out[key] = []
        else:
            out[key].append(tok)
    out["sentence"] = m.group(1) if m else None
    out["ct"] = int(m.group(2)) if m else 1
    out["extra"] = (m.group(3) or "") if m else ""
    return out


def _xy(tokens):
    v = [float(t) for t in tokens]
    return list(zip(v[0::2], v[1::2]))


def instance(problem: str, f: dict) -> dict:
    """Canonical instance data (meta) from parsed fields."""
    xy = _xy(f["points"])
    n = len(xy)
    node_idx = [int(t) for t in f["NodeIdx"]] if "NodeIdx" in f else None
    ids = node_idx if node_idx is not None else list(range(1, n + 1))
    assert len(ids) == n and len(set(ids)) == n, "NodeIdx must be a permutation of n labels"
    meta = {"problem": kind(problem), "n": n, "coords": xy, "ids": ids,
            "node_idx": node_idx, "sentence": f["sentence"], "ct": f["ct"], "extra": f["extra"],
            "label_route": [int(t) for t in f["output"]]}
    if kind(problem) == "cvrp":
        meta["depot"] = _xy(f["depots"])[0]
        meta["demands"] = [int(float(t)) for t in f["demands"]]
        meta["capacity"] = float(f["capacity"][0])
    return meta


