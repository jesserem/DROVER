"""PCond test lines -> two-stage instances, and the instance selection.

Per instance:
- work/<uid>/instance.json: what the generated program reads. TSP: node ids and coordinates; CVRP: the depot,
  the customers with their demands, and the capacity; MIS: node ids and edges. Node ids are the NodeIdx labels,
  the ids the preference sentence uses (the TSP zero-shot files have no NodeIdx and use 1..N, as AFL's adapter
  does; the CVRP depot is id 0, which is never a customer label).
- work/<uid>/sentence.txt: the preference sentence, verbatim; it reaches the LLM through the prompt (prompts.py).
- meta/<uid>.json: everything, for scoring only (CondType, Extra, the label). generate.py and execute.py never
  read it.

Selection follows AFL's adapter (llm_baselines/afl/pcond/data.py; the parser and the corrupted-sentence filter are
shared, llm_baselines/common), so the instances match the other LLM baselines: no CondType-1 lines, the corrupted
sentences excluded, the four held-out TSP zero-shot types, and per_type lines per CondType drawn with AFL's seeds
(0 = every line).
Sets: common.SETS. --runs names the official runs: `natural` (the label pipeline's budget), `drover` (DROVER's time
per instance) or a fixed number of seconds (`10` -> run `10s`). The validation runs and the round-0 (`first`) run use
the --main run's budget. The budgets per set go into <out>/config.json, which the later steps read.
Each instance row carries its solver (common.SOLVERS). --validation_cap caps the validation runs' budget (default
common.VALIDATION_CAP, 10 s).

  python -P -m llm_baselines.two_stage.data --out <run dir> --sets tsp,cvrp,mis [--split test|val] [--per_type 0]
      [--seed 0] [--runs natural,drover] [--main natural] [--validation_cap 10] [--lock_meta]
With --lock_meta, meta/ stays unreadable until `chmod 700 <run dir>/meta` before scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

from llm_baselines.common import pcond_routing
from llm_baselines.common.sentence_filter import corrupted_filter
from llm_baselines.two_stage.common import SETS, SOLVERS, VALIDATION_CAP

_NAME_TAG = re.compile(r" NAME \S+\s*$")  # zero-shot and TSPLIB lines end with a NAME tag (it names the type)
_CMD = re.compile(r" command (.*?) CondType (\d+)(?: Extra (.*))?$")


def parse_routing(line: str) -> dict:
    return pcond_routing.parse_line(_NAME_TAG.sub("", line.rstrip("\n")))


def parse_mis(line: str) -> dict:
    """An MIS line (test_dataset_correctness._parse_mis_line's schema): NodeIdx, edges, label vector, command."""
    line = _NAME_TAG.sub("", line.rstrip("\n"))
    m = _CMD.search(line)
    graph = line.split(" command ", 1)[0]
    left, label = graph.split(" label ", 1)
    labels = [int(t) for t in label.split()]
    n = len(labels)
    toks = left.split()
    node_idx = None
    if toks and toks[0] == "NodeIdx":
        node_idx, toks = [int(t) for t in toks[1:n + 1]], toks[n + 1:]
    ints = [int(t) for t in toks]
    edges = sorted({(min(u, v), max(u, v)) for u, v in zip(ints[0::2], ints[1::2]) if u != v})
    return {"n": n, "edges": edges, "label_selected": [i for i, v in enumerate(labels) if v == 1],
            "node_idx": node_idx, "sentence": m.group(1) if m else None, "ct": int(m.group(2)) if m else 1,
            "extra": (m.group(3) or "") if m else ""}


def meta_of(problem: str, f: dict) -> dict:
    if problem == "mis":
        ids = f["node_idx"] if f["node_idx"] is not None else list(range(f["n"]))
        assert len(set(ids)) == f["n"], "NodeIdx must be a permutation of n labels"
        return {"problem": "mis", "ids": ids, **f}
    return pcond_routing.instance(problem, f)


def program_instance(meta: dict) -> dict:
    """The instance file of the generated program: instance data only, nodes named by their ids."""
    if meta["problem"] == "tsp":
        return {"nodes": [{"id": i, "x": x, "y": y} for i, (x, y) in zip(meta["ids"], meta["coords"])]}
    if meta["problem"] == "cvrp":
        cap = meta["capacity"]
        return {"capacity": int(cap) if cap == int(cap) else cap,
                "depot": {"id": 0, "x": meta["depot"][0], "y": meta["depot"][1]},
                "customers": [{"id": i, "x": x, "y": y, "demand": d}
                              for i, (x, y), d in zip(meta["ids"], meta["coords"], meta["demands"])]}
    ids = meta["ids"]
    return {"nodes": ids, "edges": [[ids[u], ids[v]] for u, v in meta["edges"]]}


def _tail_fields(line: str) -> dict:
    """Sentence, CondType and Extra of a line, without parsing the graph (as parse_line reads them)."""
    m = _CMD.search(_NAME_TAG.sub("", line.rstrip("\n")))
    return {"sentence": m.group(1), "ct": int(m.group(2)), "extra": m.group(3) or ""} if m else \
        {"sentence": None, "ct": 1, "extra": ""}


def select(sets, split: str, per_type: int, seed: int):
    """[(set, file index, line index, CondType)], and the E0.6 exclusions per (set, CondType). Only the
    conditioning tail of each line is read here; the RB-[800-1200] graphs are too large to keep in memory."""
    ok_sentence = corrupted_filter()
    picked, excluded = [], Counter()
    for name in sets:
        spec = SETS[name]
        if split not in spec["files"]:
            raise SystemExit(f"set {name} has no {split} split")
        by_ct = defaultdict(list)
        for fi, path in enumerate(spec["files"][split]):
            with open(path) as fh:
                for idx, line in enumerate(fh):
                    f = _tail_fields(line)
                    if f["ct"] == 1 or f["sentence"] is None:
                        continue
                    if spec.get("types") and f["ct"] not in spec["types"]:
                        continue
                    if spec.get("e06") and not ok_sentence(f):
                        excluded[(name, f["ct"])] += 1
                        continue
                    by_ct[f["ct"]].append((fi, idx))
        for ct in sorted(by_ct):
            rows = by_ct[ct]
            if 0 < per_type < len(rows):  # AFL's draw: random.sample picks positions, so the same lines
                rows = sorted(random.Random(seed * 1000 + ct).sample(rows, per_type))
            picked += [(name, fi, idx, ct) for fi, idx in rows]
    return picked, excluded


def run_budgets(spec: dict, runs) -> dict:
    """Run label -> seconds for one set: natural and drover from common.SETS, a number as a fixed budget."""
    out = {}
    for r in runs:
        if r in ("natural", "drover"):
            out[r] = spec[r]
        else:
            out[f"{float(r):g}s"] = float(r)
    return out


def uid_of(name: str, split: str, fi: int, idx: int) -> str:
    spec = SETS[name]
    stem = ("v" if split == "val" else "") + spec["prefix"]
    return f"{stem}{idx:05d}" if len(spec["files"][split]) == 1 else f"{stem}{fi}_{idx:05d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="tsp,cvrp,mis")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--per_type", type=int, default=0, help="lines per CondType (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default="natural,drover", help="official runs: natural, drover, or seconds (e.g. 10)")
    ap.add_argument("--main", default="", help="run whose budget validation and `first` use (default: first of --runs)")
    ap.add_argument("--validation_cap", type=float, default=VALIDATION_CAP,
                    help="seconds at most for the validation runs during generation")
    ap.add_argument("--lock_meta", action="store_true",
                    help="make meta/ unreadable (chmod 000) until scoring, so no generated program can read a label")
    a = ap.parse_args()
    sets = [s for s in a.sets.split(",") if s]
    runs = [r for r in a.runs.split(",") if r]
    solvers = {p: options[0] for p, options in SOLVERS.items()}
    main = list(run_budgets(SETS[sets[0]], [a.main or runs[0]]))[0]
    picked, excluded = select(sets, a.split, a.per_type, a.seed)
    os.makedirs(os.path.join(a.out, "meta"), exist_ok=True)
    wanted = defaultdict(set)
    for name, fi, idx, _ in picked:
        wanted[(name, fi)].add(idx)
    done = {}
    for (name, fi), idxs in wanted.items():  # second pass: parse and write one picked line at a time
        spec = SETS[name]
        source = spec["files"][a.split][fi]
        with open(source) as src:
            for idx, line in enumerate(src):
                if idx not in idxs:
                    continue
                f = parse_mis(line) if spec["problem"] == "mis" else parse_routing(line)
                uid = uid_of(name, a.split, fi, idx)
                meta = {**meta_of(spec["problem"], f), "uid": uid, "set": name, "source": source, "line": idx}
                work = os.path.join(a.out, "work", uid)
                os.makedirs(work, exist_ok=True)
                with open(os.path.join(work, "instance.json"), "w") as fh:
                    json.dump(program_instance(meta), fh)
                with open(os.path.join(work, "sentence.txt"), "w") as fh:
                    fh.write(meta["sentence"])
                with open(os.path.join(a.out, "meta", f"{uid}.json"), "w") as fh:
                    json.dump(meta, fh)
                done[(name, fi, idx)] = f["ct"]
    rows = []
    for name, fi, idx, ct in picked:
        assert done[(name, fi, idx)] == ct, (name, fi, idx)
        problem = SETS[name]["problem"]
        rows.append({"uid": uid_of(name, a.split, fi, idx), "set": name, "problem": problem,
                     "solver": solvers[problem], "ct": ct, "file": SETS[name]["files"][a.split][fi], "line": idx})
    with open(os.path.join(a.out, "instances.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    config = {"split": a.split, "sets": sets, "per_type": a.per_type, "seed": a.seed,
              "validation_cap": a.validation_cap, "main": main,
              "solvers": {p: solvers[p] for p in sorted({SETS[s]["problem"] for s in sets})},
              "budgets": {s: run_budgets(SETS[s], runs) for s in sets}}
    assert all(main in b for b in config["budgets"].values()), f"--main {main} is not one of the runs"
    with open(os.path.join(a.out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=1)
    if a.lock_meta:  # the owner's own processes, generated programs included, cannot read it either
        os.chmod(os.path.join(a.out, "meta"), 0)
    per = Counter((r["set"], r["ct"]) for r in rows)
    print(f"{len(rows)} instances: " + ", ".join(f"{s}:CT{c}={n}" for (s, c), n in sorted(per.items())))
    print("excluded as corrupted (plan E0.6): " + (", ".join(f"{s}:CT{c}={n}" for (s, c), n in sorted(excluded.items()))
                                                    or "none"))


if __name__ == "__main__":
    main()
