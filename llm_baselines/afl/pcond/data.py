"""PCond test lines -> AFL instances (VRPLIB with a PREFERENCE field), and the instance selection.

What AFL gets: coordinates, demands, capacity, the node ids and the preference sentence verbatim. Not written:
CondType, Extra, the label tour, any cost. The node ids are the NodeIdx labels, so the ids in the sentence appear as
they are in the file (the zero-shot files have no NodeIdx and use positions 1..N). The CVRP depot gets id 0, which
is never a customer label (labels are 1..500).

Everything AFL must not see goes to <out>/meta/<uid>.json, outside the work directories; the uid and every path
AFL sees are type-neutral (AFL's prompts include the instance path).
The parser, the instance data and the corrupted-sentence filter are shared with the two-stage baseline
(llm_baselines/common).

  python -m pcond.data --out <run dir> --per_type 1 [--problems tsp,cvrp,tsp_zs] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

# the repository root, for llm_baselines.common (this module runs as pcond.data, with llm_baselines/afl on the path)
REPO = os.environ.get("DROVER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)

from llm_baselines.common.paths import pcond_file, zero_shot_file  # noqa: E402
from llm_baselines.common.pcond_routing import instance, parse_line
from llm_baselines.common.sentence_filter import corrupted_filter as _corrupted_filter  # noqa: E402

# set name -> test file ($DATA_DIR, see llm_baselines/common/paths.py). The size-50 sets keep their short names
# (tsp, cvrp, tsp_zs). CVRP uses the id-500 files.
TEST_FILES = {
    "tsp": pcond_file("tsp", "tsp50"),
    "cvrp": pcond_file("cvrp", "cvrp50"),
    "tsp_zs": zero_shot_file("tsp50"),
    **{f"tsp{n}": pcond_file("tsp", f"tsp{n}") for n in (100, 500, 1000)},
    **{f"cvrp{n}": pcond_file("cvrp", f"cvrp{n}") for n in (100, 200, 500)},
    "tsp_zs100": zero_shot_file("tsp100"),
}
# CVRP zero-shot: the four held-out types (k_of_m_edges, vehicle_or, group_or, edge_or_3), the exact sets DROVER
# is reported on. A set with several files numbers its uids 1000 * file + line.
TEST_FILES.update({
    "cvrp_zs": zero_shot_file("cvrp50"),
    "cvrp_zs100": zero_shot_file("cvrp100"),
})
# zero-shot file: CondType 28 is the trained pair 4_AND_10, not a held-out type
ZS_TYPES = (14, 21, 27, 29)
# uids (and so the paths AFL sees) are type-neutral; "_b" marks the zero-shot files only for us
UID_PREFIX = {"tsp": "tsp50_a", "cvrp": "cvrp50_a", "tsp_zs": "tsp50_b", "tsp_zs100": "tsp100_b",
              "cvrp_zs": "cvrp50_b", "cvrp_zs100": "cvrp100_b",
              **{f"tsp{n}": f"tsp{n}_a" for n in (100, 500, 1000)}, **{f"cvrp{n}": f"cvrp{n}_a" for n in (100, 200, 500)}}


def to_vrplib(meta: dict, name: str) -> str:
    out = [f"NAME : {name}"]
    if meta["problem"] == "tsp":
        out += ["TYPE : TSP", f"DIMENSION : {meta['n']}", "EDGE_WEIGHT_TYPE : EUC_2D"]
    else:
        cap = meta["capacity"]
        out += ["TYPE : CVRP", f"DIMENSION : {meta['n'] + 1}", f"CAPACITY : {int(cap) if cap == int(cap) else cap}",
                "EDGE_WEIGHT_TYPE : EUC_2D"]
    if meta["sentence"]:
        out.append(f"PREFERENCE : {meta['sentence']}")
    out.append("NODE_COORD_SECTION")
    if meta["problem"] == "cvrp":
        out.append(f"0 {meta['depot'][0]:.6f} {meta['depot'][1]:.6f}")
    out += [f"{i} {x:.6f} {y:.6f}" for i, (x, y) in zip(meta["ids"], meta["coords"])]
    if meta["problem"] == "cvrp":
        out += ["DEMAND_SECTION", "0 0"] + [f"{i} {d}" for i, d in zip(meta["ids"], meta["demands"])]
        out += ["DEPOT_SECTION", "0", "-1"]
    out.append("EOF")
    return "\n".join(out) + "\n"


def select(problems, per_type: int, seed: int):
    ok_sentence = _corrupted_filter()
    picked, excluded = [], Counter()
    for problem in problems:
        by_ct = defaultdict(list)
        files = TEST_FILES[problem] if isinstance(TEST_FILES[problem], list) else [TEST_FILES[problem]]
        for k, path in enumerate(files):
            with open(path) as fh:
                for idx, line in enumerate(fh):
                    f = parse_line(line)
                    if f["ct"] == 1 or f["sentence"] is None:
                        continue
                    if problem.startswith("tsp_zs"):
                        if f["ct"] not in ZS_TYPES:
                            continue
                    # the CVRP zero-shot generator writes its sentences itself (not through relabel.py)
                    elif not problem.startswith("cvrp_zs") and not ok_sentence(f):
                        excluded[(problem, f["ct"])] += 1
                        continue
                    by_ct[f["ct"]].append((1000 * k + idx, path, idx, f))
        for ct in sorted(by_ct):
            rows = by_ct[ct]
            if 0 < per_type < len(rows):
                rows = sorted(random.Random(seed * 1000 + ct).sample(rows, per_type), key=lambda r: r[0])
            picked += [(problem, num, path, idx, f) for num, path, idx, f in rows]
    return picked, excluded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems", default="tsp,cvrp,tsp_zs")
    ap.add_argument("--per_type", type=int, default=32, help="instances per CondType (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    picked, excluded = select(a.problems.split(","), a.per_type, a.seed)
    os.makedirs(os.path.join(a.out, "meta"), exist_ok=True)
    rows = []
    for problem, num, path, idx, f in picked:
        uid = f"{UID_PREFIX[problem]}{num:05d}"
        meta = {**instance(problem, f), "uid": uid, "source": path, "line": idx, "set": problem}
        work = os.path.join(a.out, "work", uid)
        os.makedirs(work, exist_ok=True)
        with open(os.path.join(work, "instance.vrp"), "w") as fh:
            fh.write(to_vrplib(meta, uid))
        with open(os.path.join(a.out, "meta", f"{uid}.json"), "w") as fh:
            json.dump(meta, fh)
        rows.append({"uid": uid, "set": problem, "ct": f["ct"], "line": idx})
    with open(os.path.join(a.out, "instances.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    per = Counter((r["set"], r["ct"]) for r in rows)
    print(f"{len(rows)} instances: " + ", ".join(f"{s}:CT{c}={n}" for (s, c), n in sorted(per.items())))
    print("excluded as corrupted (plan E0.6): " + (", ".join(f"{s}:CT{c}={n}" for (s, c), n in sorted(excluded.items()))
                                                    or "none"))


if __name__ == "__main__":
    main()
