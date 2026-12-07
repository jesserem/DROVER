"""Travelling salesman problem (TSP), solved with LKH-3.

Run:    python program.py --instance instance.json --time_limit SECONDS
Input:  {"nodes": [{"id": 17, "x": 0.52, "y": 0.13}, ...]}: node ids and coordinates in the unit square.
Output: `SOLUTION: [17, 4, 230, ...]`: the tour as node ids in visiting order, every node exactly once (the tour
        closes from the last node back to the first), or `SOLUTION: null` if no tour was found;
        `SOLVE_SECONDS: 0.31`: the seconds spent solving.
Objective: minimize the total Euclidean length of the tour.

LKH-3 runs as an external program on a TSPLIB problem file and a parameter file. The problem file is a header
followed by sections, read until the end of the file or an EOF line: LKH ignores everything after an EOF line.
LKH numbers the nodes 1..n in the order of the problem file. This program writes the full matrix of Euclidean
distances times SCALE; for TYPE : TSP LKH reads only its lower triangle, and with PRECISION = 1 every weight must
stay below 10**9 (LKH adds node penalties to the weights in 32-bit integers). TOTAL_TIME_LIMIT counts CPU time,
preprocessing included; if preprocessing alone uses it up, no tour is written.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np

LKH = os.environ.get("LKH_BIN", "LKH")  # path of the LKH-3 executable
SCALE = 1_000_000  # distances are scaled, then rounded to integers


def read_instance(path):
    with open(path) as f:
        nodes = json.load(f)["nodes"]
    ids = [node["id"] for node in nodes]
    xy = np.array([[node["x"], node["y"]] for node in nodes], dtype=float)
    return ids, xy


def distance_weights(xy):
    """Integer weight matrix: Euclidean distances times SCALE, rounded."""
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1))
    return np.rint(d * SCALE).astype(np.int64)


def solve_lkh(weights, time_limit, max_trials, runs=10, seed=1):
    """Run LKH-3 on a symmetric integer weight matrix. Returns the tour as 0-based node indices, or None."""
    n = len(weights)
    with tempfile.TemporaryDirectory() as tmp:
        problem_file = os.path.join(tmp, "problem.tsp")
        tour_file = os.path.join(tmp, "problem.tour")
        par_file = os.path.join(tmp, "problem.par")
        with open(problem_file, "w") as f:
            f.write(f"NAME : problem\nTYPE : TSP\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EXPLICIT\n"
                    "EDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n")
            np.savetxt(f, weights, fmt="%d")
        with open(par_file, "w") as f:
            f.write(f"SPECIAL\nPROBLEM_FILE = {problem_file}\nTOUR_FILE = {tour_file}\nRUNS = {runs}\n"
                    f"MAX_TRIALS = {max_trials}\nSEED = {seed}\nPRECISION = 1\n"
                    f"TOTAL_TIME_LIMIT = {max(time_limit, 0.001):.3f}\nTRACE_LEVEL = 0\n")
        subprocess.run([LKH, par_file], check=True, stdout=subprocess.DEVNULL)
        if not os.path.exists(tour_file):
            return None
        with open(tour_file) as f:
            tokens = f.read().split("TOUR_SECTION", 1)[1].split()
    tour = []
    for token in tokens:
        if token == "-1":
            break
        tour.append(int(token) - 1)
    return tour


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--time_limit", type=float, required=True, help="seconds for all solving")
    args = parser.parse_args()
    ids, xy = read_instance(args.instance)
    start = time.perf_counter()

    weights = distance_weights(xy)
    max_trials = 1000 if len(ids) <= 100 else 5000
    tour = solve_lkh(weights, args.time_limit - (time.perf_counter() - start), max_trials)

    print("SOLUTION:", json.dumps(None if tour is None else [ids[i] for i in tour]))
    print("SOLVE_SECONDS:", round(time.perf_counter() - start, 4))


if __name__ == "__main__":
    main()
