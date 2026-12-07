"""Maximum independent set (MIS), solved with Gurobi.

Run:    python program.py --instance instance.json --time_limit SECONDS --threads K
Input:  {"nodes": [17, 4, 230, ...], "edges": [[17, 4], [4, 230], ...]}: node ids and undirected edges.
Output: `SOLUTION: [17, 230, ...]`: the ids of the selected nodes, no two of them joined by an edge, or
        `SOLUTION: null` if no solution was found; `SOLVE_SECONDS: 30.02`: the seconds spent solving.
Objective: maximize the number of selected nodes.
"""
import argparse
import json
import time

import gurobipy as gp
from gurobipy import GRB


def read_instance(path):
    with open(path) as f:
        data = json.load(f)
    return data["nodes"], [tuple(edge) for edge in data["edges"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--time_limit", type=float, required=True, help="seconds for all solving")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    nodes, edges = read_instance(args.instance)
    env = gp.Env(params={"OutputFlag": 0})  # licence check-out, not part of the solve time
    start = time.perf_counter()

    model = gp.Model("mis", env=env)
    model.Params.Threads = args.threads
    x = model.addVars(nodes, vtype=GRB.BINARY, name="x")
    model.setObjective(x.sum(), GRB.MAXIMIZE)
    model.addConstrs((x[u] + x[v] <= 1 for u, v in edges), name="edge")
    model.Params.TimeLimit = max(0.001, args.time_limit - (time.perf_counter() - start))
    model.optimize()

    selected = [v for v in nodes if x[v].X > 0.5] if model.SolCount > 0 else None
    print("SOLUTION:", json.dumps(selected))
    print("SOLVE_SECONDS:", round(time.perf_counter() - start, 4))


if __name__ == "__main__":
    main()
