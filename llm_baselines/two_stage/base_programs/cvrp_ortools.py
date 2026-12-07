"""Capacitated vehicle routing problem (CVRP), solved with the OR-Tools routing library.

Run:    python program.py --instance instance.json --time_limit SECONDS
Input:  {"capacity": 40, "depot": {"id": 0, "x": 0.5, "y": 0.5},
         "customers": [{"id": 17, "x": 0.52, "y": 0.13, "demand": 3}, ...]}
Output: `SOLUTION: [[17, 4, 230], [8, 91], ...]`: one list per vehicle route with the customer ids in visiting
        order (every route starts and ends at the depot, which is not listed), or `SOLUTION: null` if no solution
        was found; `SOLVE_SECONDS: 5.01`: the seconds spent solving.
        Every customer is on exactly one route, and the total demand of a route is at most the capacity.
Objective: minimize the total Euclidean length of all routes.

Node 0 is the depot and node k the k-th customer of the file; manager.NodeToIndex(node) gives a node's index in the
routing model. routing.solver() is pywrapcp.Solver, OR-Tools' original constraint solver (not CP-SAT).
"""
import argparse
import json
import math
import time

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

SCALE = 100_000  # distances are scaled, then rounded to integers


def read_instance(path):
    """Node 0 is the depot, node k the k-th customer of the file."""
    with open(path) as f:
        data = json.load(f)
    depot, customers = data["depot"], data["customers"]
    ids = [depot["id"]] + [c["id"] for c in customers]
    xy = np.array([[depot["x"], depot["y"]]] + [[c["x"], c["y"]] for c in customers], dtype=float)
    demands = [0] + [int(c["demand"]) for c in customers]
    return ids, xy, demands, int(data["capacity"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--time_limit", type=float, required=True, help="seconds for all solving")
    args = parser.parse_args()
    ids, xy, demands, capacity = read_instance(args.instance)
    start = time.perf_counter()

    dist = np.rint(np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1)) * SCALE).astype(np.int64)
    num_vehicles = max(2, math.ceil(sum(demands) / capacity * 1.4))  # unused vehicles cost nothing
    manager = pywrapcp.RoutingIndexManager(len(ids), num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)
    transit = routing.RegisterTransitMatrix(dist.tolist())
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    load = routing.RegisterUnaryTransitVector(demands)
    routing.AddDimensionWithVehicleCapacity(load, 0, [capacity] * num_vehicles, True, "Capacity")

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    remaining = args.time_limit - (time.perf_counter() - start)
    params.time_limit.FromMilliseconds(max(1, int(remaining * 1000)))
    solution = routing.SolveWithParameters(params)

    routes = None
    if solution is not None:
        routes = []
        for v in range(num_vehicles):
            route, index = [], solution.Value(routing.NextVar(routing.Start(v)))
            while not routing.IsEnd(index):
                route.append(ids[manager.IndexToNode(index)])
                index = solution.Value(routing.NextVar(index))
            if route:
                routes.append(route)
    print("SOLUTION:", json.dumps(routes))
    print("SOLVE_SECONDS:", round(time.perf_counter() - start, 4))


if __name__ == "__main__":
    main()
