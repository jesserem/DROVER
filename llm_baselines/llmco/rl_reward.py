"""FOARL rewards on PCond answers, with the optimality reward replaced by DROVER's penalized gap.

R = R_f + R_o, summed with equal weights and alpha = 1, as LLMCoSolver's rl_train.py and paper App. C do.

  R_f  LLMCoSolver's feasibility reward as its rewards.py computes it (parse 0.2 plus weighted constraint
       terms, with the same partial credit), on the node ids the answer uses; ids that are not in the
       instance earn nothing.
  R_o  alpha / (1 + G / 100) if the answer parses, else 0: paper Eq. 4 with M_o replaced by the instance's
       penalized gap G, the gap to the label in % when the answer is feasible and satisfies the preference
       (score.score_answer: DROVER's evaluator), 100 otherwise. The mean of G over a set is the penalized
       gap SR * g_succ + (1 - SR) * 100, so R_o falls as an answer's share of that metric rises (a success
       more than 100% above the label scores below a failure, as in the metric).

FOARL's own R_o, alpha * max(0, 1 / (1 + gap to the label)), ignores the preference, so an answer that drops
it (usually shorter than the label) scores above 1. Using DROVER's evaluator in the reward is our choice; it is
used in training only, test-time evaluation is unchanged.

  python rl_reward.py <PCond file> <problem> [n]       self-test: labels score 2, garbage 0
"""

from __future__ import annotations

import ast
import re

from score import score_answer

W_TSP = {"parse": 0.2, "visit_all_nodes": 0.5, "complete_tour": 0.3}
W_CVRP = {"parse": 0.2, "depot_constraint": 0.1, "capacity": 0.6, "coverage": 0.1}
W_MIS = {"parse": 0.2, "independence": 0.8}


# rewards.parse_solution_op / parse_solution_vrp / parse_solution_mis
def _tour(text):
    m = re.search(r"Route:\s*\[([^\]]+)\]", text)
    if not m:
        return None
    try:
        return list(map(int, m.group(1).split(", ")))
    except ValueError:
        return None


def _routes(text):
    m = re.search(r"Routes:\s*\[\s*(.*)\]", text, re.DOTALL)
    if not m:
        return None
    try:
        routes = ast.literal_eval(f"[{m.group(1).strip()}]")
    except Exception:  # noqa: BLE001 - rewards.py catches SyntaxError/ValueError; a reward must never crash
        return None
    return routes if all(isinstance(r, list) for r in routes) else None


def _set(text):
    m = re.search(r"Response: \s*\[([^\]]+)\]", text) or re.search(r"\s*\[([^\]]+)\]", text)
    if not m:
        return None
    try:
        return [int(x.strip()) for x in m.group(1).split(",")]
    except ValueError:
        return None


def feasibility(inst, text) -> tuple[float, int]:
    """(R_f, zeta) as rewards.feasibility_reward_func_<problem>; zeta = the answer parses."""
    if inst.problem == "tsp":
        tour = _tour(text)
        if tour is None:
            return 0.0, 0
        n = len(inst.ids)
        valid = set(tour) & inst.pos_of.keys()
        in_tour = len(tour) - 1 if tour[0] == tour[-1] else len(tour)
        score = W_TSP["parse"]
        if len(set(tour)) == in_tour == n and len(valid) == n:
            score += W_TSP["visit_all_nodes"]
        else:
            score += W_TSP["visit_all_nodes"] * min(1.0, len(valid) / n)
        if len(tour) >= 2 and tour[0] == tour[-1]:
            score += W_TSP["complete_tour"]
        return score, 1

    if inst.problem == "cvrp":
        routes = _routes(text)
        if routes is None:
            return 0.0, 0
        score = W_CVRP["parse"]
        if all(r and r[0] == 0 and r[-1] == 0 for r in routes):
            score += W_CVRP["depot_constraint"]
        demand = {v: float(inst.demands[p - 1]) for v, p in inst.pos_of.items() if p > 0}
        try:
            if all(sum(demand[v] for v in r if v != 0) <= inst.capacity for r in routes):
                score += W_CVRP["capacity"]
        except (KeyError, TypeError):
            pass
        required = set(inst.ids[1:])
        try:
            visited = set().union(*(r[1:-1] for r in routes))
            score += W_CVRP["coverage"] * (1.0 if visited == required else len(visited & required) / len(required))
        except TypeError:
            pass
        return score, 1

    sel = _set(text)
    if sel is None:
        return 0.0, 0
    s = {inst.pos_of[v] for v in sel if v in inst.pos_of}
    violations = sum(1 for u, v in inst.edges if u in s and v in s)
    score = W_MIS["parse"]
    if violations == 0:
        score += W_MIS["independence"]
    else:
        most = min(len(inst.edges), len(s) * (len(s) - 1) // 2)
        if most > 0:
            score += W_MIS["independence"] * max(0.0, 1.0 - violations / most)
    return score, 1


def reward(inst, text, alpha=1.0) -> dict:
    r_f, zeta = feasibility(inst, text)
    rec = score_answer(inst, text)
    g = rec["gap"] if rec["success"] else 100.0
    r_o = alpha / (1.0 + g / 100.0) if zeta else 0.0
    return {"r": r_f + r_o, "r_f": r_f, "r_o": r_o, "zeta": zeta, "success": rec["success"],
            "feasible": rec["feasible"], "pgap": g}


def _perturbed(inst, label):
    """A near-miss answer: one node dropped (TSP, CVRP), or a neighbour of a chosen node added (MIS)."""
    if inst.problem == "tsp":
        m = re.search(r"Route: \[([^\]]*)\]", label)
        ids = m.group(1).split(", ")
        return label.replace(m.group(0), "Route: [" + ", ".join(ids[:1] + ids[2:]) + "]")
    if inst.problem == "cvrp":
        return re.sub(r"\[0, (\d+), ", "[0, ", label, count=1)
    nb = next(v if u == c else u for c in inst.label for u, v in inst.edges if c in (u, v))
    m = re.search(r"Set: \[([^\]]*)\]", label)
    return label.replace(m.group(0), f"Set: [{m.group(1)}, {inst.ids[nb]}]")


def _selftest(path, problem, n=200):
    import numpy as np
    from tai import prompt_and_response, read_instances
    insts = read_instances(path, problem, n)
    rows = {"label": [], "garbage": [], "perturbed": []}
    for inst in insts:
        _, label = prompt_and_response(inst)
        for case, text in (("label", label), ("garbage", "I cannot solve this."), ("perturbed", _perturbed(inst, label))):
            rows[case].append(reward(inst, text))
    for case, rs in rows.items():
        print(f"{case:<10} n {len(rs)}  " + "  ".join(f"{k} {np.mean([r[k] for r in rs]):.4f}"
                                                   for k in ("r", "r_f", "r_o", "success", "feasible", "pgap")))
    assert all(abs(r["r"] - 2.0) < 1e-6 for r in rows["label"]), "labels must score R_f = R_o = 1"
    assert all(r["r"] == 0.0 for r in rows["garbage"]), "unparsable answers must score 0"
    assert all(r["success"] == 0 and r["r_o"] == 0.5 and r["r_f"] < 1.0 for r in rows["perturbed"]), \
        "near-miss answers fail (R_o = 0.5) with partial feasibility credit"
    print(f"rl_reward self-test passed on {len(insts)} lines of {path}")


if __name__ == "__main__":
    import sys
    _selftest(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
