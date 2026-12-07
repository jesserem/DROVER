"""The base prompt template of the two-stage baseline, and its repair message.

One template for all three problems and their solvers (common.SOLVERS); only the problem's description, its base
program and its solver's interface change. The LLM gets the base program (its docstring gives the input and output format and facts about the
program's own files), the instance size, the preference sentence verbatim, and the solver's complete interface:
every public name, listed mechanically from the installed software (make_reference.py), so nothing in it was chosen
with the preference types in mind. It is not told the preference's type, its formal form, a label, a cost, or which
solver feature fits which kind of requirement: it chooses and writes the constraints itself. Nothing checks the
requirement for it (PCond-CO, Def. 1), and the prompt says so.
"""
from __future__ import annotations

import json
import os

from llm_baselines.two_stage.common import BASE_PROGRAMS, SOLVERS, reference_path

SYSTEM = ("You are an expert in combinatorial optimization who writes correct and efficient Python programs for "
          "optimization solvers.")

USER = """The Python program below solves the {name} with {solver}. It reads one instance from a JSON file and prints the best solution it finds.

The base program:

```python
{code}
```

The complete interface of {solver}, every public name of the installed version, listed mechanically:

{reference}

A user adds this requirement, in natural language:

"{sentence}"

Modify the program so that the solution it prints satisfies the requirement and, among such solutions, is as good as possible ({objective}).

This instance has {summary}. The requirement names {kind} by their ids in the instance file{depot}.

Rules:
1. The requirement exists only as the sentence above, and nothing will check the solution against it: the program itself has to make its solution satisfy the requirement.
2. The solution must stay a valid {short} solution: {base_rules}.
3. The program is run as `{command}`. Keep this command line, and print the `SOLUTION:` and `SOLVE_SECONDS:` lines in the same format as the base program.
4. All solving must finish within --time_limit seconds, which can be well under one second.
5. Use only the Python standard library, numpy and the packages the base program imports.
6. Reply with the complete program in one ```python code block."""

REPAIR = """Running this program on the instance with --time_limit {time_limit:g} failed: {error}

Fix the program. The rules above still apply. Reply with the complete program in one ```python code block."""

PROBLEMS = {
    "tsp": dict(name="travelling salesman problem (TSP)", short="TSP",
                objective="a shorter tour is better", kind="nodes", depot="",
                base_rules="a tour that visits every node exactly once"),
    "cvrp": dict(name="capacitated vehicle routing problem (CVRP)", short="CVRP",
                 objective="a shorter total length of all routes is better", kind="customers",
                 depot=" (the depot has id 0)",
                 base_rules="routes that start and end at the depot, serve every customer exactly once and carry "
                            "at most the vehicle capacity each"),
    "mis": dict(name="maximum independent set problem (MIS)", short="MIS",
                objective="more selected nodes is better", kind="nodes", depot="",
                base_rules="a set of nodes of which no two are joined by an edge"),
}
_COMMAND = "python program.py --instance instance.json --time_limit SECONDS"
SOLVER_TEXT = {"lkh": dict(solver="LKH-3", command=_COMMAND),
               "ortools": dict(solver="the OR-Tools routing library", command=_COMMAND),
               "gurobi": dict(solver="Gurobi", command=_COMMAND + " --threads K")}


def summary(problem: str, inst: dict) -> str:
    if problem == "tsp":
        return f"{len(inst['nodes'])} nodes"
    if problem == "cvrp":
        total = sum(c["demand"] for c in inst["customers"])
        return (f"{len(inst['customers'])} customers with a total demand of {total}, and vehicles of capacity "
                f"{inst['capacity']}")
    return f"{len(inst['nodes'])} nodes and {len(inst['edges'])} edges"


def base_messages(problem: str, sentence: str, inst: dict, solver: str | None = None) -> list[dict]:
    """The round-0 conversation: everything the LLM sees about this instance."""
    solver = solver or SOLVERS[problem][0]
    with open(BASE_PROGRAMS[problem, solver]) as fh:
        code = fh.read().strip()
    with open(reference_path(solver)) as fh:
        reference = fh.read().strip()
    user = USER.format(**PROBLEMS[problem], **SOLVER_TEXT[solver], sentence=sentence, summary=summary(problem, inst),
                       code=code, reference=reference)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def repair_messages(base: list[dict], reply: str, time_limit: float, error: str) -> list[dict]:
    """The conversation of a repair round: the base prompt, the last reply and what went wrong when it ran."""
    return base + [{"role": "assistant", "content": reply},
                   {"role": "user", "content": REPAIR.format(time_limit=time_limit, error=error)}]


if __name__ == "__main__":
    # print the round-0 prompt of a prepared instance: python -m llm_baselines.two_stage.prompts <work dir> [solver]
    import sys

    work = sys.argv[1]
    inst = json.load(open(os.path.join(work, "instance.json")))
    problem = "cvrp" if "customers" in inst else ("tsp" if inst["nodes"] and isinstance(inst["nodes"][0], dict) else "mis")
    for m in base_messages(problem, open(os.path.join(work, "sentence.txt")).read(), inst, *sys.argv[2:3]):
        print(f"=== {m['role']}\n{m['content']}\n")
