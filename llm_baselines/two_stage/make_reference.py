"""Write the interface reference of each base program's solver: every public name, read mechanically from the
installed software, with no selection by us. The LLM thus knows everything the solver offers without being told
which part suits a requirement (earlier hand-written lists had mirrored the label pipeline's encodings).
prompts.py appends base_programs/reference_<solver>.txt to the prompt.

- lkh (TSP): LKH-3.0.13's own specification, i.e. every keyword line of the documentation comments in
  LKH's SRC/ReadProblem.c (problem file) and ReadParameters.c (parameter file); LKH_SRC is LKH's SRC folder
  (default: SRC next to $LKH_BIN).
- ortools (CVRP): every public name of the OR-Tools classes the base program reaches (index manager, routing model,
  dimension, routing.solver(), variables, expressions, constraints, assignment), every field of the search
  parameters, and every value of the two strategy enums.
- gurobi (MIS): every public name of gurobipy's Model, Var, LinExpr and tupledict, the module's functions, GRB's
  constants, the callback codes (GRB.Callback) and Gurobi's parameters.
  The MIS test runs of Table 4 and the RB-[200-300] zero-shot set had the version without tupledict and
  GRB.Callback; the RB-[800-1200] zero-shot run had this one.

  <python with ortools> -P -m llm_baselines.two_stage.make_reference lkh ortools
  <python with gurobipy> -P -m llm_baselines.two_stage.make_reference gurobi
"""
from __future__ import annotations

import inspect
import os
import re
import shutil
import sys
import textwrap

from llm_baselines.two_stage.common import LKH_BIN, reference_path

LKH_SRC = os.environ.get("LKH_SRC") or os.path.join(
    os.path.dirname(os.path.realpath(shutil.which(LKH_BIN) or LKH_BIN)), "SRC")


def _names(obj) -> list[str]:
    return sorted(n for n in dir(obj) if not n.startswith("_") and n != "thisown")


def _block(title: str, names) -> str:
    return f"{title} ({len(names)}):\n" + textwrap.fill(", ".join(names), 116, initial_indent="  ",
                                                         subsequent_indent="  ") + "\n"


def lkh() -> str:
    out = ["LKH-3.0.13 (version of the LKH binary the program runs). Every keyword line of its documentation "
           "(SRC/ReadProblem.c and SRC/ReadParameters.c):"]
    for fname, title in (("ReadProblem.c", "Problem file"), ("ReadParameters.c", "Parameter file")):
        lines = []
        for ln in open(os.path.join(LKH_SRC, fname)):
            if ln.startswith(" */"):
                break
            m = re.match(r"^ \* ([A-Z][A-Z0-9_\-]*(?:\s*[:=].*|\s{2,}\S.*|))$", ln.rstrip())
            if m:
                lines.append("  " + re.sub(r"\s{2,}", "  ", m.group(1)))
        out.append(f"{title}:\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def ortools() -> str:
    import ortools
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    out = [f"OR-Tools {ortools.__version__} (ortools.constraint_solver.pywrapcp). Every public name:"]
    for cls in ("RoutingIndexManager", "RoutingModel", "RoutingDimension", "Solver", "IntVar", "IntExpr",
                "Constraint", "Assignment"):
        out.append(_block(f"pywrapcp.{cls}", _names(getattr(pywrapcp, cls))))
    params = pywrapcp.DefaultRoutingSearchParameters()
    out.append(_block("RoutingSearchParameters fields", sorted(f.name for f in params.DESCRIPTOR.fields)))
    for enum in ("FirstSolutionStrategy", "LocalSearchMetaheuristic"):
        values = getattr(routing_enums_pb2, enum).DESCRIPTOR.enum_types[0].values
        out.append(_block(f"routing_enums_pb2.{enum}.Value", [v.name for v in values]))
    return "\n".join(out)


def gurobi() -> str:
    import gurobipy as gp
    from gurobipy import GRB
    major, minor, tech = gp.gurobi.version()
    out = [f"gurobipy {major}.{minor}.{tech}. Every public name:"]
    for cls in ("Model", "Var", "LinExpr", "tupledict"):
        out.append(_block(f"gurobipy.{cls}", _names(getattr(gp, cls))))
    funcs = [n for n in _names(gp) if callable(getattr(gp, n)) and not inspect.isclass(getattr(gp, n))]
    out.append(_block("gurobipy functions", funcs))
    out.append(_block("GRB constants", [n for n in _names(GRB) if not inspect.isclass(getattr(GRB, n))]))
    out.append(_block("GRB.Callback (callback codes)", _names(GRB.Callback)))
    out.append(_block("GRB.Param (model.Params.<name>)", _names(GRB.Param)))
    return "\n".join(out)


MAKERS = {"lkh": lkh, "ortools": ortools, "gurobi": gurobi}


if __name__ == "__main__":
    for solver in sys.argv[1:]:
        text = MAKERS[solver]()
        with open(reference_path(solver), "w") as fh:
            fh.write(text.rstrip() + "\n")
        print(f"{reference_path(solver)}: {len(text)} characters, {len(text.split())} words")
