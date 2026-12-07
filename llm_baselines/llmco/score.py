"""Score LLMCoSolver answers with the project's canonical evaluators.

An answer that is infeasible for the base problem (unparsable, unknown node,
not a tour / not every customer once / over capacity / not independent) fails
its preference. Metrics follow the paper: SR, g_succ (mean gap of the
successful instances) and the penalized gap SR*g_succ + (1-SR)*100, plus
LLMCoSolver's feasibility rate. CondType-1 rows succeed when feasible.
"""

from __future__ import annotations

import collections
import json

import numpy as np

from tai import Instance, label_objective, objective, parse_answer  # puts the repository root on sys.path

from drover.conditions.condition_type import ConditionType  # noqa: E402
from drover.conditions.cvrp import eval_cvrp_cond  # noqa: E402
from drover.conditions.mis import eval_mis_cond  # noqa: E402
from drover.conditions.tsp import eval_cond  # noqa: E402

STANDARD = ConditionType.STANDARD.value


def type_label(ct: int) -> str:
    try:
        return ConditionType(ct).label
    except ValueError:
        return f"type_{ct}"


def score_answer(inst: Instance, text: str) -> dict:
    sol, reason = parse_answer(inst, text)
    gt = label_objective(inst)
    rec = {"line_idx": inst.line_idx, "cond_type": inst.cond_type, "feasible": int(sol is not None),
           "reason": reason, "gt_obj": gt, "obj": None, "gap": None, "success": 0, "score": 0.0}
    if sol is None:
        return rec
    obj = objective(inst, sol)
    rec["obj"] = obj
    if inst.problem == "mis":
        rec["gap"] = (gt - obj) / gt * 100.0 if gt > 0 else 0.0
    else:
        rec["gap"] = (obj - gt) / gt * 100.0 if gt > 0 else 0.0
    if inst.cond_type == STANDARD:
        rec["success"], rec["score"] = 1, 1.0
        return rec
    extra = (inst.extra,)
    if inst.problem == "tsp":
        sr, sc = eval_cond(sol, extra, inst.cond_type, node_idx=inst.node_idx)
    elif inst.problem == "cvrp":
        sr, sc = eval_cvrp_cond(list(sol), extra, inst.cond_type, depot=0, node_idx=inst.node_idx)
    else:
        sr, sc = eval_mis_cond({"n": inst.n, "edges": inst.edges, "selected": np.nonzero(sol)[0].tolist()},
                               extra, inst.cond_type, node_idx=inst.node_idx)
    rec["success"], rec["score"] = int(sr), float(sc)
    return rec


# ---------------------------------------------------------------------------
# E0.6: test sentences whose numbers the relabelling overwrote with node ids (llm_baselines/common/sentence_filter.py)
# ---------------------------------------------------------------------------

_paraphrase = None


def flag_corrupted(line: str) -> bool:
    """True if the corrupted-sentence filter's checks reject the line's own sentence (E0.6)."""
    global _paraphrase
    if _paraphrase is None:
        from llm_baselines.common.sentence_filter import check_sentence, parse_extra, split_line
        _paraphrase = (check_sentence, parse_extra, split_line)
    check_sentence, parse_extra, split_line = _paraphrase
    sp = split_line(line)
    if sp is None or sp[3] == STANDARD:
        return False
    try:
        return not check_sentence(sp[1], parse_extra(sp[3], sp[4]))[0]
    except (KeyError, ValueError, IndexError, SyntaxError):
        return False                       # types the checker does not cover (zero-shot)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _metrics(rs: list[dict]) -> dict:
    n = len(rs)
    sr = float(np.mean([r["success"] for r in rs])) if n else 0.0
    gaps = [r["gap"] for r in rs if r["success"]]
    g_succ = float(np.mean(gaps)) if gaps else None
    return {"n": n, "fea": float(np.mean([r["feasible"] for r in rs])) if n else 0.0, "sr": sr,
            "g_succ": g_succ, "gap": sr * (g_succ or 0.0) + (1.0 - sr) * 100.0,
            "time": float(np.mean([r["time"] for r in rs])) if n and "time" in rs[0] else None}


def summarize(records: list[dict], title: str = "") -> dict:
    by_type = collections.defaultdict(list)
    for r in records:
        by_type[r["cond_type"]].append(r)
    cond = [r for r in records if r["cond_type"] != STANDARD]
    out = {"by_type": {type_label(ct): _metrics(rs) for ct, rs in sorted(by_type.items())},
           "conditional": _metrics(cond), "all": _metrics(records)}
    types = [m for k, m in out["by_type"].items() if k != "standard"]
    out["conditional_type_mean"] = {k: float(np.mean([m[k] for m in types])) for k in ("fea", "sr", "gap")} \
        if types else {}
    unflagged = [r for r in cond if not r.get("flagged")]
    if len(unflagged) != len(cond):
        out["conditional_excl_e06"] = _metrics(unflagged)
    _print(out, title)
    return out


def _print(s: dict, title: str):
    fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
    print(f"\n{title}\n{'type':<26}{'n':>6}{'fea':>8}{'SR':>8}{'g_succ':>9}{'Gap':>9}")
    rows = list(s["by_type"].items()) + [("CONDITIONAL", s["conditional"])]
    if "conditional_excl_e06" in s:
        rows.append(("COND. excl. E0.6", s["conditional_excl_e06"]))
    for k, m in rows:
        print(f"{k:<26}{m['n']:>6}{m['fea']:>8.3f}{m['sr']:>8.3f}{fmt(m['g_succ'], '9.2f'):>9}{m['gap']:>9.2f}")


def dump_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
