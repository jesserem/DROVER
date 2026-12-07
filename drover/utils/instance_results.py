"""Per-instance benchmark result tables (TSPLIB / CVRPLIB evaluations).

Lines generated from benchmark instances carry a trailing `` NAME <stem>`` tag
(``data_generation_code/tsplib_source.py``, ``data_generation_cvrp/cvrplib_source.py``).
The data stores expose it as ``pre_instance_names`` and the models stamp it on
every eval record as ``instance_name`` (``None`` for ordinary datasets).  At
flush time the records of a tagged split are aggregated per condition type and
per instance -- an instance usually has several samples per condition -- into
one CSV per condition plus a combined CSV over all conditions.

Columns (one row per instance, statistics over its samples of that condition)::

    name, num_nodes,
    avg_success_rate, standard_deviation_success_rate,
    average_gap, standard_deviation_gap,
    average_penalized_gap, standard_deviation_penalized_gap,
    average_run_time, standard_deviation_run_time,
    best_avg_success_rate, best_std_success_rate, best_avg_gap, best_std_gap,
    num_samples

* success / gap use the LAST sample of each record (``success_rate`` /
  ``last_drop``, the headline wandb metrics); the ``best_*`` columns use the
  best candidate of the record (``best_success_rate`` / ``best_drop``).
* gap = (cost - ground truth of the data line) / ground truth * 100.
* ``average_gap`` / ``standard_deviation_gap`` are taken over the SUCCESSFUL
  samples only (``success_rate == 1``), i.e. the per-instance analogue of the
  wandb ``success_greedy_drop`` metric; likewise ``best_avg_gap`` /
  ``best_std_gap`` over the samples with ``best_success_rate == 1``
  (``best_success_greedy_drop``).  An instance without a successful sample
  gets an empty cell (NaN) in these columns.
* ``average_penalized_gap`` / ``standard_deviation_penalized_gap`` are taken
  over ALL samples, where a failed sample counts as a gap of
  ``PENALIZED_GAP_FAILURE`` (100) and a successful one as its ``last_drop``.
* run time = ``all_greedy_time`` (per-instance sampling time, incl. 2-opt).
* std = sample standard deviation (ddof=1); 0 for a single sample.
* num_nodes = ``num_customers`` when the record has it (CVRP: customers only,
  depot excluded), else ``num_nodes``.
"""
from __future__ import annotations

import csv
import math
import os
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Gap (in %) charged to a sample whose route violates the command.
PENALIZED_GAP_FAILURE: float = 100.0

COLUMNS: List[str] = [
    "name",
    "num_nodes",
    "avg_success_rate",
    "standard_deviation_success_rate",
    "average_gap",
    "standard_deviation_gap",
    "average_penalized_gap",
    "standard_deviation_penalized_gap",
    "average_run_time",
    "standard_deviation_run_time",
    "best_avg_success_rate",
    "best_std_success_rate",
    "best_avg_gap",
    "best_std_gap",
    "num_samples",
]
COMBINED_COLUMNS: List[str] = ["condition"] + COLUMNS

# (value key, success-filter key or None, avg column, std column)
# A filter key restricts the statistic to the samples whose filter value == 1.
_STATS = [
    ("success_rate", None, "avg_success_rate", "standard_deviation_success_rate"),
    ("last_drop", "success_rate", "average_gap", "standard_deviation_gap"),
    ("all_greedy_time", None, "average_run_time", "standard_deviation_run_time"),
    ("best_success_rate", None, "best_avg_success_rate", "best_std_success_rate"),
    ("best_drop", "best_success_rate", "best_avg_gap", "best_std_gap"),
]


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def _std(xs: Sequence[float]) -> float:
    if not len(xs):
        return float("nan")
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def _is_success(rec: dict, key: str) -> bool:
    v = rec.get(key)
    return v is not None and float(v) == 1.0


def _values(recs: Sequence[dict], key: str, filter_key: Optional[str]) -> List[float]:
    out = []
    for r in recs:
        if r.get(key) is None:
            continue
        if filter_key is not None and not _is_success(r, filter_key):
            continue
        out.append(float(r[key]))
    return out


def penalized_gaps(recs: Sequence[dict]) -> List[float]:
    """Per-sample gap with failures charged ``PENALIZED_GAP_FAILURE``.

    Uses the last sample of each record (``success_rate`` / ``last_drop``).
    """
    out = []
    for r in recs:
        if r.get("success_rate") is None:
            continue
        if _is_success(r, "success_rate"):
            if r.get("last_drop") is None:
                continue
            out.append(float(r["last_drop"]))
        else:
            out.append(PENALIZED_GAP_FAILURE)
    return out


def tagged_records(outputs: Iterable[dict]) -> List[dict]:
    """Eval records that carry a benchmark instance name."""
    return [o for o in outputs if o.get("instance_name")]


def aggregate_instance_results(outputs: Iterable[dict]) -> "OrderedDict[str, List[dict]]":
    """Group eval records by condition and instance; one row dict per instance.

    Returns ``{cond_label: [row, ...]}`` (conditions sorted by label, rows
    sorted by ``(num_nodes, name)``); empty when no record is tagged.
    """
    by_cond: Dict[str, "OrderedDict[str, List[dict]]"] = {}
    for o in tagged_records(outputs):
        cond = str(o.get("cond_label", "unknown"))
        by_cond.setdefault(cond, OrderedDict()).setdefault(str(o["instance_name"]), []).append(o)

    result: "OrderedDict[str, List[dict]]" = OrderedDict()
    for cond in sorted(by_cond):
        rows = []
        for name, recs in by_cond[cond].items():
            first = recs[0]
            n_nodes = first.get("num_customers", first.get("num_nodes"))
            row = {"name": name, "num_nodes": None if n_nodes is None else int(n_nodes)}
            for key, filter_key, avg_col, std_col in _STATS:
                vals = _values(recs, key, filter_key)
                row[avg_col] = _mean(vals)
                row[std_col] = _std(vals)
            pen = penalized_gaps(recs)
            row["average_penalized_gap"] = _mean(pen)
            row["standard_deviation_penalized_gap"] = _std(pen)
            row["num_samples"] = len(recs)
            rows.append(row)
        rows.sort(key=lambda r: (-1 if r["num_nodes"] is None else r["num_nodes"], r["name"]))
        result[cond] = rows
    return result


def _is_nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _fmt(v) -> str:
    if v is None or _is_nan(v):
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def write_instance_result_csvs(
    rows_by_cond: "OrderedDict[str, List[dict]]", out_dir: str, split: str
) -> Tuple["OrderedDict[str, str]", Optional[str]]:
    """Write ``{split}_{cond}_per_instance.csv`` per condition plus
    ``{split}_all_conditions_per_instance.csv``; returns ``(paths_by_cond, combined_path)``."""
    if not rows_by_cond:
        return OrderedDict(), None
    os.makedirs(out_dir, exist_ok=True)
    paths: "OrderedDict[str, str]" = OrderedDict()
    for cond, rows in rows_by_cond.items():
        path = os.path.join(out_dir, f"{split}_{cond}_per_instance.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            for r in rows:
                w.writerow([_fmt(r[c]) for c in COLUMNS])
        paths[cond] = path
    combined = os.path.join(out_dir, f"{split}_all_conditions_per_instance.csv")
    with open(combined, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COMBINED_COLUMNS)
        for cond, rows in rows_by_cond.items():
            for r in rows:
                w.writerow([cond] + [_fmt(r[c]) for c in COLUMNS])
    return paths, combined


def table_rows(rows: List[dict], cond: Optional[str] = None) -> List[list]:
    """Rows as plain lists (for ``wandb.Table``); ``cond`` prepends a condition
    column.  NaN cells (no successful sample) become ``None``."""
    out = []
    for r in rows:
        vals = [None if _is_nan(r[c]) else r[c] for c in COLUMNS]
        out.append(([cond] + vals) if cond is not None else vals)
    return out
