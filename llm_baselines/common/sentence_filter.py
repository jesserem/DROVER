"""The corrupted-sentence filter shared by the LLM baselines.

Some test sentences of the relabelled TSP and CVRP sets had numbers (list labels, counts) overwritten with node ids
when the ids were relabelled. These checks compare a sentence with its line's ground-truth Extra and flag such
sentences; the LLM baselines exclude the flagged lines (`corrupted_filter`), or report with and without them
(llmco/score.py). The checks see the sentence and Extra only; nothing here reaches a solver.

The pieces below are taken unchanged from the paraphrase pipeline's checks (L1 format, L2 content): the Extra
parser (`parse_extra`, `split_line`) and `check_sentence` with its helpers.
"""
from __future__ import annotations

import ast
import re
from collections import Counter

# --- Extra parsing (condition types of the PCond test sets) ------------------------------------------------------

# Structural kind of each type, which decides the deterministic content check.
KIND = {2: "seq", 7: "seq", 50: "seq",
        4: "pairs", 10: "pairs", 56: "pairs", 57: "pairs",
        5: "set", 9: "set", 51: "set", 52: "set", 101: "set", 102: "set",
        11: "groups", 103: "groups", 107: "groups",
        6: "or", 58: "or", 8: "between", 12: "composite", 53: "count",
        54: "position", 55: "position", 104: "card", 105: "card", 106: "card"}


NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "single": 1,
                "both": 2}


def parse_extra(ct: int, extra: str) -> dict:
    """Canonical structure of the ground-truth constraint."""
    extra = extra.strip()
    kind = KIND[ct]
    out = {"ct": ct, "kind": kind}
    if kind == "composite":
        left, right = extra.split(" AND ", 1)
        comps = []
        for part in (left, right):
            sub_ct, sub_extra = part.split(" ", 1)
            comps.append(parse_extra(int(sub_ct), sub_extra))
        out["components"] = comps
        out["ids"] = [i for c in comps for i in c["ids"]]
        return out
    if kind in ("seq", "set"):
        out["ids"] = [int(x) for x in ast.literal_eval(extra)]
    elif kind == "pairs":
        out["pairs"] = [tuple(int(x) for x in p) for p in ast.literal_eval(extra)]
        out["ids"] = [i for p in out["pairs"] for i in p]
    elif kind == "groups":
        if ct == 11:
            n, rest = extra.split(" ", 1)
            out["count"] = int(n)
            groups = ast.literal_eval(rest)
        else:
            groups = ast.literal_eval(extra)
        out["groups"] = [[int(x) for x in g] for g in groups]
        out["ids"] = [i for g in out["groups"] for i in g]
    elif kind == "or":
        vals = [int(x) for x in (ast.literal_eval(extra) if extra.startswith("[") else extra.split())]
        out["anchor"], out["cands"] = vals[0], vals[1:]
        out["ids"] = vals
    elif kind == "between":
        a, b, rest = extra.split(" ", 2)
        out["endpoints"] = (int(a), int(b))
        out["inner"] = [int(x) for x in ast.literal_eval(rest)]
        out["ids"] = [int(a), int(b)] + out["inner"]
    elif kind == "count":
        out["count"] = int(extra)
        out["ids"] = []
    elif kind == "position":
        node, pos = extra.split()
        out["ids"] = [int(node)]
        out["position"] = pos
    elif kind == "card":
        op, k, nodes = ast.literal_eval(extra)
        out["op"], out["count"] = op, int(k)
        out["ids"] = [int(x) for x in nodes]
    return out



def split_line(line: str):
    """(prefix up to and including ' command ', sentence, suffix from ' CondType ') or None."""
    m = re.search(r" command (.*?) CondType (\d+)(?: Extra (.*))?$", line.rstrip("\n"))
    if not m:
        return None
    start, end = m.start(1), m.end(1)
    return line[:start], m.group(1), line[end:].rstrip("\n"), int(m.group(2)), (m.group(3) or "")


# --- sentence checks against the ground-truth Extra ----------------------------------------------------------

_INT = re.compile(r"(?<![\w.])(\d+)(?!\.\d)(?!\w)")
# List labels; only values up to the number of items count as labels, so a label that relabel.py
# overwrote with a node id (e.g. "(127)" or "262)") is still caught as a stray id.
#   "(2)" anywhere (a pair would contain a comma), "2)" right after ; : | or at the start,
#   and "step 2:" / "region 2:" style labels.
_LABELS = [re.compile(r"\((\d{1,4})\)"),
           re.compile(r"(?:(?<=^)|(?<=[;:|])|(?<=[;:|]\s))(\d{1,4})\)"),
           re.compile(r"(?i)\b(?:step|region|group|set|cluster|pair|item|option|candidate)\s+(\d{1,4})\s*:")]
# A rewrite must end like a sentence; one that stops mid-clause hit the token limit.
_END = re.compile(r"[.?!)\]}\"'”’»…]\s*$")
_BAD_FORMAT = re.compile(r"(?i)\b(?:here is|here's|rewritten|instruction:|condtype|extra:|note:|explanation)|[*`]|\n")

_LE = r"(?:at most|no more than|not more than|up to|a maximum of|maximum of|or fewer|or less|<=|≤)"
_GE = r"(?:at least|no fewer than|not fewer than|a minimum of|minimum of|or more|>=|≥)"
_EQ = r"(?:exactly|precisely)"
# Operators that contradict the true one when they sit right next to the count.
_CONTRA = {">=": [_LE, _EQ], "<=": [_GE, _EQ], "==": [_LE, _GE]}
_OP_OF = {104: ">=", 105: "==", 106: "<=", 53: "<=", 11: ">="}
# Comparisons that precede the count ("at least 3"); "3 or more" style suffixes are left out.
_PRE_OP = (r"(?:at least|at most|exactly|precisely|no more than|not more than|no fewer than|not fewer than|"
           r"no less than|not less than|up to|a minimum of|minimum of|a maximum of|maximum of|<=|>=|≤|≥)")

# Strengthenings that the id and count checks cannot see: an order, an exclusivity or an exclusive
# "or" that the rewrite states but neither Extra nor the original does.
_ORDER = re.compile(r"(?i)\b(?:in (?:this|that|the (?:same|given|listed|stated|specified|exact)|exact) (?:order|sequence)"
                    r"|(?:exact|precise|strict) (?:order|sequence)|in sequence|respectively|in order(?! to| for))\b")
_EXCLUSIVE = re.compile(r"(?i)\b(?:(?:exactly|only|solely|exclusively)\s+(?:the\s+)?(?:nodes?|customers?|vertices|vertex|"
                        r"elements?|these|those|#?\d)|no other (?:nodes?|customers?|vertices|elements?|stops?|members?)"
                        r"|nothing else|and no others?)\b")
# "only one ... is required" means at least one in the generator's own templates, so it is left out.
_XOR = re.compile(r"(?i)\b(?:exactly one|but not both|not both|never both)\b")
_ZERO_OK = re.compile(r"(?i)\b(?:at most|no more than|not more than|up to|maximum of|or none|or no|none|zero)\b")
_UNORDERED = {4, 5, 6, 8, 9, 10, 11, 51, 52, 56, 57, 58, 101, 102, 103, 104, 105, 106, 107}
# Sequence types need the nodes one right after another; "in this order" alone drops that.
_CONSECUTIVE = re.compile(r"(?i)\b(?:consecutive\w*|in a row|one (?:right |directly )?after (?:the )?(?:other|another)|directly|"
                          r"immediately|segment\w*|block\w*|stretch\w*|contiguous\w*|uninterrupted|unbroken|back-to-back|"
                          r"sub-?routes?|next to each other|adjacent|without (?:any )?(?:other |outside )?"
                          r"(?:nodes?|stops?|customers?|detours?)|without (?:detours?|skipping|interruption)|"
                          r"no (?:other|outside) (?:nodes?|stops?|customers?))\b")
# A Not-Subtour rewrite that also forbids partial runs strengthens it (other orders and partial runs are allowed).
_PARTIAL = re.compile(r"(?i)\b(?:partial\w*|portions?|sub-?sequences?|any part)\b")
_PERMIT = re.compile(r"(?i)\b(?:allowed|fine|permitted|acceptable|ok|okay|may)\b")
_INCLUSIVE = {51, 101, 104}


def _label_values(text: str, n_items: int):
    return sorted({int(m.group(1)) for pat in _LABELS for m in pat.finditer(text) if int(m.group(1)) <= max(n_items, 1)})


def _ints(text: str, n_items: int):
    """Integers in order of appearance, excluding list labels such as '1)' or '(2)'."""
    labels = {m.start(1) for pat in _LABELS for m in pat.finditer(text) if int(m.group(1)) <= max(n_items, 1)}
    return [int(m.group(1)) for m in _INT.finditer(text) if m.start(1) not in labels]


def _num_alts(k: int):
    alts = [str(k)] + [w for w, v in NUMBER_WORDS.items() if v == k and w != "both"]
    return "(?:" + "|".join(re.escape(a) for a in alts) + ")"


def _count_present(text: str, k: int) -> bool:
    return re.search(rf"(?<![\w.]){_num_alts(k)}(?!\w)", text, re.I) is not None


def _stated_counts(text: str):
    """Numbers stated as a count: right after a comparison ("at least 3") or before "out of"."""
    words = "|".join(w for w in NUMBER_WORDS if w != "both")
    num = rf"(\d+|{words})"
    found = re.findall(rf"(?i)(?<!\w){_PRE_OP}\s+(?:of\s+)?(?:the\s+)?{num}(?!\w)", text)
    found += re.findall(rf"(?i)(?<![\w.]){num}\s+out\s+of\b", text)
    return [int(x) if x.isdigit() else NUMBER_WORDS[x.lower()] for x in found]


_GROUP_COUNT = re.compile(r"(?i)(?<![\w.])(\d+)\s+(?:candidate\s+|node\s+)?(?:clusters|groups|candidates|node sets)\b")
_NOT_STRICT = re.compile(r"(?i)\b(?:not|never|whether|either|regardless|no matter|without|need not)\b|n't\b")


def _strict_order(text: str) -> bool:
    """An order phrase that is not negated or offered as one alternative ("in this order or reversed")."""
    for m in _ORDER.finditer(text):
        if re.match(r"\s*,?\s*(?:or|nor)\b", text[m.end():]) or _NOT_STRICT.search(text[max(0, m.start() - 40):m.start()]):
            continue
        return True
    return False


def _strengthened(t: str, ct: int, orig: str):
    out = []
    if ct in _UNORDERED and _strict_order(t) and not _ORDER.search(orig):
        out.append("added-order")
    if ct in _INCLUSIVE and _EXCLUSIVE.search(t) and not _EXCLUSIVE.search(orig):
        out.append("added-exclusivity")
    if ct in (6, 58) and _XOR.search(t) and not _XOR.search(orig):
        out.append("exclusive-or")
    if ct == 103 and re.search(r"(?i)\bexactly one\b", t) and not _ZERO_OK.search(t):
        out.append("operator")
    if ct in (2, 7, 50) and _CONSECUTIVE.search(orig) and not _CONSECUTIVE.search(t):
        out.append("dropped-consecutive")
    if ct == 7 and _PARTIAL.search(t) and not _PARTIAL.search(orig) and not _PERMIT.search(t):
        out.append("added-scope")
    return out


def _contradicting_operator(text: str, k: int, op: str) -> bool:
    num = _num_alts(k)
    for bad in _CONTRA[op]:
        if re.search(rf"(?i){bad}\s+(?:of\s+)?(?:the\s+)?{num}(?!\w)", text) or \
           re.search(rf"(?i)(?<![\w.]){num}\s+{bad}", text):
            return True
    return False


def _contiguous_groups(occ, groups) -> bool:
    gid = {i: g for g, grp in enumerate(groups) for i in grp}
    seq = [gid[i] for i in occ if i in gid]
    blocks = [g for j, g in enumerate(seq) if j == 0 or seq[j - 1] != g]
    if sorted(blocks) != list(range(len(groups))):
        return False
    return all(set(groups[g]) <= set(i for i in occ if gid.get(i) == g) for g in range(len(groups)))


def _pairs_match(occ, pairs) -> bool:
    if len(occ) != 2 * len(pairs):
        return False
    got = Counter(frozenset(occ[j:j + 2]) for j in range(0, len(occ), 2))
    return got == Counter(frozenset(p) for p in pairs)


def check_sentence(text: str, gt: dict, original: str | None = None):
    reasons = []
    t = text.strip()
    # L1 format
    if not t:
        return False, ["empty"]
    if _BAD_FORMAT.search(t):
        reasons.append("format")
    if original is not None:
        if len(t) > max(450, 2.5 * len(original)) or len(t) < 0.3 * len(original):
            reasons.append("length")
        if t.startswith(("\"", "'", "“")) and t.endswith(("\"", "'", "”")):
            reasons.append("quoted")
        if not _END.search(t):
            reasons.append("truncated")
    # L2 content
    ct, kind = gt["ct"], gt["kind"]
    ids = gt["ids"]
    id_set = set(ids)
    parts = gt["components"] if kind == "composite" else [gt]
    n_items = max([len(p.get("pairs", [])) or len(p.get("groups", [])) or len(p["ids"]) for p in parts] + [1])
    occ_all = _ints(t, n_items)
    labels = _label_values(t, n_items)
    if labels and labels[0] == 2:
        reasons.append("label-sequence")  # "1)" relabeled into a node id (plan E0.6)
    # Numbers that may appear besides node ids: the counts, item numbering / sizes, and route indices.
    allowed = set(range(0, n_items + 1)) | {len(p["ids"]) for p in parts}
    for p in parts:
        if "count" in p:
            allowed.add(p["count"])
    if any(x not in id_set and x not in allowed for x in occ_all):
        reasons.append("unexpected-number")
    if id_set - set(occ_all):
        reasons.append("missing-id")
    for p in parts:
        occ = [x for x in occ_all if x in set(p["ids"])]
        if p["kind"] == "seq" and kind != "composite" and occ != p["ids"]:
            reasons.append("sequence-order")
        elif p["kind"] == "pairs" and kind != "composite" and not _pairs_match(occ, p["pairs"]):
            reasons.append("pairs")
        elif p["kind"] == "groups" and kind != "composite" and not _contiguous_groups(occ, p["groups"]):
            reasons.append("groups")
        if "count" in p:
            # When every group must hold (N = M), the sentence need not state N ("keep each cluster
            # intact", "reject any route that splits one of these clusters").
            every = p["kind"] == "groups" and p["count"] == len(p["groups"])
            if not _count_present(t, p["count"]) and not every:
                reasons.append("count")
            op = _OP_OF.get(p["ct"])
            if op and _contradicting_operator(t, p["count"], op):
                reasons.append("operator")
            if any(x != p["count"] for x in _stated_counts(t)):
                reasons.append("count")
            if p["kind"] == "groups" and any(int(x) not in (p["count"], len(p["groups"])) for x in _GROUP_COUNT.findall(t)):
                reasons.append("count")  # e.g. "the tour has 42 candidate clusters" (plan E0.6)
    if original is not None and kind != "composite":
        reasons += _strengthened(t, ct, original)
    return not reasons, sorted(set(reasons), key=reasons.index)



def corrupted_filter():
    """The paraphrase pipeline's L1-L2 checks: they flag the test sentences whose numbers the relabelling
    corrupted, so those lines are excluded. Returns a predicate on parsed fields (sentence, ct, extra): True if the
    sentence is kept."""
    return lambda f: check_sentence(f["sentence"], parse_extra(f["ct"], f["extra"]))[0]
