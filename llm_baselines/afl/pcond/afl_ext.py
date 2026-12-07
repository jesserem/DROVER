"""Everything the PCond adaptation adds to AFL's agents, in one place (the patch in ../afl_pcond.patch calls these).

- Prompt lines: the PREFERENCE field (the preference sentence, verbatim) is a hard constraint, its parameters are
  read from its text, the search steps keep it (e.g. a limit on the number of routes), and `main` prints its routes.
  No line says which kind of preference an instance has: that is only in the sentence.
- Loop caps: AFL repeats each judge/revise loop until the judge says True; with an open model that can be forever.
- Tolerant parsing of the agents' replies: preference sentences contain [...] lists, and Gemma may add markdown or
  preambles around AFL's fixed answer formats.
"""
from __future__ import annotations

import os
import re
from collections import Counter

# --- prompt lines ---------------------------------------------------------------------------------------------

PREFERENCE_DESCRIBE = (
    "- If the instance has a 'PREFERENCE' field, it states an additional requirement in natural language that every "
    "solution must satisfy. List it as one more constraint named 'Preference (P)' and restate its requirement "
    "precisely, keeping every node ID and number exactly as written. Its node IDs are the IDs used in "
    "NODE_COORD_SECTION.\n"
)

PREFERENCE_INPUT = (
    "If the instance has a 'PREFERENCE' field, the input must also contain the parameters its requirement states "
    "(e.g. the node IDs, node groups, their order, or a number or limit), as named elements that are extracted from "
    "the PREFERENCE text.\n"
)

PREFERENCE_JUDGE = (
    "A 'PREFERENCE' field, if present, is part of the instance: it states an additional hard requirement in natural "
    "language. Its requirement must appear among the constraints as 'Preference (P)', with every node ID and number "
    "exactly as written, and its parameters must appear in the input; they are available in the instance through the "
    "PREFERENCE text.\n"
)

PREFERENCE_READ = (
    "  • Elements that hold the parameters of a 'PREFERENCE' field are extracted from the PREFERENCE text (parse its "
    "node IDs and numbers); they count as available in the .vrp file.\n"
)

PREFERENCE_SEARCH = (
    "- If 'Preference' is in the constraints, it is a hard constraint like all others and must hold at every step: "
    "e.g. open a new route only while any stated limit on the number of routes (vehicles) still holds; keep nodes that "
    "must be together, in a given order, adjacent, or first or last on a route arranged so that the requirement holds; "
    "and never create a forbidden adjacency or grouping.\n"
)

SOLUTION_PRINT = (
    "  • Then print the best solution on one line as `best_solution: ` followed by `json.dumps(best_solution)`: the "
    "list of routes, each a list of node IDs exactly as they appear in the .vrp file (not list indices).\n"
)

SOLUTION_PRINT_JUDGE = (
    "  • After the final cost line it must print `best_solution: ` followed by `json.dumps(best_solution)`, the list "
    "of routes with the node IDs of the .vrp file (not list indices), and import `json`.\n"
)

# --- loop caps --------------------------------------------------------------------------------------------------


def _cap(name: str, default: int) -> int:
    return int(os.environ.get(f"AFL_MAX_{name}", default))


MAX_DESCRIBE_ROUNDS = _cap("DESCRIBE_ROUNDS", 5)   # description: generate + judge rounds
MAX_FUNC_ROUNDS = _cap("FUNC_ROUNDS", 5)           # per function: generate/revise + judge rounds
MAX_OVERALL_ROUNDS = _cap("OVERALL_ROUNDS", 5)     # overall judge + revise rounds (after generation, after a repair)
MAX_RUN_REPAIRS = _cap("RUN_REPAIRS", 5)           # error analysis + revision after a failed run

STATS: Counter = Counter()   # cap hits and parse failures, written to result.json by the driver


def cap_hit(name: str) -> None:
    STATS[f"cap_{name}"] += 1


# --- tolerant parsing -------------------------------------------------------------------------------------------

_QUOTES = r'["“”„‟«»「」『』＂]'


def top_level_brackets(text: str) -> list[str]:
    """Contents of the balanced top-level [...] groups. AFL's own regex `\\[(.+?)\\]` stops at the first `]`,
    which cuts a constraint list at the first bracketed node list of a preference sentence."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start:i])
    return out


def _clean(s):
    return " ".join(s.replace("**", "").split()) if s else None


def parse_part1(text: str):
    """(problem description, constraints, specific name) from the first description answer."""
    groups = top_level_brackets(text)
    desc = groups[0].strip() if len(groups) >= 1 else None
    cons = groups[1].strip() if len(groups) >= 2 else None
    # the name is the first quoted string after the constraints (constraints may quote words themselves)
    tail = text
    if len(groups) >= 2:
        tail = text[text.find(groups[1]) + len(groups[1]):]
    m = re.search(fr"{_QUOTES}(.+?){_QUOTES}", tail, flags=re.S) or re.search(fr"{_QUOTES}(.+?){_QUOTES}", text, re.S)
    name = m.group(1).strip() if m else None
    if desc is None or cons is None or name is None:
        STATS["parse_fail_describe1"] += 1
    return _clean(desc), _clean(cons), _clean(name)


def parse_part2(text: str):
    """(input, output, objective) from the second description answer."""
    groups = top_level_brackets(text)
    vals = [g.strip() for g in groups[:3]] + [None] * (3 - min(3, len(groups)))
    if None in vals:
        STATS["parse_fail_describe2"] += 1
    return tuple(_clean(v) for v in vals)


def parse_verdict(reply: str, keys=("right1", "jud1")):
    """AFL's judges answer `right1: True/False` / `jud1: ...` (and right2/jud2). AFL reads these only from fixed
    line positions; here each key is searched on any line, markdown is ignored, and an explanation may span lines."""
    lines = [ln.strip() for ln in reply.replace("**", "").replace("`", "").splitlines() if ln.strip()]
    found = {}
    for k in keys:
        for i, ln in enumerate(lines):
            if k in ln.lower():
                found[k] = i
                break
    out = []
    for k in keys:
        if k.startswith("right"):
            i = found.get(k)
            m = re.search(fr"{k}\W*(true|false)", lines[i], re.I) if i is not None else None
            if m is None:
                STATS["parse_fail_verdict"] += 1
            out.append(bool(m) and m.group(1).lower() == "true")
        else:
            i = found.get(k)
            if i is None:
                out.append(f"❌ Missing {k}")
                continue
            later = [found[o] for o in keys if found.get(o, -1) > i]
            end = min(later) if later else len(lines)
            first = re.split(fr"{k}\W*?:", lines[i], maxsplit=1, flags=re.I)
            body = [first[1] if len(first) > 1 else lines[i]] + lines[i + 1:end]
            out.append(" ".join(s.strip() for s in body if s.strip()))
    return tuple(out)


def extract_code(reply: str):
    """The program from a reply. AFL takes the first ```python block and crashes (writes None) without one; here the
    longest fenced block wins (the agents re-emit the whole program), plain ``` / ```py fences count, and an
    unterminated fence (a reply cut at max_tokens) keeps what was written."""
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\n(.*?)```", reply, re.S | re.I)
    if not blocks:
        m = re.search(r"```(?:python3?|py)?[ \t]*\n(.*)$", reply, re.S | re.I)
        blocks = [m.group(1)] if m else []
    if not blocks:
        STATS["no_code_block"] += 1
        print("❌ No valid Python code block found in reply.")
        return None
    return max(blocks, key=len).strip()


def code_path(specific_name: str) -> str:
    """AFL writes code/<specific_name>.py into the working directory; the name comes from the LLM."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", specific_name or "solver").strip("._") or "solver"
    out_dir = os.path.join(os.getcwd(), "code")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{safe}.py")
