"""The FOARL prompt set: PCond training lines SFT never saw.

LLMCoSolver runs FOARL on "an additional set with at most 3,200 instances" (paper Sec. 5). We take n lines per
source from its train.txt after the lines convert.py read (manifest bytes_read), sampled with a fixed seed from
the next `pool` lines, so SFT (which used a prefix of the converted samples) never saw them. A JSON manifest
with the source line numbers is written next to the output.

  python make_rl_set.py --data $LLMCO_DIR/data/tsp50,$LLMCO_DIR/data/tsp100 --n 1600 --out $LLMCO_DIR/data/rl/rl_tsp.txt
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import random
import re


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="convert.py output dirs, comma-separated")
    p.add_argument("--n", type=int, default=1600, help="lines per source")
    p.add_argument("--pool", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lines, sources = [], []
    for d in a.data.split(","):
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        assert m["n_samples"] == m["max_lines"], f"{d}: some read lines were not converted; line numbers unknown"
        with open(m["src"], "rb") as f:
            f.seek(m["bytes_read"] - 1)
            assert f.read(1) == b"\n", f"{d}: bytes_read is not at a line boundary"
            pool = [ln.decode().rstrip("\n") for ln in itertools.islice(f, a.pool)]
        pick = sorted(random.Random(a.seed).sample(range(len(pool)), a.n))
        lines += [pool[k] for k in pick]
        types = collections.Counter(re.search(r" CondType (\d+)", pool[k]).group(1) for k in pick)
        sources.append({"src": m["src"], "first_line": m["max_lines"], "pool": len(pool),
                        "line_numbers": [m["max_lines"] + k for k in pick],
                        "cond_types": dict(sorted(types.items(), key=lambda kv: int(kv[0])))})
        print(f"{m['src']}: {a.n} of lines {m['max_lines']}..{m['max_lines'] + len(pool) - 1}; "
              f"CondTypes {sources[-1]['cond_types']}")
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w") as f:
        json.dump({"args": vars(a), "sources": sources}, f)
    print(f"wrote {len(lines)} lines to {a.out}")


if __name__ == "__main__":
    main()
