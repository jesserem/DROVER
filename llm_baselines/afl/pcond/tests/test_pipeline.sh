#!/bin/bash
# End-to-end plumbing test without a GPU: select one instance per TSP / CVRP / zero-shot type, run AFL against the
# fake LLM server, and score. Every instance must end "ok" after one repair, and the scorer must read each route.
#   [PROBLEMS=cvrp_zs,cvrp_zs100] [PY=python] [AFL_PY=python] bash llm_baselines/afl/pcond/tests/test_pipeline.sh [out dir]
# Needs upstream AFL (llm_baselines/afl/setup.sh, or AFL_UPSTREAM), the datasets under $DATA_DIR, and a Python
# where the drover package imports (PY, for selection and scoring; AFL_PY runs the AFL driver, standard library only).
set -euo pipefail
AFL=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-$(mktemp -d)}
PY=${PY:-python}
AFL_PY=${AFL_PY:-$PY}
PORT=${PORT:-18$((RANDOM % 900 + 100))}
export PYTHONPATH=$AFL   # python -P: the cwd is not on sys.path

cd "$AFL"
$PY -P -m pcond.data --out "$OUT" --per_type 1 --problems "${PROBLEMS:-tsp,cvrp,tsp_zs}"
$PY "$AFL/pcond/tests/fake_llm_server.py" "$PORT" &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
sleep 3
AFL_LLM_BASE_URL=http://127.0.0.1:$PORT/v1 PYTHONNOUSERSITE=1 $AFL_PY -P -m pcond.run --out "$OUT" --workers 8 \
    --iterations 50,100 --run_timeout 30 --final_timeout 30
$PY -P -m pcond.score --out "$OUT" --iterations 50,100 | tail -8
$PY - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
res = [json.load(open(os.path.join(out, "work", d, "result.json"))) for d in sorted(os.listdir(os.path.join(out, "work")))]
st = [r["status"] for r in res]
assert all(s == "ok" for s in st), st
assert all(r["repairs"] == 1 for r in res), [r["repairs"] for r in res]
assert all("[as stated]" in r["description"]["constraints"] for r in res), "constraint list cut at a nested ]"
assert all(r["description"]["specific_name"] == "PCOND-VRP" for r in res)
print(f"PASS: {len(res)} instances ok, one repair each, nested brackets kept")
EOF
