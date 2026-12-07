#!/bin/bash
# End-to-end tests without a GPU, on 1 line per type of TSP-50, CVRP-50 and MIS (val split; SETS and SPLIT override,
# e.g. SETS=cvrp_zs,mis_zs SPLIT=test for the zero-shot sets):
# 1. label programs (tests/label_programs.py): every instance must score SR 1 with gap 0 (id mapping, validator,
#    scorer);
# 2. the fake LLM server (tests/fake_llm_server.py): every instance must end with a validated program after one
#    repair (or a resample), its first program must fail validation, and the runs must be scored.
#   bash llm_baselines/two_stage/tests/test_pipeline.sh [scratch dir]
# PY runs the harness (standard library); SCORE_PY scores (drover importable). Test 2 runs the base programs, so it
# needs LKH (LKH_BIN), numpy and ortools (TWO_STAGE_PY_ROUTING), gurobipy and a Gurobi licence (TWO_STAGE_PY_MIS,
# GRB_LICENSE_FILE); see the README.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
DIR=${1:-$(mktemp -d)}
PY=${PY:-python}
SCORE="${SCORE_PY:-$PY} -P -m llm_baselines.two_stage.score"
PORT=${PORT:-18$((RANDOM % 900 + 100))}
export PYTHONPATH=$ROOT   # python -P: the cwd is not on sys.path
SETS=${SETS:-tsp,cvrp,mis}
SPLIT=${SPLIT:-val}

echo "== 1. label programs"
rm -rf "$DIR/labels"
$PY -P -m llm_baselines.two_stage.data --out "$DIR/labels" --sets $SETS --split $SPLIT --per_type 1 | cut -c1-120
$PY -P -m llm_baselines.two_stage.tests.label_programs "$DIR/labels"
$PY -P -m llm_baselines.two_stage.execute --out "$DIR/labels" --labels natural,drover --gurobi_probe 0 | tail -1
$SCORE --out "$DIR/labels" > "$DIR/labels/score.log"
$PY - "$DIR/labels" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/scores.csv")))
bad = [(r["uid"], r["run"], r["run_status"], r["success"], r["gap"]) for r in rows
       if r["run"] != "first" and (r["success"] != "1" or abs(float(r["gap"] or 99)) > 1e-6)]
assert rows and not bad, bad[:10]
print(f"PASS: {len(rows)} label runs score SR 1, gap 0")
EOF

echo "== 2. fake LLM"
rm -rf "$DIR/fake"
$PY -P -m llm_baselines.two_stage.data --out "$DIR/fake" --sets $SETS --split $SPLIT --per_type 1 --runs 10,drover > /dev/null
$PY "$ROOT/llm_baselines/two_stage/tests/fake_llm_server.py" "$PORT" &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
sleep 2
# two generation jobs share the run, as on several GPU partitions: each instance must be generated exactly once
for job in 901 902; do
    SLURM_JOB_ID=$job $PY -P -m llm_baselines.two_stage.generate --out "$DIR/fake" --base_url "http://127.0.0.1:$PORT/v1" \
        --model fake --workers 8 --cores 4 > "$DIR/fake/gen_$job.log" &
done
wait %2 %3
tail -n 1 "$DIR/fake/gen_901.log" "$DIR/fake/gen_902.log"
$PY -P -m llm_baselines.two_stage.execute --out "$DIR/fake" | tail -1
$SCORE --out "$DIR/fake" > "$DIR/fake/score.log"
$PY - "$DIR/fake" <<'EOF'
import csv, glob, json, os, sys
out = sys.argv[1]
gens = [json.load(open(p)) for p in glob.glob(out + "/work/*/gen.json")]
n = sum(1 for _ in open(out + "/instances.jsonl"))
assert len(gens) == n, (len(gens), n)
done = [u for f in ("gen_901", "gen_902") for u in json.load(open(f"{out}/timing/{f}.json"))["instances"]]
assert sorted(done) == sorted(g["uid"] for g in gens), "an instance was generated twice, or not at all"
print(f"claims: job 901 took {len(json.load(open(out + '/timing/gen_901.json'))['instances'])}, "
      f"job 902 took {len(json.load(open(out + '/timing/gen_902.json'))['instances'])} of {n}")
final = [g["rounds"][g["final_round"]]["status"] for g in gens if g["final_round"] is not None]
assert sum(s == "ok" for s in final) >= 0.8 * n, final
without_code = 0
for g in gens:  # the first program is the broken one; all three replies of an instance lack code 1 time in 125
    with_code = [r for r in g["rounds"] if r["status"] != "no_code"]
    without_code += not with_code
    assert not with_code or with_code[0]["status"] == "no_output", g["rounds"]
assert without_code <= max(1, 0.1 * n), without_code
rows = list(csv.DictReader(open(out + "/scores.csv")))
nat = [r for r in rows if r["run"] == "10s"]
first = [r for r in rows if r["run"] == "first"]
by_uid = {g["uid"]: g for g in gens}
for r in nat:  # the 10 s run agrees with the final program's validation (same budget)
    g = by_uid[r["uid"]]
    want = "no_program" if g["final_round"] is None else g["rounds"][g["final_round"]]["status"]
    assert r["run_status"] == want, (r["uid"], r["run_status"], want)
assert all(r["run_status"] in ("no_output", "no_program") for r in first), [r["run_status"] for r in first]
print(f"PASS: {n} instances, {sum(s == 'ok' for s in final)} validated after repair; 10 s SR (base program, "
      f"preference ignored) = {sum(int(r['success']) for r in nat) / len(nat):.2f}")
EOF
