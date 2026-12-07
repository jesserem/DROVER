#!/bin/bash
# Stage 2 of the LLM two-stage baseline: run every final program with the official budgets on dedicated cores
# (execute.py), then score with DROVER's evaluator (score.py) unless meta/ is locked.
# Example for a SLURM cluster: adapt the partition to yours. Submit from the repository root:
#   sbatch --export=ALL,OUT=<run dir> llm_baselines/two_stage/slurm/execute.slurm
# Settings: SETS (a subset, joined by +), EXEC_ARGS (more execute.py flags, words joined by +), PY (the harness's
# Python: standard library), SCORE_PY (the Python command that scores: drover importable, e.g.
# "apptainer exec drover.sif python"). The programs run with TWO_STAGE_PY_ROUTING / TWO_STAGE_PY_MIS, LKH_BIN and
# GRB_LICENSE_FILE. Resubmitting resumes.
# CPU time: per instance natural + DROVER budget (+ natural again for a repaired program), e.g. CVRP-50 about 5 s,
# CVRP-500 about 90 s, MIS up to 30 / 60 s on 4 cores.
#SBATCH --job-name=two-stage-exec
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --output=two_stage_execute_%j.out

set -euo pipefail
OUT=${OUT:?set OUT to a run directory made by llm_baselines.two_stage.data}
DROVER_ROOT=${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -d "$DROVER_ROOT/llm_baselines/two_stage" || { echo "set DROVER_ROOT to the repository root"; exit 1; }
PY=${PY:-python}
SCORE_PY=${SCORE_PY:-$PY}
cd "$DROVER_ROOT"
export PYTHONPATH=$DROVER_ROOT
echo "out: $OUT  cores: $(nproc)  host: $(hostname)"
rc=0
$PY -P -m llm_baselines.two_stage.execute --out "$OUT" ${SETS:+--sets ${SETS//+/,}} \
    ${EXEC_ARGS:+${EXEC_ARGS//+/ }} || rc=$?
if [ -r "$OUT/meta" ]; then
    $SCORE_PY -P -m llm_baselines.two_stage.score --out "$OUT" | tail -60
else
    echo "meta/ is locked (data.py --lock_meta): score once by hand after every run, with chmod 700 $OUT/meta first"
fi
exit $rc
