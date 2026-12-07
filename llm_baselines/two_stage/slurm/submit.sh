#!/bin/bash
# Submit both stages for a run directory made by llm_baselines.two_stage.data: generation (GPU), then execution and
# scoring (CPU) once it has finished. Run from the repository root:
#   bash llm_baselines/two_stage/slurm/submit.sh <run dir> [generation time] [execution time] [execution cores]
# Passes WORKERS, MAX_MODEL_LEN, SETS (joined by +), SPEC, GEN_ARGS and EXEC_ARGS on to the jobs if they are set
# (the jobs also see the rest of the environment: VLLM_IMG, MODEL, PY, SCORE_PY, LKH_BIN, ...).
set -euo pipefail
OUT=${1:?usage: submit.sh <run dir> [generation time] [execution time] [execution cores]}
HERE=$(cd "$(dirname "$0")" && pwd)
test -f "$OUT/instances.jsonl" || { echo "no instances.jsonl in $OUT"; exit 1; }
EXP="ALL,OUT=$OUT"   # sbatch --export splits on commas: no value may contain one
for v in WORKERS MAX_MODEL_LEN SETS SPEC GEN_ARGS EXEC_ARGS; do
    [ -n "${!v:-}" ] && EXP="$EXP,$v=${!v}"
done
gen=$(sbatch --parsable --time="${2:-02:00:00}" --export="$EXP" "$HERE/generate.slurm")
exe=$(sbatch --parsable --time="${3:-02:00:00}" --cpus-per-task="${4:-64}" --dependency=afterok:"$gen" \
      --export="$EXP" "$HERE/execute.slurm")
echo "generation $gen, then execution $exe"
