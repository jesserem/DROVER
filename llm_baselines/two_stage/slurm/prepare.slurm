#!/bin/bash
# Make a run directory (llm_baselines.two_stage.data) on a CPU node: the full test split reads about 2 GB of PCond
# lines and writes 13K instance directories. Submit from the repository root:
#   sbatch --export=ALL,OUT=<run dir>,SETS=tsp+cvrp+mis,RUNS=10+drover,MAIN=10 llm_baselines/two_stage/slurm/prepare.slurm
# Settings: SETS and RUNS (joined by +), MAIN, SPLIT (test), PER_TYPE (0 = every line), SEED (0), PY (standard
# library), DATA_DIR (the datasets).
# slurm/launch_full.sh can submit this job and make the generation jobs wait for it (PREP=1). meta/ (the labels)
# is left unreadable until scoring: chmod 700 <run dir>/meta once every run has finished.
#SBATCH --job-name=two-stage-prep
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=two_stage_prepare_%j.out

set -euo pipefail
OUT=${OUT:?set OUT to the run directory to make}
test ! -e "$OUT/instances.jsonl" || { echo "$OUT is already prepared"; exit 1; }
DROVER_ROOT=${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -d "$DROVER_ROOT/llm_baselines/two_stage" || { echo "set DROVER_ROOT to the repository root"; exit 1; }
PY=${PY:-python}
cd "$DROVER_ROOT"
PYTHONPATH=$DROVER_ROOT $PY -P -m llm_baselines.two_stage.data --out "$OUT" --sets "${SETS//+/,}" --runs "${RUNS//+/,}" \
    ${MAIN:+--main $MAIN} --split "${SPLIT:-test}" --per_type "${PER_TYPE:-0}" --seed "${SEED:-0}" --lock_meta
