#!/bin/bash
#SBATCH --job-name=llmcos_eval
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=llmco_%x_%j.out
# Greedy single-answer evaluation (evaluate.py) of a trained run on a PCond test file.
#   sbatch --export=ALL,PROBLEM=tsp,NAME=tsp50,TEST=tsp eval.slurm
#   sbatch --export=ALL,PROBLEM=tsp,NAME=tsp50,TEST=tsp_zeroshot eval.slurm
#   BEST_OF=8 for LLMCoSolver's best-of-N (selection by objective only)
# A twin of the same name on another partition is cancelled when this one starts. Batch size: BS_H100 / BS_A100
# per GPU type, else BS, else 64 (H100) / 32 (40 GB A100). EXTRA adds evaluate.py arguments; TAG_SUFFIX names
# the output folder of a partial run, e.g.
#   sbatch -t 6:00:00 --export=ALL,PROBLEM=tsp,NAME=tsp_mix,TEST=tsp500,BS_H100=16,BS_A100=4,TAG_SUFFIX=_smoke16,EXTRA="--per_type 16 --latency_n 0" eval.slurm
set -euo pipefail
source "${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-.}}/llm_baselines/llmco/slurm/common.sh"
scancel --state=PENDING --name "$SLURM_JOB_NAME" || true
P=${PROBLEM:?set PROBLEM}; NAME=${NAME:?set NAME (the training run)}; TEST=${TEST:-$P}
ADAPTER=${ADAPTER:-$BASE/runs/$NAME/final}
TAG=$TEST${TAG_SUFFIX:-}
if [ "${BEST_OF:-1}" -gt 1 ]; then TAG=${TEST}_bo${BEST_OF}; fi
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if (( GPU_MB < 60000 )); then BS=${BS_A100:-${BS:-32}}; else BS=${BS_H100:-${BS:-}}; fi
echo "GPU memory ${GPU_MB} MiB, batch ${BS:-default} ${EXTRA:-}: $NAME on ${TEST_TXT[$TEST]} -> $BASE/eval/$NAME/$TAG"
run python evaluate.py --problem "$P" --test_file "${TEST_TXT[$TEST]}" --adapter "$ADAPTER" --model_dir "$MODEL_DIR" \
  --out_dir "$BASE/eval/$NAME/$TAG" --best_of "${BEST_OF:-1}" ${BS:+--batch_size $BS} ${EXTRA:-} \
  --wandb_project "$WANDB_PROJECT" --run_name "eval_${NAME}_${TAG}"
