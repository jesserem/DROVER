#!/bin/bash
#SBATCH --job-name=llmcos_rl
#SBATCH --partition=gpu_h100
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=llmco_%x_%j.out
# FOARL with the penalized-gap reward (train_rl.py) from an SFT run, DDP over the job's GPUs (8 prompts x 8 samples
# per step either way). One run directory per NAME; resubmitting the same NAME resumes from its latest checkpoint.
#   sbatch -J tsp_mix_rl  --export=ALL,PROBLEM=tsp_mix  rl.slurm       from runs/tsp_mix/final, data/rl/rl_tsp.txt
#   sbatch -J cvrp_mix_rl --export=ALL,PROBLEM=cvrp_mix rl.slurm
# SFT=<run name> overrides the SFT run, EXTRA="..." adds train_rl.py arguments. A twin of the same name submitted
# to another partition is cancelled when this one starts.
set -euo pipefail
source "${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-.}}/llm_baselines/llmco/slurm/common.sh"
scancel --state=PENDING --name "$SLURM_JOB_NAME" || true
P=${PROBLEM:?set PROBLEM to tsp_mix or cvrp_mix}
K=${P%_mix}
NAME=${NAME:-${SLURM_JOB_NAME}}
SFT_DIR=$BASE/runs/${SFT:-$P}/final
PROMPTS=$BASE/data/rl/rl_$K.txt
GPUS=${SLURM_GPUS_ON_NODE:-1}
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
# Validation decodes next to the RL buffers (merged-weight copy, reference adapter): batch 64 ran out of memory
# on 40 GB A100s (at step 100).
if (( GPU_MB > 60000 )); then MB=${MB:-2}; GC=${GC:-0}; VB=${VB:-32}; else MB=${MB:-1}; GC=${GC:-1}; VB=${VB:-16}; fi
echo "GPU memory ${GPU_MB} MiB x ${GPUS}: ${KIND[$K]} from $SFT_DIR on $PROMPTS; micro_batch $MB grad_ckpt $GC val_batch $VB"
ARGS=(train_rl.py --problem "${KIND[$K]}" --prompts "$PROMPTS" --sft "$SFT_DIR" --out "$BASE/runs/$NAME"
      --model_dir "$MODEL_DIR" --micro_batch "$MB" --grad_ckpt "$GC" --val_file "${MIXVAL[$K]}" --val_batch "$VB"
      --resume auto
      --wandb_project "$WANDB_PROJECT" --run_name "$NAME" ${EXTRA:-})
if (( GPUS > 1 )); then
  run python -m torch.distributed.run --standalone --nproc_per_node "$GPUS" "${ARGS[@]}"
else
  run python "${ARGS[@]}"
fi
