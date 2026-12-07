#!/bin/bash
#SBATCH --job-name=llmcos_train
#SBATCH --partition=gpu_h100
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=2-00:00:00
#SBATCH --output=llmco_%x_%j.out
# LLMCoSolver SFT on PCond (train_sft.py), DDP over the job's GPUs (global batch 16 either way). One run
# directory per NAME; resubmitting the same NAME resumes from its latest checkpoint and the same wandb run.
#   sbatch -J tsp_mix  --export=ALL,PROBLEM=tsp_mix  train.slurm      option B: TSP-50 + TSP-100, 250k + 250k
#   sbatch -J cvrp_mix --export=ALL,PROBLEM=cvrp_mix train.slurm      option B: CVRP-50 + CVRP-100 (ids <= 500)
#   sbatch -J mis      --export=ALL,PROBLEM=mis,MAX_SAMPLES=40000 train.slurm
#   PROBLEM=tsp / cvrp: the 50-node sets alone (500k).  -p gpu_a100 runs the same on A100s.
# Per-GPU settings (torch.compile on; train_sft.py's memory probe turns checkpointing on if a micro-batch
# would not fit):
#   H100 (94 GB): 50-node micro-batch 4 without checkpointing (TSP 30.6k tok/s per GPU, measured);
#                 mixed 50+100 micro-batch 2 without checkpointing (CVRP-100 is 5.5k tokens; not measured);
#                 MIS micro-batch 1 with checkpointing (11.7k tok/s).
#   A100 (40 GB): checkpointing on (Gemma-4-E2B keeps ~5 MB activations/token); micro-batch 8 (50-node),
#                 4 (mixed), 1 (MIS).
# H100s finish a run 2-3x faster than A100s.
set -euo pipefail
source "${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-.}}/llm_baselines/llmco/slurm/common.sh"
P=${PROBLEM:?set PROBLEM to tsp_mix, cvrp_mix, tsp, cvrp or mis}
NAME=${NAME:-${SLURM_JOB_NAME}}
GPUS=${SLURM_GPUS_ON_NODE:-1}
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BIG=$(( GPU_MB > 60000 ? 1 : 0 ))
case $P in
  tsp_mix|cvrp_mix)
        K=${P%_mix}; SPEC=${MIX[$K]}; VAL=${MIXVAL[$K]}
        if (( BIG )); then MB=${MB:-2}; GC=${GC:-0}; else MB=${MB:-4}; GC=${GC:-1}; fi; VPT=${VPT:-8} ;;
  tsp|cvrp)
        K=$P; SPEC=${DATA[$K]}; VAL=${VAL_TXT[$K]}
        if (( BIG )); then MB=${MB:-4}; GC=${GC:-0}; else MB=${MB:-8}; GC=${GC:-1}; fi; VPT=${VPT:-12} ;;
  mis)  K=mis; SPEC=${DATA[mis]}; VAL=${VAL_TXT[mis]}; MB=${MB:-1}; GC=${GC:-1}; VPT=${VPT:-4}
        MAX_SAMPLES=${MAX_SAMPLES:-40000} ;;
  *)    echo "unknown PROBLEM $P"; exit 1 ;;
esac
COMPILE=${COMPILE:-1}
MB=$(( MB * GPUS > 16 ? 16 / GPUS : MB ))
echo "GPU memory ${GPU_MB} MiB x ${GPUS}: problem ${KIND[$K]} data ${SPEC}; micro_batch $MB grad_ckpt $GC compile $COMPILE"
ARGS=(train_sft.py --problem "${KIND[$K]}" --data "$SPEC" --out "$BASE/runs/$NAME" --model_dir "$MODEL_DIR"
      --micro_batch "$MB" --grad_ckpt "$GC" --compile "$COMPILE" --val_file "$VAL" --val_per_type "$VPT"
      --resume auto --wandb_project "$WANDB_PROJECT" --run_name "$NAME" ${MAX_SAMPLES:+--max_samples $MAX_SAMPLES}
      ${EXTRA:-})
if (( GPUS > 1 )); then
  run python -m torch.distributed.run --standalone --nproc_per_node "$GPUS" "${ARGS[@]}"
else
  run python "${ARGS[@]}"
fi
