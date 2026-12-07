#!/bin/bash
# Train one of the released models with the settings of the paper run.
#
#   scripts/train.sh <model> [extra train.py options]
#   models: tsp_50 tsp_100 tsp_500 tsp_1000 cvrp_50 cvrp_100 cvrp_200 cvrp_500 mis_200_300 mis_800_1200
#
# The larger models start from the run of the next smaller size (INIT in models.sh: the raw or EMA
# weights of that run's checkpoint at a given epoch). Set INIT_FROM to the starting checkpoint:
#   INIT_FROM=<your run>/checkpoints/<...>.ckpt         Lightning checkpoint of your own parent run
#                                                       (holds raw and EMA weights, as in the paper)
#   INIT_FROM=$CKPT_DIR/<parent>.safetensors INIT_WEIGHTS=raw
#                                                       released parent (raw weights only)
# INIT_WEIGHTS=raw|ema overrides the weights taken from the checkpoint.
# The run uses $NGPU GPUs with the per-GPU batch of the paper run; with another number of GPUs
# the effective batch changes (set ALLOW_GPU_MISMATCH=1 to run anyway).
# After training, the best checkpoint is tested at the validation settings (T_s 6, w 1); use
# test.sh for the paper's test settings.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/models.sh"
NAME=${1:?usage: train.sh <model> [extra options]}
shift
load_model "$NAME"

D=$DATA_DIR/$DATASET
for s in train val test; do need_file "$D/$s.txt"; done

have=$(visible_gpus)
if [ "$have" -ne "$NGPU" ] && [ -z "${ALLOW_GPU_MISMATCH:-}" ]; then
  die "$NAME was trained on $NGPU GPUs, $have visible (set ALLOW_GPU_MISMATCH=1 to continue)"
fi
n=$have; [ "$n" -ge 1 ] || die "no GPU visible"

init_opts=()
if [ -n "$INIT" ]; then
  read -r parent weights epoch <<< "$INIT"
  [ -n "${INIT_FROM:-}" ] || die "the paper's $NAME run started from the $weights weights of the $parent run at
  epoch $epoch. Set INIT_FROM to the .ckpt of your $parent run, or INIT_FROM=$CKPT_DIR/$parent.safetensors
  INIT_WEIGHTS=raw to start from the released $parent (raw weights only)."
  [ -e "$INIT_FROM" ] || die "missing $INIT_FROM"
  weights=${INIT_WEIGHTS:-$weights}
  case $weights in raw|ema) ;; *) die "INIT_WEIGHTS must be raw or ema" ;; esac
  if [ "$weights" = ema ] && [[ "$INIT_FROM" == *.safetensors ]]; then
    die "released checkpoints hold the raw weights only: set INIT_WEIGHTS=raw (or use a .ckpt)"
  fi
  init_opts=(--ckpt_path "$INIT_FROM" --resume_weight_only)
  [ "$weights" = ema ] && init_opts+=(--ema_ckpt_start)
fi

build_extensions
echo "[$(date +%T)] precomputing embeddings for $D"
precompute "$n" --training_split "$D/train.txt" --validation_split "$D/val.txt" --test_split "$D/test.txt"

RUN=${RUN_NAME:-train_$NAME}
echo "[$(date +%T)] training $NAME on $n GPU(s) -> $OUT_DIR/$RUN"
run_python "$n" "$DROVER_ROOT/train.py" --do_train --do_test \
  --training_split "$D/train.txt" --validation_split "$D/val.txt" --test_split "$D/test.txt" \
  --embedding_folder "$EMB_DIR" --storage_path "$OUT_DIR/$RUN" \
  --logger "$LOGGER" --project_name drover --wandb_logger_name "$RUN" \
  --instance_results_dir "$OUT_DIR/$RUN/instance_results" \
  --t5_model "$TEXT_ENCODER" --max_length "$MAX_LENGTH" \
  $ARCH $COMMON_TRAIN $TRAIN "${init_opts[@]}" "$@"
