#!/bin/bash
# Zero-shot condition types (Table 2: TSP; App. F.4: CVRP, MIS): test a released model on the
# zero-shot set of its size over a grid of guidance weights w and sampling steps T_s (one GPU).
#
#   scripts/zero_shot.sh <model>     models: tsp_50 tsp_100 cvrp_50 cvrp_100 mis_200_300 mis_800_1200
#
# Environment options:
#   W_GRID="0.5 0.6 ..."   default 0.5 to 1.5 in steps of 0.1 (App. F.4 reports, per condition
#                          type and T_s, the w with the lowest Gap)
#   TS_LIST="5 25"         default 5 25
#   CKPT, NUM_WORKERS      as in test.sh
# Per-instance results (with the condition type of every instance) go to
# $OUT_DIR/zs_<model>_ts<T_s>_w<w>/instance_results/.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/models.sh"
NAME=${1:?usage: zero_shot.sh <model>}
load_model "$NAME"
[ -n "$ZERO_SHOT" ] || die "no zero-shot set for $NAME"
F=$DATA_DIR/$ZERO_SHOT/test.txt
need_file "$F"
CK=${CKPT:-$CKPT_DIR/$NAME.safetensors}
[ -e "$CK" ] || die "missing checkpoint $CK"
W_GRID=${W_GRID:-0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5}
TS_LIST=${TS_LIST:-5 25}

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ "$(visible_gpus)" -gt 1 ]; then export CUDA_VISIBLE_DEVICES=0; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:+${CUDA_VISIBLE_DEVICES%%,*}}

build_extensions
precompute 1 --test_split "$F"

for ts in $TS_LIST; do
  for w in $W_GRID; do
    RUN=zs_${NAME}_ts${ts}_w${w}
    echo "[$(date +%T)] $NAME T_s=$ts w=$w -> $OUT_DIR/$RUN"
    # The CVRP/MIS zero-shot runs of the paper used eval batch 32 for every model.
    run_python 1 "$DROVER_ROOT/train.py" --do_test_only --ckpt_path "$CK" \
      --training_split "$F" --validation_split "$F" --test_split "$F" \
      --embedding_folder "$EMB_DIR" --storage_path "$OUT_DIR/$RUN" \
      --logger "$LOGGER" --project_name drover --wandb_logger_name "$RUN" \
      --instance_results_dir "$OUT_DIR/$RUN/instance_results" \
      --t5_model "$TEXT_ENCODER" --max_length "$MAX_LENGTH" --num_workers "${NUM_WORKERS:-6}" \
      $ARCH $TEST --eval_batch_size 32 --inference_diffusion_steps "$ts" --guidance "$w" --parallel_sampling 1
  done
done
