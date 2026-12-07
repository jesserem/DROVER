#!/bin/bash
# Test a released model with the paper's test settings (one GPU).
#
#   scripts/test.sh <model> [T_s ...]          default T_s: 5 25
#   models: tsp_50 tsp_100 tsp_500 tsp_1000 cvrp_50 cvrp_100 cvrp_200 cvrp_500 mis_200_300 mis_800_1200
#
# Environment options:
#   CKPT=<file>              checkpoint to test: a released .safetensors or a Lightning .ckpt
#                            (default $CKPT_DIR/<model>.safetensors)
#   W=<w>                    guidance weight (default 1, as in the paper)
#   P=<samples>              samples per instance (default 1; the paper's P = 4 rows use 4)
#   TEST_WEIGHTS=raw|ema     raw (default, as in the paper) or EMA weights (only in .ckpt files)
#   SPLIT=<dir>              folder with val.txt and test.txt (default: the model's dataset)
#   TEST_ONLY=1              skip the validation pass (the paper runs validated first)
#   NUM_WORKERS=<n>          dataloader workers (default 12, as in the paper runs)
# Metrics are printed at the end of each run; per-instance results are written to
# $OUT_DIR/<run>/instance_results/.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/models.sh"
NAME=${1:?usage: test.sh <model> [T_s ...]}
shift
TS_LIST=${*:-5 25}
load_model "$NAME"

D=${SPLIT:-$DATA_DIR/$DATASET}
need_file "$D/val.txt"; need_file "$D/test.txt"
CK=${CKPT:-$CKPT_DIR/$NAME.safetensors}
[ -e "$CK" ] || die "missing checkpoint $CK"
W=${W:-1}
P=${P:-1}

# One GPU, as in the paper.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ "$(visible_gpus)" -gt 1 ]; then export CUDA_VISIBLE_DEVICES=0; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:+${CUDA_VISIBLE_DEVICES%%,*}}

build_extensions
precompute 1 --validation_split "$D/val.txt" --test_split "$D/test.txt"

mode=--do_test
[ -n "${TEST_ONLY:-}" ] && mode=--do_test_only
for ts in $TS_LIST; do
  RUN=${RUN_NAME:-test_${NAME}}_ts${ts}_w${W}_p${P}
  echo "[$(date +%T)] $NAME T_s=$ts w=$W P=$P -> $OUT_DIR/$RUN"
  run_python 1 "$DROVER_ROOT/train.py" $mode --ckpt_path "$CK" --test_weights "${TEST_WEIGHTS:-raw}" \
    --training_split "$D/val.txt" --validation_split "$D/val.txt" --test_split "$D/test.txt" \
    --embedding_folder "$EMB_DIR" --storage_path "$OUT_DIR/$RUN" \
    --logger "$LOGGER" --project_name drover --wandb_logger_name "$RUN" \
    --instance_results_dir "$OUT_DIR/$RUN/instance_results" \
    --t5_model "$TEXT_ENCODER" --max_length "$MAX_LENGTH" \
    --num_workers "${NUM_WORKERS:-12}" --validation_examples 50 \
    $ARCH $TEST --inference_diffusion_steps "$ts" --guidance "$W" --parallel_sampling "$P"
done
