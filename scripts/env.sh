# Shared settings for the scripts in this folder (sourced, not run).
#
# Override any of these with environment variables:
#   DATA_DIR   datasets, laid out as on Hugging Face (pcond_tsp/tsp50/train.txt, ...), unzipped
#   EMB_DIR    precomputed command embeddings (written by precompute.sh; large for training sets)
#   CKPT_DIR   released checkpoints (tsp_50.safetensors, cvrp_50.safetensors, ...)
#   OUT_DIR    logs, checkpoints and per-instance results of new runs
#   PYTHON     the Python command, e.g. PYTHON="apptainer exec --nv drover.sif python"
#   LOGGER     wandb (default; WANDB_MODE=offline works without an account) or csv
# Inside a SLURM allocation, multi-GPU runs are started with srun (one task per GPU);
# outside SLURM, Lightning starts one process per visible GPU itself.

DROVER_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=${DATA_DIR:-$DROVER_ROOT/data}
EMB_DIR=${EMB_DIR:-$DROVER_ROOT/embeddings}
CKPT_DIR=${CKPT_DIR:-$DROVER_ROOT/checkpoints}
OUT_DIR=${OUT_DIR:-$DROVER_ROOT/runs}
PYTHON=${PYTHON:-python}
LOGGER=${LOGGER:-wandb}
TEXT_ENCODER=google/gemma-4-E2B-it
MAX_LENGTH=256

export TOKENIZERS_PARALLELISM=false
export PYTORCH_MULTIPROCESSING_SHARING_STRATEGY=${PYTORCH_MULTIPROCESSING_SHARING_STRATEGY:-file_system}

die() { echo "error: $*" >&2; exit 1; }

visible_gpus() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .
  else
    nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0
  fi
}

# run_python <n_processes> <script> [args...]
run_python() {
  local n=$1; shift
  if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${DROVER_NO_SRUN:-}" ]; then
    srun --ntasks="$n" --ntasks-per-node="$n" $PYTHON "$@"
  elif [ "$n" -gt 1 ] && [[ "$1" == *precompute_embeddings.py ]]; then
    $PYTHON -m torch.distributed.run --standalone --nproc_per_node="$n" "$@"
  else
    $PYTHON "$@"
  fi
}

# Build the Cython merge modules once (the C++ projectors are compiled on first use).
build_extensions() {
  local d
  for d in "$DROVER_ROOT"/drover/decoding/cython_merge "$DROVER_ROOT"/drover/decoding/cython_merge_cvrp; do
    if ! ls "$d"/*.so >/dev/null 2>&1; then
      (cd "$d" && $PYTHON setup.py build_ext --inplace >/dev/null) || die "building $d failed"
    fi
  done
}

# precompute <n_gpus> [--training_split f] [--validation_split f] [--test_split f]
# Embeds every command of the given files with the frozen text encoder. Finished caches are
# skipped, so calling this before every run is cheap.
precompute() {
  local n=$1; shift
  run_python "$n" "$DROVER_ROOT/precompute_embeddings.py" --t5_model "$TEXT_ENCODER" \
    --max_length "$MAX_LENGTH" --batch_size 512 --rows_per_shard 2048 \
    --embedding_folder "$EMB_DIR" --storage_path "$OUT_DIR/precompute" "$@"
}

need_file() { [ -s "$1" ] || die "missing $1 (download the data first, see README)"; }
