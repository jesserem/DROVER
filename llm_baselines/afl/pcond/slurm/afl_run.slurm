#!/bin/bash
# AFL on PCond instances with a local Gemma-4-26B-A4B-it (FP8, MoE; MODEL/DRAFTER override) on one GPU (H100 here).
# Example for a SLURM cluster with Apptainer: adapt the partition, the output path and APPTAINER_BIND to yours.
# 0. Once: bash llm_baselines/afl/setup.sh (upstream AFL, patched) and the vLLM image (see llm_baselines/afl/README.md).
# 1. Select instances (CPU):
#      cd llm_baselines/afl && PYTHONPATH=$PWD python -P -m pcond.data --out <run dir> --per_type 0 --problems tsp,cvrp
# 2. sbatch --export=ALL,OUT=<run dir> llm_baselines/afl/pcond/slurm/afl_run.slurm
#    It starts vLLM, runs every instance without a result.json (so a resubmission resumes), stops the server and
#    scores. Set WORKERS (parallel instances; ~128 for sizes <= 200, the MoE has the KV room), MAX_MODEL_LEN (65536
#    for sizes 500/1000), RUN_ARGS (extra pcond.run flags, e.g. --shard i/k) and SPEC (mtp | ngram | none;
#    speculative decoding, default mtp).
#    VLLM_IMG: the vLLM image; SCORE_PY: the Python command that scores (needs numpy, scipy and the drover package
#    with its Cython extension built), e.g. SCORE_PY="apptainer exec drover.sif python".
#
#SBATCH --job-name=afl-pcond
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=afl_run_%j.out

set -euo pipefail
OUT=${OUT:?set OUT to a run directory made by pcond.data}
WORKERS=${WORKERS:-16}
# context length: 40960 fits sizes <= 200; TSP-1000 prompts reach ~36K tokens (+12K reply), so use 65536 for 500/1000
MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}
# the repository root: sbatch runs a copy of this script, so set DROVER_ROOT when submitting from elsewhere
DROVER_ROOT=${DROVER_ROOT:-$(pwd)}
AFL=$DROVER_ROOT/llm_baselines/afl
test -d "$AFL/pcond" || { echo "set DROVER_ROOT to the repository root (or submit from it)"; exit 1; }
IMG=${VLLM_IMG:?set VLLM_IMG to the vLLM image (vllm/vllm-openai:v0.31.0-cu129, see the README)}
SCORE_PY=${SCORE_PY:-python}
# The reported baseline uses Gemma-4-26B-A4B-it, RedHatAI's FP8-dynamic checkpoint (snapshot
# ed35d7abe5d940da41b4ff06eb482feb0be8cb44). MODEL: a Hugging Face id or a local snapshot directory.
MODEL=${MODEL:-RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic}
if [[ $MODEL == */models--*/snapshots/* ]]; then
    SERVED=${SERVED:-$(basename "$(dirname "$(dirname "$MODEL")")" | sed "s/^models--//; s/--/\//")}
else
    SERVED=${SERVED:-$MODEL}
fi
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
CACHE=${VLLM_CACHE:-$HOME/.cache/drover_vllm}   # vLLM's compile caches
mkdir -p "$CACHE"

# --no-mount hostfs: the host mounts would otherwise hide parts of the image (e.g. its /opt); bind the repository,
# the run directory and the model cache with APPTAINER_BIND.
# PYTHONNOUSERSITE=1: ~/.local/lib/python3.12 (an old typing_extensions) would shadow the image's packages.
# vllm_shim/torchcodec: the image's torchcodec 0.17.0 is a CUDA-13 build in a CUDA-12.9 image; loading it raises an
# OSError that vLLM's optional audio import does not catch. The shim raises ImportError, which it does.
SHIM=$DROVER_ROOT/llm_baselines/common/vllm_shim
ENVS="HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1},VLLM_CACHE_ROOT=$CACHE/vllm,XDG_CACHE_HOME=$CACHE/xdg,TRITON_CACHE_DIR=$CACHE/triton"
ENVS="$ENVS,PYTHONNOUSERSITE=1,PYTHONPATH=$SHIM:$AFL"
ENVS="$ENVS,AFL_LLM_BASE_URL=http://127.0.0.1:$PORT/v1,AFL_LLM_MODEL=$SERVED"
IN_VLLM="apptainer exec --nv --no-mount hostfs --env $ENVS $IMG"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "out: $OUT  workers: $WORKERS  max_model_len: $MAX_MODEL_LEN  port: $PORT  model: $MODEL  run args: ${RUN_ARGS:-}"
# Speculative decoding (lossless: vLLM's rejection sampler keeps the target model's output distribution, with the
# same temperature / top-k / top-p). SPEC=mtp: Google's MTP drafter for the model (DRAFTER); SPEC=ngram: prompt lookup (no
# drafter; AFL re-emits much of the code already in its prompt); SPEC=none. If the server does not come up with
# speculation, it is restarted without it, so a failure there costs a few minutes instead of the job.
SPEC=${SPEC:-mtp}
SPEC_K=${SPEC_K:-6}
# the reported run's drafter: google/gemma-4-26B-A4B-it-assistant, snapshot 6e5aaaf4c42b98394530b8fda2e95cadd65c151c
DRAFTER=${DRAFTER:-google/gemma-4-26B-A4B-it-assistant}
LOG="$OUT/vllm_${SLURM_JOB_ID:-local}.log"

start_server() {   # $1 = mtp | ngram | none; sets SRV, returns 0 once healthy
    local spec=()
    case $1 in
        mtp) spec=(--speculative-config "{\"model\": \"$DRAFTER\", \"num_speculative_tokens\": $SPEC_K}") ;;
        ngram) spec=(--speculative-config "{\"method\": \"ngram\", \"num_speculative_tokens\": $SPEC_K, \"prompt_lookup_max\": 8, \"prompt_lookup_min\": 3}") ;;
    esac
    echo "=== vLLM with speculation: $1" >> "$LOG"
    $IN_VLLM vllm serve "$MODEL" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.92 --max-num-seqs $((WORKERS + 8)) \
        --limit-mm-per-prompt '{"image": 0, "audio": 0}' --reasoning-parser gemma4 --seed 0 "${spec[@]}" \
        >> "$LOG" 2>&1 &
    SRV=$!
    local t0=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
        if ! kill -0 $SRV 2>/dev/null; then echo "vLLM ($1) exited:"; tail -40 "$LOG"; return 1; fi
        if (( $(date +%s) - t0 > 1500 )); then echo "vLLM ($1) not healthy after 25 min"; kill $SRV; return 1; fi
        sleep 10
    done
    # one real request: a server can be healthy and still fail at its first generation
    if ! curl -sf -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
            -d '{"model": "'"$SERVED"'", "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": false},
                 "messages": [{"role": "user", "content": "Write a Python function that returns the sum of a list, in one ```python block."}]}' \
            > "$OUT/probe_$1.json"; then
        echo "vLLM ($1) failed its probe request"; tail -40 "$LOG"; kill $SRV; return 1
    fi
    echo "vLLM up with speculation=$1 after $(( $(date +%s) - t0 )) s; probe reply:"
    head -c 1200 "$OUT/probe_$1.json"; echo
}

SRV=
trap 'kill $SRV 2>/dev/null || true' EXIT
if ! start_server "$SPEC"; then
    [ "$SPEC" = none ] && exit 1
    wait $SRV 2>/dev/null || true
    start_server none || exit 1
fi
grep -iE "KV cache|concurrency|model weights|Loading weights took" "$LOG" | tail -6 || true

cd "$AFL"
$IN_VLLM python3 -P -m pcond.run --out "$OUT" --workers "$WORKERS" ${RUN_ARGS:-}
kill $SRV 2>/dev/null || true
grep -E "Avg prompt throughput|generation throughput|SpecDecoding|acceptance" "$LOG" | tail -6 || true
PYTHONPATH=$AFL DROVER_ROOT=$DROVER_ROOT $SCORE_PY -P -m pcond.score --out "$OUT"
