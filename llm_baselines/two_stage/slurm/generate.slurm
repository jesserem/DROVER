#!/bin/bash
# Stage 1 of the LLM two-stage baseline (llm_baselines/two_stage/README.md): Gemma-4-26B-A4B-it (FP8, MoE)
# on one GPU (H100 here) writes each instance's program (generate.py); validation runs and repairs use this node's CPUs.
# Example for a SLURM cluster with Apptainer: adapt the partition and APPTAINER_BIND (the repository, the data, the
# run directory and the model cache must be visible in the vLLM image) to yours. Submit from the repository root:
#   sbatch --export=ALL,OUT=<run dir>,VLLM_IMG=<vllm image> llm_baselines/two_stage/slurm/generate.slurm
# (slurm/submit.sh also submits stage 2 after it). Settings: WORKERS (instances in flight, default 128),
# MAX_MODEL_LEN (49152), GPU_UTIL (vLLM's memory fraction, 0.92), SETS (a subset, joined by +), SHARD (i/k),
# SPEC (mtp | ngram | none; speculative decoding, lossless), GEN_ARGS (more generate.py flags, words joined by +),
# MODEL / DRAFTER (Hugging Face ids or local snapshot directories), PY (the harness's Python: standard library;
# the validation runs use TWO_STAGE_PY_ROUTING / TWO_STAGE_PY_MIS, LKH_BIN and GRB_LICENSE_FILE).
# Resubmitting resumes (instances with a gen.json are done).
# VAL_CORES: cores for validation runs (default 12; leave a few for vLLM). CANCEL_TWINS=1: on start, cancel this
# user's pending jobs with the same job name (twins submitted to several partitions; first to start wins).
# On an A100 (40 GB; FP8 runs through vLLM's Marlin fallback) the weights leave about 6 GiB of KV cache:
#   sbatch --partition=gpu_a100 --cpus-per-task=18 --export=ALL,OUT=...,WORKERS=24,GPU_UTIL=0.95 generate.slurm
#SBATCH --job-name=two-stage-gen
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=two_stage_generate_%j.out

set -euo pipefail
OUT=${OUT:?set OUT to a run directory made by llm_baselines.two_stage.data}
WORKERS=${WORKERS:-128}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-49152}   # prompts carry the solver interface (up to ~8K tokens)
DROVER_ROOT=${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -d "$DROVER_ROOT/llm_baselines/two_stage" || { echo "set DROVER_ROOT to the repository root"; exit 1; }
PY=${PY:-python}   # the harness needs only the standard library
IMG=${VLLM_IMG:?set VLLM_IMG to the vLLM image (vllm/vllm-openai:v0.31.0-cu129, see the README)}
# the model and drafter of the reported run: Gemma-4-26B-A4B-it, RedHatAI's FP8-dynamic checkpoint (snapshot
# ed35d7abe5d940da41b4ff06eb482feb0be8cb44), with Google's MTP drafter (google/gemma-4-26B-A4B-it-assistant, snapshot
# 6e5aaaf4c42b98394530b8fda2e95cadd65c151c)
MODEL=${MODEL:-RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic}
DRAFTER=${DRAFTER:-google/gemma-4-26B-A4B-it-assistant}
if [[ $MODEL == */models--*/snapshots/* ]]; then
    SERVED=${SERVED:-$(basename "$(dirname "$(dirname "$MODEL")")" | sed "s/^models--//; s/--/\//")}
else
    SERVED=${SERVED:-$MODEL}
fi
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
CACHE=${VLLM_CACHE:-$HOME/.cache/drover_vllm}   # vLLM's compile caches (shared with the AFL runs of the same model)
LOG="$OUT/logs/vllm_${SLURM_JOB_ID:-local}.log"
mkdir -p "$OUT/logs" "$CACHE"

# --no-mount hostfs keeps host mounts from hiding parts of the image (bind what the job needs with APPTAINER_BIND);
# PYTHONNOUSERSITE keeps ~/.local out; the torchcodec shim (llm_baselines/common/vllm_shim) turns the image's broken
# CUDA-13 torchcodec into the ImportError that vLLM's optional audio import expects.
ENVS="HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1},VLLM_CACHE_ROOT=$CACHE/vllm,XDG_CACHE_HOME=$CACHE/xdg,TRITON_CACHE_DIR=$CACHE/triton"
ENVS="$ENVS,PYTHONNOUSERSITE=1,PYTHONPATH=$DROVER_ROOT/llm_baselines/common/vllm_shim"
IN_VLLM="apptainer exec --nv --no-mount hostfs --env $ENVS $IMG"

if [ -n "${CANCEL_TWINS:-}" ]; then
    scancel --state=PENDING --name="$SLURM_JOB_NAME" -u "$USER" && echo "cancelled pending twins named $SLURM_JOB_NAME" || true
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "out: $OUT  workers: $WORKERS  max_model_len: $MAX_MODEL_LEN  port: $PORT  model: $MODEL"
SPEC=${SPEC:-mtp}
SPEC_K=${SPEC_K:-6}

start_server() {   # $1 = mtp | ngram | none; sets SRV, returns 0 once healthy
    local spec=()
    case $1 in
        mtp) spec=(--speculative-config "{\"model\": \"$DRAFTER\", \"num_speculative_tokens\": $SPEC_K}") ;;
        ngram) spec=(--speculative-config "{\"method\": \"ngram\", \"num_speculative_tokens\": $SPEC_K, \"prompt_lookup_max\": 8, \"prompt_lookup_min\": 3}") ;;
    esac
    echo "=== vLLM with speculation: $1" >> "$LOG"
    $IN_VLLM vllm serve "$MODEL" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "${GPU_UTIL:-0.92}" --max-num-seqs $((WORKERS + 8)) \
        --limit-mm-per-prompt '{"image": 0, "audio": 0}' --reasoning-parser gemma4 --seed 0 "${spec[@]}" \
        >> "$LOG" 2>&1 &
    SRV=$!
    local t0=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
        if ! kill -0 $SRV 2>/dev/null; then echo "vLLM ($1) exited:"; tail -40 "$LOG"; return 1; fi
        if (( $(date +%s) - t0 > 1500 )); then echo "vLLM ($1) not healthy after 25 min"; kill $SRV; return 1; fi
        sleep 10
    done
    # one real request with thinking on: a server can be healthy and still fail at its first generation
    if ! curl -sf -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
            -d '{"model": "'"$SERVED"'", "max_tokens": 2000, "chat_template_kwargs": {"enable_thinking": true},
                 "messages": [{"role": "user", "content": "Write a Python function that returns the sum of a list, in one ```python block."}]}' \
            > "$OUT/logs/probe_$1.json"; then
        echo "vLLM ($1) failed its probe request"; tail -40 "$LOG"; kill $SRV; return 1
    fi
    echo "vLLM up with speculation=$1 after $(( $(date +%s) - t0 )) s; probe reply:"
    head -c 1500 "$OUT/logs/probe_$1.json"; echo
}

SRV=
trap 'kill $SRV 2>/dev/null || true' EXIT
if ! start_server "$SPEC"; then
    [ "$SPEC" = none ] && exit 1
    wait $SRV 2>/dev/null || true
    start_server none || exit 1
fi
grep -iE "KV cache|concurrency|model weights|Loading weights took" "$LOG" | tail -6 || true

cd "$DROVER_ROOT"
PYTHONPATH=$DROVER_ROOT $PY -P -m llm_baselines.two_stage.generate --out "$OUT" --base_url "http://127.0.0.1:$PORT/v1" \
    --model "$SERVED" --workers "$WORKERS" --cores "${VAL_CORES:-12}" ${SETS:+--sets ${SETS//+/,}} ${SHARD:+--shard $SHARD} \
    ${GEN_ARGS:+${GEN_ARGS//+/ }}
kill $SRV 2>/dev/null || true
grep -E "Avg prompt throughput|generation throughput|SpecDecoding|acceptance" "$LOG" | tail -6 || true
