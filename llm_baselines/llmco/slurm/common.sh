# Shared settings for the LLMCoSolver-PCond jobs (sourced by the *.slurm scripts; examples for a SLURM cluster with
# Apptainer: adapt the partitions and the container to yours).
# Code runs from a job-local copy of llmco/, so edits to the working tree while a job runs cannot change what it
# imports; the drover package and llm_baselines.common come from $DROVER_ROOT.
#   DROVER_ROOT   the repository root (default: the directory sbatch was called from)
#   DATA_DIR      the PCond datasets, laid out as on Hugging Face (default: $DROVER_ROOT/data)
#   LLMCO_DIR     model, converted data, runs, evaluations and logs of this baseline (default: $DROVER_ROOT/runs/llmco)
#   IMG           the container (torch, transformers, peft, flash-attn, wandb, scipy), e.g. the project's image
#   WANDB_PROJECT wandb project (default llmcosolver_pcond; WANDB_MODE=offline logs locally)
DROVER_ROOT=${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
test -d "$DROVER_ROOT/llm_baselines/llmco" || { echo "set DROVER_ROOT to the repository root"; exit 1; }
IMG=${IMG:?set IMG to the container with torch, transformers and peft}
PC=$DROVER_ROOT/llm_baselines/llmco
DATA_DIR=${DATA_DIR:-$DROVER_ROOT/data}
BASE=${LLMCO_DIR:-$DROVER_ROOT/runs/llmco}
MODEL_DIR=$BASE/gemma-4-E2B-text
WANDB_PROJECT=${WANDB_PROJECT:-llmcosolver_pcond}
mkdir -p "$BASE/logs"

# Data sets by key; KIND maps a key to its problem type. TSP ids range up to 999, CVRP (id-500 files) up to 500.
declare -A KIND=([tsp]=tsp [tsp100]=tsp [cvrp]=cvrp [cvrp100]=cvrp [mis]=mis [tsp_zeroshot]=tsp [tsp100_zeroshot]=tsp [cvrp_zeroshot]=cvrp [cvrp100_zeroshot]=cvrp)
declare -A SRC=([tsp]=$DATA_DIR/pcond_tsp/tsp50 [tsp100]=$DATA_DIR/pcond_tsp/tsp100
  [cvrp]=$DATA_DIR/pcond_cvrp/cvrp50 [cvrp100]=$DATA_DIR/pcond_cvrp/cvrp100
  [mis]=$DATA_DIR/pcond_mis/rb200_300)
declare -A TRAIN_TXT VAL_TXT TEST_TXT
for k in "${!SRC[@]}"; do TRAIN_TXT[$k]=${SRC[$k]}/train.txt; VAL_TXT[$k]=${SRC[$k]}/val.txt; TEST_TXT[$k]=${SRC[$k]}/test.txt; done
TEST_TXT[tsp_zeroshot]=$DATA_DIR/zero_shot/tsp50/test.txt
TEST_TXT[tsp100_zeroshot]=$DATA_DIR/zero_shot/tsp100/test.txt
# CVRP zero-shot types: k_of_m_edges, vehicle_or, group_or and edge_or_3 (128 lines each), on CVRP-50 and CVRP-100.
TEST_TXT[cvrp_zeroshot]=$DATA_DIR/zero_shot/cvrp50/test.txt
TEST_TXT[cvrp100_zeroshot]=$DATA_DIR/zero_shot/cvrp100/test.txt
# Larger instances, evaluation only (size generalization), in the id spaces the models were trained on.
TEST_TXT[tsp500]=$DATA_DIR/pcond_tsp/tsp500/test.txt
TEST_TXT[cvrp200]=$DATA_DIR/pcond_cvrp/cvrp200/test.txt
TEST_TXT[tsp1000]=$DATA_DIR/pcond_tsp/tsp1000/test.txt
TEST_TXT[cvrp500]=$DATA_DIR/pcond_cvrp/cvrp500/test.txt
declare -A DATA=([tsp]=$BASE/data/tsp50 [tsp100]=$BASE/data/tsp100 [cvrp]=$BASE/data/cvrp50_n500
  [cvrp100]=$BASE/data/cvrp100_n500 [mis]=$BASE/data/mis_rb200_300)
# Option B (the reported models): one model per problem on mixed 50 + 100 node instances, 250k + 250k samples
# (LLMCoSolver's own recipe mixes sizes); validated per size.
declare -A MIX=([tsp]="${DATA[tsp]}:250000,${DATA[tsp100]}:250000" [cvrp]="${DATA[cvrp]}:250000,${DATA[cvrp100]}:250000")
declare -A MIXVAL=([tsp]="${VAL_TXT[tsp]},${VAL_TXT[tsp100]}" [cvrp]="${VAL_TXT[cvrp]},${VAL_TXT[cvrp100]}")

CODE=${TMPDIR:-/tmp}/llmcos_pcond_$$
mkdir -p "$CODE" && cp "$PC"/*.py "$CODE"/

# wandb logs online (log in once with `wandb login`); WANDB_MODE=offline if a node has no internet.
# HF_HUB_OFFLINE=1: the model is read from $MODEL_DIR (prepare_model.py), nothing is downloaded during a job.
ENVS="HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1${HF_HUB_CACHE:+,HF_HUB_CACHE=$HF_HUB_CACHE}"
ENVS="$ENVS,PYTHONUNBUFFERED=1,TOKENIZERS_PARALLELISM=false,DROVER_ROOT=$DROVER_ROOT,WANDB_MODE=${WANDB_MODE:-online}"
ENVS="$ENVS,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,SLURM_JOB_ID=${SLURM_JOB_ID:-local}"

# --cleanenv: only ENVS reach the job; bind what it reads and writes with APPTAINER_BIND (repository, data, LLMCO_DIR)
run() { (cd "$CODE" && apptainer exec --nv --cleanenv -B "${TMPDIR:-/tmp}" --env "$ENVS" "$IMG" "$@"); }
