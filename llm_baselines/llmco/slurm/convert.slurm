#!/bin/bash
#SBATCH --job-name=llmcos_convert
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=llmco_%x_%j.out
# PCond train files -> tokenized LLMCoSolver SFT samples (convert.py). The paper
# recipe uses 500k samples per problem; MIS keeps 64k lines, of which training
# uses --max_samples.
set -euo pipefail
source "${DROVER_ROOT:-${SLURM_SUBMIT_DIR:-.}}/llm_baselines/llmco/slurm/common.sh"
# Data set keys (common.sh): tsp, cvrp, mis, and the 100-node sets of option B, tsp100 and cvrp100 (250k each).
# Arguments override the default list:   sbatch convert.slurm tsp100 cvrp100
declare -A LINES=([tsp]=500000 [cvrp]=500000 [mis]=64000 [tsp100]=250000 [cvrp100]=250000)
for P in ${@:-tsp cvrp mis}; do
  run python convert.py --problem "${KIND[$P]}" --src "${TRAIN_TXT[$P]}" --out "${DATA[$P]}" --max_lines "${LINES[$P]}" \
    --model_dir "$MODEL_DIR" --workers 32 --verify_n 20000
done
