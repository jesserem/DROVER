#!/bin/bash
# Launch a full run over several GPU and CPU partitions (the partition names are those of the cluster the paper's
# runs used; adapt them to yours).
#   bash llm_baselines/two_stage/slurm/launch_full.sh <run dir>     (from the repository root)
# The run directory is made by llm_baselines.two_stage.data, or, with PREP=1, by a prepare.slurm job (SETS, RUNS, MAIN, ...
# as there) that the generation jobs wait for.
# Generation:
#   - TSP + CVRP sets: H100 (default 4), A100 (default 4) and gpu_mig slice (MIG, default 0) jobs share one queue
#     of instances (claims in generate.py), so jobs that start earlier simply do more;
#   - MIS sets: one job, on an A100 or, with MIS_ON_MIG=1, a MIG slice, so Gurobi's validation runs stay on one
#     machine (the WLS licence limits machines).
#   GEN_ENV passes more settings to every generation job (comma-separated, e.g. MODEL=<snapshot>,SPEC=none for
#   another model).
# Execution, once the generation jobs have ended (afterany: a job that hit its time limit leaves instances
# for a resubmission):
#   - TSP + CVRP on rome (the CPU partition the labels were generated on), one job per entry of EXEC_GROUPS
#     (default: one per set, so it finishes sooner; sets joined by + share a job), with cores by the sets' CPU work
#     (CORES below, summed);
#   - MIS: rome (32 cores).
# Every job resumes when it is resubmitted with the same settings. The job ids go to <run dir>.jobs.txt.
set -euo pipefail
OUT=${1:?usage: launch_full.sh <run dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
H100=${H100:-4}
A100=${A100:-4}
MIG=${MIG:-0}
TAG=${TAG:-}   # job-name suffix, e.g. -e2b
ROUTING=tsp+tsp100+tsp500+tsp1000+tsp_zs+tsp_zs100+cvrp+cvrp100+cvrp200+cvrp500+cvrp_zs
MIS=mis+mis800+mis_zs
EXEC_GROUPS=${EXEC_GROUPS:-${ROUTING//+/ }}
A100_ARGS=(--partition=gpu_a100 --cpus-per-task=18)
A100_ENV="WORKERS=24,GPU_UTIL=0.95"
MIG_ARGS=(--partition=gpu_mig --cpus-per-task=9)
MIG_ENV="WORKERS=32,GPU_UTIL=0.90,VAL_CORES=6"
GEN_ENV=${GEN_ENV:+,$GEN_ENV}
sub() { sbatch --parsable "$@" 2>/dev/null; }
wait_prep=()
if [ -n "${PREP:-}" ]; then
    prep=$(sub --export="ALL,OUT=$OUT,SETS=${SETS:?PREP=1 needs SETS},RUNS=${RUNS:?PREP=1 needs RUNS},MAIN=${MAIN:-},SPLIT=${SPLIT:-test},PER_TYPE=${PER_TYPE:-0}" \
        "$HERE/prepare.slurm")
    wait_prep=(--dependency="afterok:$prep")
    echo "preparation: $prep" | tee -a "$OUT.jobs.txt"
else
    test -f "$OUT/instances.jsonl" || { echo "no instances.jsonl in $OUT"; exit 1; }
fi

routing_gen=()
for _ in $(seq "$H100"); do
    routing_gen+=("$(sub "${wait_prep[@]}" --time=06:00:00 --job-name="two-stage-gen-h100$TAG" \
        --export="ALL,OUT=$OUT,SETS=$ROUTING$GEN_ENV" "$HERE/generate.slurm")")
done
for _ in $(seq "$A100"); do
    routing_gen+=("$(sub "${wait_prep[@]}" "${A100_ARGS[@]}" --time=08:00:00 --job-name="two-stage-gen-a100$TAG" \
        --export="ALL,OUT=$OUT,SETS=$ROUTING,$A100_ENV$GEN_ENV" "$HERE/generate.slurm")")
done
for _ in $(seq "$MIG"); do
    routing_gen+=("$(sub "${wait_prep[@]}" "${MIG_ARGS[@]}" --time=08:00:00 --job-name="two-stage-gen-mig$TAG" \
        --export="ALL,OUT=$OUT,SETS=$ROUTING,$MIG_ENV$GEN_ENV" "$HERE/generate.slurm")")
done
if [ -n "${MIS_ON_MIG:-}" ]; then
    mis_gen=$(sub "${wait_prep[@]}" "${MIG_ARGS[@]}" --time=08:00:00 --job-name="two-stage-gen-mis$TAG" \
        --export="ALL,OUT=$OUT,SETS=$MIS,$MIG_ENV$GEN_ENV" "$HERE/generate.slurm")
else
    mis_gen=$(sub "${wait_prep[@]}" "${A100_ARGS[@]}" --time=06:00:00 --job-name="two-stage-gen-mis$TAG" \
        --export="ALL,OUT=$OUT,SETS=$MIS,$A100_ENV$GEN_ENV" "$HERE/generate.slurm")
fi

after=$(IFS=:; echo "${routing_gen[*]}")
declare -A CORES=([tsp]=8 [tsp100]=8 [tsp500]=16 [tsp1000]=16 [tsp_zs]=8 [tsp_zs100]=8 [cvrp]=16 [cvrp100]=16
                  [cvrp200]=32 [cvrp500]=64 [cvrp_zs]=16)
exe_routing=()
for group in $EXEC_GROUPS; do
    cores=0
    for set in ${group//+/ }; do cores=$((cores + CORES[$set])); done
    exe_routing+=("$group=$(sub --partition=rome --cpus-per-task="$cores" --time=03:00:00 --dependency="afterany:$after" \
        --job-name="two-stage-exec-${group//+/-}$TAG" --export="ALL,OUT=$OUT,SETS=$group" "$HERE/execute.slurm")")
done
exe_mis=$(sub --partition=rome --cpus-per-task=32 --time=03:00:00 --dependency="afterany:$mis_gen" \
    --job-name="two-stage-exec-mis$TAG" --export="ALL,OUT=$OUT,SETS=$MIS" "$HERE/execute.slurm")

{
    echo "launched $(date '+%F %T')${GEN_ENV:+ with$GEN_ENV}"
    echo "generation, TSP+CVRP: ${routing_gen[*]}"
    echo "generation, MIS: $mis_gen"
    echo "execution, TSP+CVRP (rome): ${exe_routing[*]}"
    echo "execution, MIS: $exe_mis"
} | tee -a "$OUT.jobs.txt"
