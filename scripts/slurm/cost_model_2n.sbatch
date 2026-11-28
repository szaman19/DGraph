#!/bin/bash
#SBATCH --job-name=dg-cm-2n
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --time=00:25:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
export MPLCONFIGDIR=/tmp/mpl_${SLURM_JOB_ID:-$$}
mkdir -p "$MPLCONFIGDIR"

cd experiments/cost_model_benchmarks

DATA_DIR="$(pwd)/data_gb200"
FIG_DIR="$(pwd)/figures_gb200"
mkdir -p "$DATA_DIR" "$FIG_DIR"

NNODES="${SLURM_NNODES:-2}"
GPN=4
K=$((NNODES * GPN))
SEED=42
WARMUP=5
TRIALS=20
CONCURRENCY_BYTES=16777216
CROSSOVER_SIZES="1000,10000,100000,1000000"
E2E_VERTEX_SIZES=(10000 100000 1000000)
E2E_MODELS=(gcn edge gcn_spmm)
F=128

MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29511

echo "[dg-cm-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}:${MASTER_PORT}"

run_dist() {
    local nn="$1" np="$2" mod="$3"
    shift 3
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks="$nn" --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes="$nn" --nproc-per-node="$np" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
        -m "$mod" "$@"
}

echo "=== 1.1 pingpong -- inter-node (2 nodes x 1 rank) ==="
run_dist 2 1 benchmarks.bench_pingpong \
    --mode inter --min-bytes 64 --max-bytes 67108864 --steps 21 \
    --warmup 10 --trials 50 \
    --output "${DATA_DIR}/pingpong_inter.json" --seed "${SEED}"

echo "=== 1.2 concurrency -- intra/inter overlap (2 nodes x 2 ranks) ==="
run_dist 2 2 benchmarks.bench_concurrency \
    --message-bytes "${CONCURRENCY_BYTES}" --warmup 10 --trials 50 \
    --output "${DATA_DIR}/concurrency.json" --seed "${SEED}"

for m in "${E2E_MODELS[@]}"; do
    tag="K${K}_${m}_F${F}"
    echo "=== 2.2 crossover -- K=${K}, model=${m}, F=${F} ==="
    run_dist "${NNODES}" "${GPN}" benchmarks.bench_crossover \
        --graph erdos_renyi --graph-sizes "${CROSSOVER_SIZES}" \
        --avg-degree 20 --feature-dim "${F}" --model "${m}" \
        --partitioner balanced --warmup "${WARMUP}" --trials "${TRIALS}" \
        --output "${DATA_DIR}/crossover_${tag}.json" --seed "${SEED}"

    for N in "${E2E_VERTEX_SIZES[@]}"; do
        echo "=== 2.1 end-to-end -- K=${K}, model=${m}, F=${F}, N=${N} ==="
        run_dist "${NNODES}" "${GPN}" benchmarks.bench_end_to_end \
            --graph erdos_renyi --num-vertices "${N}" --avg-degree 20 \
            --feature-dim "${F}" --model "${m}" \
            --partitioner balanced --warmup "${WARMUP}" --trials "${TRIALS}" \
            --output "${DATA_DIR}/e2e_${tag}_N${N}.json" --seed "${SEED}"
    done
done

echo "[dg-cm-2n] multi-node data collection DONE (run fit+plot once both 1n and 2n finish)"
