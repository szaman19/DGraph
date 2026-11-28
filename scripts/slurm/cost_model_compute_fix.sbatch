#!/bin/bash
#SBATCH --job-name=dg-cm-comp
#SBATCH --nodes=1
#SBATCH --time=00:15:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
cd experiments/cost_model_benchmarks

DATA_DIR="data_gb200"
mkdir -p "$DATA_DIR"
SEED=42
WARMUP=10
TRIALS=30

echo "[dg-cm-comp] host=$(hostname) job=${SLURM_JOB_ID:-local}"

for f in 32 64 128 256 512; do
    for m in gcn edge; do
        echo "=== compute ${m} F=${f} vertices ==="
        python -m benchmarks.bench_compute --model "${m}" --sweep vertices \
            --min 1000 --max 1000000 --steps 10 --fixed-value 200000 \
            --feature-dim "${f}" --warmup "${WARMUP}" --trials "${TRIALS}" \
            --output "${DATA_DIR}/compute_${m}_F${f}_vswp.json" --seed "${SEED}"

        echo "=== compute ${m} F=${f} edges ==="
        python -m benchmarks.bench_compute --model "${m}" --sweep edges \
            --min 1000 --max 1000000 --steps 10 --fixed-value 200000 \
            --feature-dim "${f}" --warmup "${WARMUP}" --trials "${TRIALS}" \
            --output "${DATA_DIR}/compute_${m}_F${f}_eswp.json" --seed "${SEED}"
    done

    # For gcn_spmm, sweep realistic GNN densities (avg degree 1..200) so the
    # CSR matrix is not 99.8% empty rows and |E|F SpMM cost is identifiable.
    echo "=== compute gcn_spmm F=${f} vertices ==="
    python -m benchmarks.bench_compute --model gcn_spmm --sweep vertices \
        --min 10000 --max 1000000 --steps 10 --fixed-value 2000000 \
        --feature-dim "${f}" --warmup "${WARMUP}" --trials "${TRIALS}" \
        --output "${DATA_DIR}/compute_gcn_spmm_F${f}_vswp.json" --seed "${SEED}"

    echo "=== compute gcn_spmm F=${f} edges ==="
    python -m benchmarks.bench_compute --model gcn_spmm --sweep edges \
        --min 100000 --max 20000000 --steps 10 --fixed-value 100000 \
        --feature-dim "${f}" --warmup "${WARMUP}" --trials "${TRIALS}" \
        --output "${DATA_DIR}/compute_gcn_spmm_F${f}_eswp.json" --seed "${SEED}"
done

echo "[dg-cm-comp] DONE"
