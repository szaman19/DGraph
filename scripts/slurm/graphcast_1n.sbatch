#!/bin/bash
#SBATCH --job-name=dg-gc-1n
#SBATCH --nodes=1
#SBATCH --time=00:15:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
cd experiments/GraphCast
mkdir -p benchmark_results

echo "[dg-gc-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== GraphCast L6 H=512 L=16 W=1 (single baseline) ==="
torchrun --standalone --nnodes=1 --nproc-per-node=1 inference_benchmark.py \
    --mode=single --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
    --warmup_iters=3 --measure_iters=10 \
    --partition_dir=partitions --output_dir=benchmark_results

for W in 2 4; do
    echo "=== GraphCast L6 H=512 L=16 W=${W} (distributed) ==="
    torchrun --standalone --nnodes=1 --nproc-per-node="${W}" inference_benchmark.py \
        --mode=distributed --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
        --warmup_iters=3 --measure_iters=10 \
        --partition_dir=partitions --output_dir=benchmark_results
done

echo "[dg-gc-1n] DONE"
