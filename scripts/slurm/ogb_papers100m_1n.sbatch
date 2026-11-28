#!/bin/bash
#SBATCH --job-name=dg-ogb-1n
#SBATCH --nodes=1
#SBATCH --time=00:20:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd experiments/OGB

echo "[dg-ogb-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# ogbn-papers100M at W=4 (Round-Robin, full width F=128, H=128, FP16) using transform-before-halo GCN
echo "=== papers100M W=4 partition=round_robin fp16 F=128 H=128 ==="
torchrun --standalone --nnodes=1 --nproc-per-node=4 benchmark_OGB_end_to_end.py \
    --dataset=papers100M --epochs=25 --warm_up=5 \
    --hidden_dims=128 --dtype=fp16 --partition=round_robin \
    --log_suffix="_round_robin_fp16_hd128_fd128"

echo "[dg-ogb-1n] DONE"
