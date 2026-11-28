#!/bin/bash
#SBATCH --job-name=dg-mag-1n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.out
#SBATCH --error=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.err
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
mkdir -p /mnt/home/szaman5/DGraph/slurm_logs
cd experiments/OGB-LSC
mkdir -p benchmark_results

echo "[dg-mag-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"

echo "=== RGCN W=4 clean leak-free sweep (single load + cached CSR) ==="
timeout --kill-after=20s 480s \
    torchrun --standalone --nnodes=1 --nproc-per-node=4 mag240m_benchmark.py \
        --model=rgcn --num_layers=2 --warmup_iters=3 --measure_iters=10 \
        --configs="16:16:fp16,32:32:fp16,64:64:fp16,128:128:fp16,128:256:fp16,128:128:fp32" \
        --skip_existing=False --output_dir=benchmark_results || true

echo "=== RGCN W=2 clean leak-free sweep (single load + cached CSR) ==="
timeout --kill-after=20s 240s \
    torchrun --standalone --nnodes=1 --nproc-per-node=2 mag240m_benchmark.py \
        --model=rgcn --num_layers=2 --warmup_iters=3 --measure_iters=10 \
        --configs="128:128:fp16,128:256:fp16" \
        --skip_existing=False --output_dir=benchmark_results || true

echo "=== RGCN W=1 clean leak-free sweep ==="
timeout --kill-after=20s 180s \
    torchrun --standalone --nnodes=1 --nproc-per-node=1 mag240m_benchmark.py \
        --model=rgcn --num_layers=2 --warmup_iters=3 --measure_iters=10 \
        --configs="128:128:fp16,128:256:fp16" \
        --skip_existing=False --output_dir=benchmark_results || true

echo "[dg-mag-1n] DONE"
