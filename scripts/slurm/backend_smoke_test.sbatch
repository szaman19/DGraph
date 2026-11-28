#!/bin/bash
#SBATCH --job-name=dg-be-smoke
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --gres=gpu:b200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.out
#SBATCH --error=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.err
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29591

echo "=== [1/3] Single-node (4 GPU) NVSHMEM HaloExchange vs NCCL parity ==="
srun --ntasks=1 --nodes=1 --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes=1 --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv-id="${SLURM_JOB_ID}_nvshmem_1n" \
    scripts/slurm/backend_smoke.py nvshmem

echo "=== [2/3] Multi-node NCCL 2-node (8 GPU) all_to_all_single smoke test ==="
srun --ntasks=2 --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes=2 --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:$((MASTER_PORT + 1))" \
    --rdzv-id="${SLURM_JOB_ID}_nccl_2n" \
    scripts/slurm/backend_smoke.py nccl

echo "=== [3/3] Multi-node (2-node, 8 GPU, MNNVL) NVSHMEM HaloExchange vs NCCL parity ==="
srun --ntasks=2 --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes=2 --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:$((MASTER_PORT + 2))" \
    --rdzv-id="${SLURM_JOB_ID}_nvshmem_2n" \
    scripts/slurm/backend_smoke.py nvshmem

echo "[dg-be-smoke] DONE"
