#!/bin/bash
#SBATCH --job-name=dg-ogb-4n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=4
#SBATCH --segment=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --output=/mnt/home/szaman5/DGraph/slurm_logs/dg-ogb-4n_%j.out
#SBATCH --error=/mnt/home/szaman5/DGraph/slurm_logs/dg-ogb-4n_%j.err
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd experiments/OGB

NNODES="${SLURM_NNODES:-4}"
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29561

echo "[dg-ogb-4n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

echo "=== ogbn-papers100M W=16 partition=round_robin fp16 F=128 H=128 (MNNVL) ==="
srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes="$NNODES" --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
    benchmark_OGB_end_to_end.py \
    --dataset=papers100M --epochs=25 --warm_up=5 \
    --hidden_dims=128 --dtype=fp16 --partition=round_robin \
    --log_suffix="_round_robin_fp16_hd128_fd128"

echo "[dg-ogb-4n] DONE"
