#!/bin/bash
#SBATCH --job-name=dg-ogb-2n
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --time=00:20:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd experiments/OGB

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29531

echo "[dg-ogb-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

run_ogb() {
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes="$NNODES" --nproc-per-node="$GPN" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
        benchmark_OGB_end_to_end.py "$@"
}

echo "=== ogbn-products W=8 (MNNVL) ==="
run_ogb --dataset=products --epochs=30 --warm_up=5 --hidden_dims=128 --dtype=fp32 --partition=round_robin

echo "=== ogbn-papers100M W=8 partition=round_robin fp16 F=128 H=128 (MNNVL) ==="
run_ogb --dataset=papers100M --epochs=25 --warm_up=5 \
    --hidden_dims=128 --dtype=fp16 --partition=round_robin \
    --log_suffix="_round_robin_fp16_hd128_fd128"

echo "[dg-ogb-2n] DONE"
