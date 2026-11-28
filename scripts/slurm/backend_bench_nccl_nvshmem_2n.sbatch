#!/bin/bash
#SBATCH --job-name=dg-bench-2n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --gres=gpu:b200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --output=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.out
#SBATCH --error=/mnt/home/szaman5/DGraph/slurm_logs/%x_%j.err
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

export NVSHMEM_SYMMETRIC_SIZE=8G
export DGRAPH_NVSHMEM_WORKSPACE_MB=2048

DATA_DIR="/mnt/home/szaman5/DGraph/experiments/backend_comparison/data"
BENCH="/mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_nccl_nvshmem.py"
mkdir -p "$DATA_DIR"

MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29650

echo "[dg-bench-2n] job=${SLURM_JOB_ID:-local} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

run_2n() {
    local np="$1"
    shift 1
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks=2 --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes=2 --nproc-per-node="$np" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID:-local}_${MASTER_PORT}" \
        "$BENCH" "$@"
}

echo "=== [1/4] Ping-pong inter-node: NCCL (2 nodes x 1 GPU) ==="
run_2n 1 --bench pingpong --backend nccl --mode inter \
    --warmup 20 --trials 100 \
    --output "${DATA_DIR}/pingpong_inter_nccl.json"

echo "=== [2/4] Ping-pong inter-node: NVSHMEM (2 nodes x 1 GPU) ==="
run_2n 1 --bench pingpong --backend nvshmem --mode inter \
    --warmup 20 --trials 100 \
    --output "${DATA_DIR}/pingpong_inter_nvshmem.json"

echo "=== [3/4] HaloExchange + SpMM-GCN: NCCL (2 nodes x 4 GPUs = W=8) ==="
run_2n 4 --bench halo --backend nccl \
    --warmup 10 --trials 30 \
    --output "${DATA_DIR}/halo_w8_nccl.json"

echo "=== [4/4] HaloExchange + SpMM-GCN: NVSHMEM (2 nodes x 4 GPUs = W=8) ==="
run_2n 4 --bench halo --backend nvshmem \
    --warmup 10 --trials 30 --workspace-mb 2048 \
    --output "${DATA_DIR}/halo_w8_nvshmem.json"

echo "[dg-bench-2n] DONE"
