#!/bin/bash
#SBATCH --job-name=dg-bench-1n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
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

MASTER_ADDR="$(hostname)"
MASTER_PORT=29610

echo "[dg-bench-1n] job=${SLURM_JOB_ID:-local} node=${MASTER_ADDR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

run_1n() {
    local np="$1"
    shift 1
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks=1 --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes=1 --nproc-per-node="$np" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID:-local}_${MASTER_PORT}" \
        "$BENCH" "$@"
}

echo "=== [1/6] Ping-pong intra-node: NCCL (W=2) ==="
run_1n 2 --bench pingpong --backend nccl --mode intra \
    --warmup 20 --trials 100 \
    --output "${DATA_DIR}/pingpong_intra_nccl.json"

echo "=== [2/6] Ping-pong intra-node: NVSHMEM (W=2) ==="
run_1n 2 --bench pingpong --backend nvshmem --mode intra \
    --warmup 20 --trials 100 \
    --output "${DATA_DIR}/pingpong_intra_nvshmem.json"

echo "=== [3/6] HaloExchange + SpMM-GCN: NCCL (W=2) ==="
run_1n 2 --bench halo --backend nccl \
    --warmup 10 --trials 30 \
    --output "${DATA_DIR}/halo_w2_nccl.json"

echo "=== [4/6] HaloExchange + SpMM-GCN: NVSHMEM (W=2) ==="
run_1n 2 --bench halo --backend nvshmem \
    --warmup 10 --trials 30 --workspace-mb 2048 \
    --output "${DATA_DIR}/halo_w2_nvshmem.json"

echo "=== [5/6] HaloExchange + SpMM-GCN: NCCL (W=4) ==="
run_1n 4 --bench halo --backend nccl \
    --warmup 10 --trials 30 \
    --output "${DATA_DIR}/halo_w4_nccl.json"

echo "=== [6/6] HaloExchange + SpMM-GCN: NVSHMEM (W=4) ==="
run_1n 4 --bench halo --backend nvshmem \
    --warmup 10 --trials 30 --workspace-mb 2048 \
    --output "${DATA_DIR}/halo_w4_nvshmem.json"

echo "[dg-bench-1n] DONE"
