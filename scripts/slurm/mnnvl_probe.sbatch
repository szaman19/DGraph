#!/bin/bash
#SBATCH --job-name=dg-mnnvl
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --time=00:08:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
# Test MNNVL explicitly enabled (override env.sh's NCCL_MNNVL_ENABLE=0)
export NCCL_MNNVL_ENABLE=1
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29581

echo "[dg-mnnvl] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

echo "=== [1/2] Fabric / IMEX status on both nodes ==="
srun --ntasks=2 --ntasks-per-node=1 --cpu-bind=none bash -c '
  echo "--- $(hostname) ---"
  ls -la /dev/nvidia-caps-imex-channels 2>&1 || true
  nvidia-smi -q -i 0 | grep -iE "ClusterUUID|CliqueId|Fabric|State|Status" | head -n 12 || true
'

echo "=== [2/2] 2-node NCCL ping-pong with NCCL_MNNVL_ENABLE=1 ==="
cd experiments/cost_model_benchmarks
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
srun --ntasks=2 --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes=2 --nproc-per-node=1 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv-id="${SLURM_JOB_ID}_mnnvl" \
    -m benchmarks.bench_pingpong \
    --mode inter --min-bytes 64 --max-bytes 67108864 --steps 15 \
    --warmup 10 --trials 30 \
    --output /tmp/pingpong_mnnvl_${SLURM_JOB_ID}.json --seed 42

echo "[dg-mnnvl] DONE"
