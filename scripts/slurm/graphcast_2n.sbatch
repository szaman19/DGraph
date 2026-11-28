#!/bin/bash
#SBATCH --job-name=dg-gc-2n
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --time=00:15:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
cd experiments/GraphCast
mkdir -p benchmark_results

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29571

echo "[dg-gc-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
    torchrun --nnodes="$NNODES" --nproc-per-node="$GPN" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
    inference_benchmark.py \
    --mode=distributed --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
    --warmup_iters=3 --measure_iters=10 \
    --partition_dir=partitions --output_dir=benchmark_results

echo "[dg-gc-2n] DONE"
