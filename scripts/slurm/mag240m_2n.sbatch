#!/bin/bash
#SBATCH --job-name=dg-mag-2n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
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

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29551

echo "[dg-mag-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

run_mag() {
    MASTER_PORT=$((MASTER_PORT + 1))
    local timeout_s="$1"
    shift
    timeout --kill-after=20s "${timeout_s}s" \
        srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
            torchrun --nnodes="$NNODES" --nproc-per-node="$GPN" \
            --rdzv-backend=c10d \
            --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
            --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
            mag240m_benchmark.py "$@" || true
}

echo "=== RGCN W=8 clean leak-free sweep (single load + cached CSR) ==="
run_mag 480 --model=rgcn --num_layers=2 --warmup_iters=3 --measure_iters=10 \
    --configs="16:16:fp16,32:32:fp16,64:64:fp16,128:128:fp16,128:256:fp16,128:128:fp32,128:256:fp32" \
    --skip_existing=False --output_dir=benchmark_results

echo "=== RGAT W=8 fp32 sweep (clean leak-free, skip existing) ==="
run_mag 600 --model=rgat --num_layers=2 --warmup_iters=3 --measure_iters=10 \
    --configs="16:16:fp32,32:32:fp32,128:128:fp32" \
    --skip_existing=True --output_dir=benchmark_results

echo "[dg-mag-2n] DONE"
