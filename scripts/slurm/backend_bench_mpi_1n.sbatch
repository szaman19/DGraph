#!/bin/bash
#SBATCH --job-name=dg-mpi-1n
#SBATCH --partition=beta
#SBATCH --account=su_kchiu_molecular
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:25:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source /mnt/home/szaman5/DGraph/scripts/env_mpi.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

DATA_DIR="/mnt/home/szaman5/DGraph/experiments/backend_comparison/data"
mkdir -p "$DATA_DIR"

export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"

echo "=== [dg-mpi-1n] job=${SLURM_JOB_ID} node=${SLURM_JOB_NODELIST} master=${MASTER_ADDR} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
echo "--- MPI / UCX env ---"
env | grep -E '^(UCX_|OMPI_MCA_|OMPI_HOME|DGRAPH_UCX_PREFIX)' | sort
echo "--- UCX transports (summary) ---"
ucx_info -d 2>/dev/null | grep -E 'Transport:|Device:' | head -n 32 || true

echo "=== [1/4] Intra-node MPI-GDR ping-pong (1 node, 2 GPUs, UCX_MEMTYPE_CACHE=${UCX_MEMTYPE_CACHE}) ==="
srun --mpi=pmix -N 1 --ntasks=2 --ntasks-per-node=2 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench pingpong --mode intra --warmup 20 --trials 100 \
        --output "${DATA_DIR}/pingpong_intra_mpi.json"

echo "=== [2/4] Diagnostic: intra-node ping-pong with UCX_MEMTYPE_CACHE=y (64B, 64KiB, 64MiB) ==="
UCX_MEMTYPE_CACHE=y srun --mpi=pmix -N 1 --ntasks=2 --ntasks-per-node=2 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench pingpong --mode intra --warmup 10 --trials 50 \
        --diag-sizes 64,65536,67108864 || echo "[warn] UCX_MEMTYPE_CACHE=y diag skipped/failed"

echo "=== [3/4] HaloExchange & SpMM-GCN layer scaling (W=2, 1 node) ==="
export MASTER_PORT=29541
srun --mpi=pmix -N 1 --ntasks=2 --ntasks-per-node=2 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench halo --warmup 10 --trials 30 \
        --num-vertices 1000000 --num-edges 20000000 --feature-dims 32,128,512 --seed 42 \
        --output "${DATA_DIR}/halo_w2_mpi.json"

echo "=== [4/4] HaloExchange & SpMM-GCN layer scaling (W=4, 1 node) ==="
export MASTER_PORT=29542
srun --mpi=pmix -N 1 --ntasks=4 --ntasks-per-node=4 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench halo --warmup 10 --trials 30 \
        --num-vertices 1000000 --num-edges 20000000 --feature-dims 32,128,512 --seed 42 \
        --output "${DATA_DIR}/halo_w4_mpi.json"

echo "=== [dg-mpi-1n] DONE ==="
