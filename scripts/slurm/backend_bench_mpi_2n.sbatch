#!/bin/bash
#SBATCH --job-name=dg-mpi-2n
#SBATCH --partition=beta
#SBATCH --account=su_kchiu_molecular
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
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

echo "=== [dg-mpi-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR} ==="
srun -N 2 --ntasks=2 --ntasks-per-node=1 bash -c '
  echo "--- $(hostname) ---"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | head -n 4 || true
'
echo "--- MPI / UCX env ---"
env | grep -E '^(UCX_|OMPI_MCA_|OMPI_HOME|DGRAPH_UCX_PREFIX)' | sort
echo "--- UCX transports (summary) ---"
ucx_info -d 2>/dev/null | grep -E 'Transport:|Device:' | head -n 32 || true

echo "=== [1/3] Inter-node MPI-GDR ping-pong (2 nodes, 1 GPU/node, UCX_MEMTYPE_CACHE=${UCX_MEMTYPE_CACHE}) ==="
srun --mpi=pmix -N 2 --ntasks=2 --ntasks-per-node=1 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench pingpong --mode inter --warmup 20 --trials 100 \
        --output "${DATA_DIR}/pingpong_inter_mpi.json"

echo "=== [2/3] Diagnostic: inter-node ping-pong with UCX_MEMTYPE_CACHE=y (64B, 64KiB, 64MiB) ==="
UCX_MEMTYPE_CACHE=y srun --mpi=pmix -N 2 --ntasks=2 --ntasks-per-node=1 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench pingpong --mode inter --warmup 10 --trials 50 \
        --diag-sizes 64,65536,67108864 || echo "[warn] UCX_MEMTYPE_CACHE=y diag skipped/failed"

echo "=== [3/3] HaloExchange & SpMM-GCN layer scaling (W=8, 2 nodes) ==="
export MASTER_PORT=29543
srun --mpi=pmix -N 2 --ntasks=8 --ntasks-per-node=4 \
    python /mnt/home/szaman5/DGraph/experiments/backend_comparison/bench_mpi.py \
        --bench halo --warmup 10 --trials 30 \
        --num-vertices 1000000 --num-edges 20000000 --feature-dims 32,128,512 --seed 42 \
        --output "${DATA_DIR}/halo_w8_mpi.json"

echo "=== [dg-mpi-2n] DONE ==="
