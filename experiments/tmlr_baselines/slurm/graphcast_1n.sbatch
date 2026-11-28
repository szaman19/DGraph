#!/bin/bash
#SBATCH --job-name=tmlr-gc-1n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --output=experiments/tmlr_baselines/slurm_logs/%x_%j.out
#SBATCH --error=experiments/tmlr_baselines/slurm_logs/%x_%j.err
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_ROOT"
source experiments/tmlr_baselines/env_baselines.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

mkdir -p experiments/tmlr_baselines/results/graphcast experiments/tmlr_baselines/slurm_logs

echo "[tmlr-gc-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

BENCH="experiments/tmlr_baselines/graphcast/bench_graphcast_compare.py"

# 1. W=1 baselines (DGraph single + PhysicsNeMo single)
echo "=== GraphCast L6 W=1 dgraph ==="
torchrun --standalone --nnodes=1 --nproc-per-node=1 "$BENCH" \
    --method=dgraph --backend=nccl --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
    --warmup=5 --trials=20

echo "=== GraphCast L6 W=1 physicsnemo ==="
torchrun --standalone --nnodes=1 --nproc-per-node=1 "$BENCH" \
    --method=physicsnemo --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
    --do_concat_trick=False --warmup=5 --trials=20

# 2. W=2 and W=4 distributed (DGraph NCCL, PhysicsNeMo, AllGather)
for W in 2 4; do
    for METHOD in dgraph physicsnemo allgather; do
        echo "=== GraphCast L6 W=${W} method=${METHOD} ==="
        torchrun --standalone --nnodes=1 --nproc-per-node="$W" "$BENCH" \
            --method="$METHOD" --backend=nccl --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
            --do_concat_trick=False --use_lat_lon_partitioning=True --warmup=5 --trials=20
    done
done

# 3. W=2 DGraph NVSHMEM
echo "=== GraphCast L6 W=2 dgraph nvshmem ==="
DGRAPH_NVSHMEM_WORKSPACE_MB=2048 torchrun --standalone --nnodes=1 --nproc-per-node=2 "$BENCH" \
    --method=dgraph --backend=nvshmem --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
    --warmup=5 --trials=20

echo "[tmlr-gc-1n] DONE"
