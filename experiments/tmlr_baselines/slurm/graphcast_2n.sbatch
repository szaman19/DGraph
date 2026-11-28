#!/bin/bash
#SBATCH --job-name=tmlr-gc-2n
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
#SBATCH --output=experiments/tmlr_baselines/slurm_logs/%x_%j.out
#SBATCH --error=experiments/tmlr_baselines/slurm_logs/%x_%j.err
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_ROOT"
source experiments/tmlr_baselines/env_baselines.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

mkdir -p experiments/tmlr_baselines/results/graphcast experiments/tmlr_baselines/slurm_logs

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29650

echo "[tmlr-gc-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

BENCH="experiments/tmlr_baselines/graphcast/bench_graphcast_compare.py"

run_2n() {
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes="$NNODES" --nproc-per-node="$GPN" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
        "$BENCH" "$@"
}

for METHOD in dgraph physicsnemo allgather; do
    echo "=== GraphCast L6 W=8 method=${METHOD} ==="
    run_2n --method="$METHOD" --backend=nccl --mesh_level=6 --hidden_dim=512 --processor_layers=16 \
        --do_concat_trick=False --use_lat_lon_partitioning=True --warmup=5 --trials=20
done

echo "[tmlr-gc-2n] DONE"
