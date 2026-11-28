#!/bin/bash
#SBATCH --job-name=tmlr-fg-2n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=experiments/tmlr_baselines/slurm_logs/%x_%j.out
#SBATCH --error=experiments/tmlr_baselines/slurm_logs/%x_%j.err
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_ROOT"
source experiments/tmlr_baselines/env_baselines.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

mkdir -p experiments/tmlr_baselines/results/fullgraph experiments/tmlr_baselines/slurm_logs

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29610

echo "[tmlr-fg-2n] job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}"

BENCH="experiments/tmlr_baselines/fullgraph/bench_fullgraph.py"

run_2n() {
    MASTER_PORT=$((MASTER_PORT + 1))
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpu-bind=none \
        torchrun --nnodes="$NNODES" --nproc-per-node="$GPN" \
        --rdzv-backend=c10d \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --rdzv-id="${SLURM_JOB_ID}_${MASTER_PORT}" \
        "$BENCH" "$@"
}

# 1. ogbn-products W=8 across METIS & Round-Robin
for PART in metis round_robin; do
    for METHOD in dgraph cagnet1d cagnet15d pipegcn; do
        echo "=== products method=${METHOD} part=${PART} W=8 ==="
        run_2n --method="$METHOD" --dataset=products --partition="$PART" --dtype=fp32 \
            --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=False
    done
    run_2n --method=dgraph --dataset=products --partition="$PART" --dtype=fp32 \
        --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=True
done

# 2. ogbn-papers100M W=8 (Round-Robin, FP16, H=128)
for METHOD in dgraph cagnet1d cagnet15d pipegcn; do
    echo "=== papers100M method=${METHOD} part=round_robin W=8 ==="
    run_2n --method="$METHOD" --dataset=papers100M --partition=round_robin --dtype=fp16 \
        --hidden_dims=128 --warmup=5 --trials=20 --normalize_adj=False --inner_timers=False
done

echo "[tmlr-fg-2n] DONE"
