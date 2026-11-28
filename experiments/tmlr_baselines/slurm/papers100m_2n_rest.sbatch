#!/bin/bash
#SBATCH --job-name=tmlr-p100-2n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --segment=2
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

NNODES="${SLURM_NNODES:-2}"
GPN=4
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=29710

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

for METHOD in pipegcn cagnet1d cagnet15d; do
    echo "=== papers100M method=${METHOD} part=round_robin W=8 ==="
    run_2n --method="$METHOD" --dataset=papers100M --partition=round_robin --dtype=fp16 \
        --hidden_dims=128 --warmup=5 --trials=20 --normalize_adj=False --inner_timers=False
done

echo "[tmlr-p100-2n] DONE"
