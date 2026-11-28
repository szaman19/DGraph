#!/bin/bash
#SBATCH --job-name=tmlr-p100-1n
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

mkdir -p experiments/tmlr_baselines/results/fullgraph experiments/tmlr_baselines/slurm_logs

echo "[tmlr-p100-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"

BENCH="experiments/tmlr_baselines/fullgraph/bench_fullgraph.py"

for METHOD in dgraph pipegcn cagnet1d cagnet15d; do
    echo "=== papers100M method=${METHOD} part=round_robin W=4 ==="
    torchrun --standalone --nnodes=1 --nproc-per-node=4 "$BENCH" \
        --method="$METHOD" --dataset=papers100M --partition=round_robin --dtype=fp16 \
        --hidden_dims=128 --warmup=5 --trials=20 --normalize_adj=False --inner_timers=False
done

echo "[tmlr-p100-1n] DONE"
