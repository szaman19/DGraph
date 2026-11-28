#!/bin/bash
#SBATCH --job-name=tmlr-fg-1n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:35:00
#SBATCH --output=experiments/tmlr_baselines/slurm_logs/%x_%j.out
#SBATCH --error=experiments/tmlr_baselines/slurm_logs/%x_%j.err
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_ROOT"
source experiments/tmlr_baselines/env_baselines.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

mkdir -p experiments/tmlr_baselines/results/fullgraph experiments/tmlr_baselines/slurm_logs

echo "[tmlr-fg-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

BENCH="experiments/tmlr_baselines/fullgraph/bench_fullgraph.py"

# 1. DGraph W=1 (ogbn-products, FP32, H=128) — clean + inner-timer breakdown for Table tab:ogb-scaling
torchrun --standalone --nnodes=1 --nproc-per-node=1 "$BENCH" \
    --method=dgraph --dataset=products --partition=round_robin --dtype=fp32 \
    --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=False

torchrun --standalone --nnodes=1 --nproc-per-node=1 "$BENCH" \
    --method=dgraph --dataset=products --partition=round_robin --dtype=fp32 \
    --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=True

# 2. ogbn-products W=2 and W=4 across METIS & Round-Robin
for PART in metis round_robin; do
    for W in 2 4; do
        for METHOD in dgraph cagnet1d pipegcn; do
            echo "=== products method=${METHOD} part=${PART} W=${W} ==="
            torchrun --standalone --nnodes=1 --nproc-per-node="$W" "$BENCH" \
                --method="$METHOD" --dataset=products --partition="$PART" --dtype=fp32 \
                --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=False
        done
    done
    echo "=== products method=cagnet15d part=${PART} W=4 ==="
    torchrun --standalone --nnodes=1 --nproc-per-node=4 "$BENCH" \
        --method=cagnet15d --dataset=products --partition="$PART" --dtype=fp32 \
        --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=False

    # Inner-timer breakdowns for Table tab:ogb-scaling update (W=2, 4)
    for W in 2 4; do
        torchrun --standalone --nnodes=1 --nproc-per-node="$W" "$BENCH" \
            --method=dgraph --dataset=products --partition="$PART" --dtype=fp32 \
            --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers=True
    done
done

# 3. ogbn-papers100M W=4 (Round-Robin, FP16, H=128)
for METHOD in dgraph cagnet1d cagnet15d pipegcn; do
    echo "=== papers100M method=${METHOD} part=round_robin W=4 ==="
    torchrun --standalone --nnodes=1 --nproc-per-node=4 "$BENCH" \
        --method="$METHOD" --dataset=papers100M --partition=round_robin --dtype=fp16 \
        --hidden_dims=128 --warmup=5 --trials=20 --normalize_adj=False --inner_timers=False
done

echo "[tmlr-fg-1n] DONE"
