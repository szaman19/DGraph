#!/bin/bash
#SBATCH --job-name=tmlr-conv-1n
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:4
#SBATCH --mem=0
#SBATCH --time=00:15:00
#SBATCH --output=experiments/tmlr_baselines/slurm_logs/%x_%j.out
#SBATCH --error=experiments/tmlr_baselines/slurm_logs/%x_%j.err
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_ROOT"
source experiments/tmlr_baselines/env_baselines.sh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

mkdir -p experiments/tmlr_baselines/results/fullgraph experiments/tmlr_baselines/slurm_logs

echo "[tmlr-conv-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

CONV="experiments/tmlr_baselines/fullgraph/train_convergence.py"
BENCH="experiments/tmlr_baselines/fullgraph/bench_fullgraph.py"

# 1. ogbn-products 300-epoch convergence on W=1 (DGraph Exact)
echo "=== convergence products method=dgraph W=1 ==="
torchrun --standalone --nnodes=1 --nproc-per-node=1 "$CONV" \
    --method=dgraph --dataset=products --partition=metis --dtype=fp32 \
    --hidden_dims=128 --num_layers=3 --epochs=300 --eval_every=5 --lr=0.01 --seed=42

# 2. ogbn-products 300-epoch convergence on W=4 (DGraph Exact, PipeGCN, Partition-and-Drop)
for METHOD in dgraph pipegcn partdrop; do
    echo "=== convergence products method=${METHOD} W=4 ==="
    torchrun --standalone --nnodes=1 --nproc-per-node=4 "$CONV" \
        --method="$METHOD" --dataset=products --partition=metis --dtype=fp32 \
        --hidden_dims=128 --num_layers=3 --epochs=300 --eval_every=5 --lr=0.01 --seed=42
done

# 3. ogbn-arxiv W=1, 2, 4 (round_robin & metis, inner_timers False & True)
echo "=== arxiv W=1 inner_timers=False/True ==="
for IT in False True; do
    torchrun --standalone --nnodes=1 --nproc-per-node=1 "$BENCH" \
        --method=dgraph --dataset=arxiv --partition=round_robin --dtype=fp32 \
        --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers="$IT"
done

for PART in round_robin metis; do
    for W in 2 4; do
        for IT in False True; do
            echo "=== arxiv part=${PART} W=${W} inner_timers=${IT} ==="
            torchrun --standalone --nnodes=1 --nproc-per-node="$W" "$BENCH" \
                --method=dgraph --dataset=arxiv --partition="$PART" --dtype=fp32 \
                --hidden_dims=128 --warmup=10 --trials=50 --normalize_adj=True --inner_timers="$IT"
        done
    done
done

echo "[tmlr-conv-1n] DONE"
