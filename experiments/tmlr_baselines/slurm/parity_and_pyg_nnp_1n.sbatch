#!/bin/bash
#SBATCH --job-name=tmlr-pyg-nnp
#SBATCH --account=su_kchiu_molecular
#SBATCH --partition=beta
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --segment=1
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

mkdir -p experiments/tmlr_baselines/results/pyg_w1 experiments/tmlr_baselines/results/nnp experiments/tmlr_baselines/slurm_logs

echo "[tmlr-pyg-nnp] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== [1/3] GPU Parity Suite (4 GPUs) ==="
torchrun --standalone --nnodes=1 --nproc-per-node=4 -m pytest \
    experiments/tmlr_baselines/test_parity.py -v -s

echo "=== [2/3] PyG vs DGraph W=1 Strength Check (ogbn-arxiv, ogbn-products, ER Edge-MPNN) ==="
python experiments/tmlr_baselines/pyg_and_nnp/bench_pyg_w1.py \
    --datasets arxiv products --hidden_dims=128 --warmup=10 --trials=50 \
    --er_nodes=1000000 --er_avg_deg=20 --er_feat_dim=128 --device=cuda

echo "=== [3/3] 3D NNP Energy & Autograd Forces Exactness (16,384 atoms, W=4) ==="
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    experiments/tmlr_baselines/pyg_and_nnp/bench_nnp_exactness.py \
    --nx=16 --ny=16 --nz=16 --hidden_dim=64 --pretrain_steps=150 --device=cuda

echo "[tmlr-pyg-nnp] DONE"
