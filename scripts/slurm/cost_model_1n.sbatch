#!/bin/bash
#SBATCH --job-name=dg-cm-1n
#SBATCH --nodes=1
#SBATCH --time=00:25:00
set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
export MPLCONFIGDIR=/tmp/mpl_${SLURM_JOB_ID:-$$}
mkdir -p "$MPLCONFIGDIR"

cd experiments/cost_model_benchmarks

# Tight warmup/trials for fast, statistically valid GB200 calibration
export GPU_COUNTS="2 4"
export WARMUP=5
export TRIALS=20
export COMPUTE_MODELS="gcn edge gcn_spmm"
export COMPUTE_FEATURE_DIMS="32 64 128 256 512"
export E2E_MODELS="gcn edge gcn_spmm"
export E2E_FEATURE_DIMS="128"
export CROSSOVER_SIZES="1000,10000,100000,1000000"
export E2E_VERTEX_SIZES="10000 100000 1000000"
export DATA_DIR="data_gb200"
export FIG_DIR="figures_gb200"

echo "[dg-cm-1n] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

bash run_experiments.sh
echo "[dg-cm-1n] DONE"
