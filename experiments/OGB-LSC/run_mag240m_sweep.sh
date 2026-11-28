#!/usr/bin/env bash
# Runs the MAG240M RGAT/RGCN train-step benchmark across 1/2/4 B200 GPUs on
# the current node allocation, then renders figures from the results.
#
# Usage (from repo root, with a running job allocation):
#   srun --jobid=<JOBID> bash experiments/OGB-LSC/run_mag240m_sweep.sh
#   MODEL=rgcn srun --jobid=<JOBID> bash experiments/OGB-LSC/run_mag240m_sweep.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
cd experiments/OGB-LSC

MODEL="${MODEL:-rgat}"
EMBEDDING_DIM="${EMBEDDING_DIM:-128}"
HIDDEN_CHANNELS="${HIDDEN_CHANNELS:-256}"
NUM_LAYERS="${NUM_LAYERS:-2}"
HEADS="${HEADS:-4}"
WARMUP_ITERS="${WARMUP_ITERS:-5}"
MEASURE_ITERS="${MEASURE_ITERS:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark_results}"
WORLD_SIZES="${WORLD_SIZES:-1 2 4}"

for W in $WORLD_SIZES; do
  echo "=== model=${MODEL} world_size=${W} ==="
  torchrun --standalone --nproc-per-node "${W}" mag240m_benchmark.py \
    --model "${MODEL}" \
    --embedding_dim "${EMBEDDING_DIM}" \
    --hidden_channels "${HIDDEN_CHANNELS}" \
    --num_layers "${NUM_LAYERS}" \
    --heads "${HEADS}" \
    --warmup_iters "${WARMUP_ITERS}" \
    --measure_iters "${MEASURE_ITERS}" \
    --output_dir "${OUTPUT_DIR}"
done

python plot_mag240m_benchmark.py --inputs "${OUTPUT_DIR}/*.json" --output_dir figures
