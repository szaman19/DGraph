#!/bin/bash
#SBATCH --job-name=rgcn-smoke
#SBATCH --partition=beta
#SBATCH --account=su_kchiu_molecular
#SBATCH --qos=standard
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:4
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/home/szaman5/DGraph/experiments/OGB-LSC/benchmark_results/rgcn_smoke_%j.out
#SBATCH --error=/mnt/home/szaman5/DGraph/experiments/OGB-LSC/benchmark_results/rgcn_smoke_%j.err
#
# Smoke test for the new HaloExchange-based CommAwareRGCN (RGCN.py) on real
# MAG240M connectivity: small embedding_dim/hidden_channels (this is a
# correctness/plumbing check, not a memory-scaling run -- see
# mag240m_benchmark.py --model rgat for the RGAT memory-wall sweep this is
# meant to be compared against), 2 nodes x 4 B200 GPUs = 8 GPUs total, more
# than this config needs, as a safety margin against OOM/rank-count surprises
# on the first run of the new code path.

set -euo pipefail

cd /mnt/home/szaman5/DGraph
source scripts/env.sh
cd experiments/OGB-LSC
mkdir -p benchmark_results

# The previous attempt (job 189300) timed out at 20 min still inside
# uncached comm-plan construction for the real ~1.3B-edge MAG240M
# paper-citation graph at world_size=8, with zero stdout ever flushed
# (Python fully-buffers stdout when it's not a tty) -- so we couldn't tell
# where it was stuck. Force unbuffered output this time so progress is
# actually visible in the .out file as it happens.
export PYTHONUNBUFFERED=1

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node="${nodes[0]}"
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address | awk '{print $1}')
MASTER_PORT=29500

echo "[sbatch_rgcn_smoke] job=${SLURM_JOB_ID} nodes=${nodes[*]} head=${head_node} head_ip=${head_node_ip}"

srun torchrun \
  --nnodes="${SLURM_NNODES}" \
  --nproc-per-node=4 \
  --rdzv-id="${SLURM_JOB_ID}" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="${head_node_ip}:${MASTER_PORT}" \
  mag240m_benchmark.py \
  --model=rgcn \
  --embedding_dim=8 \
  --hidden_channels=8 \
  --num_layers=2 \
  --warmup_iters=2 \
  --measure_iters=3 \
  --output_dir=benchmark_results

echo "[sbatch_rgcn_smoke] done"
