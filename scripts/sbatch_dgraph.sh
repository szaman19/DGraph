#!/bin/bash
# Slurm submission wrapper for DGraph experiments on Empire AI "beta" (GB200).
#
# Usage:
#   scripts/sbatch_dgraph.sh [--nodes=N] [--time=HH:MM:SS] [extra sbatch flags] <script.sbatch> [args...]
#
# Automatically injects account, partition, qos=priority, whole-node memory,
# 4x B200 GPUs/node, and --segment=1 for 1-node jobs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${DGRAPH_SLURM_LOG_DIR:-$REPO_ROOT/slurm_logs}"
mkdir -p "$LOG_DIR"

NODES=1
HAS_TIME=0
HAS_SEGMENT=0
for arg in "$@"; do
    case "$arg" in
        --nodes=*)   NODES="${arg#*=}" ;;
        -N*)         NODES="${arg#-N}" ;;
        --time=*)    HAS_TIME=1 ;;
        -t*)         HAS_TIME=1 ;;
        --segment=*) HAS_SEGMENT=1 ;;
    esac
done

EXTRA=(
    --account="${DGRAPH_SLURM_ACCOUNT:-su_kchiu_molecular}"
    --partition="${DGRAPH_SLURM_PARTITION:-beta}"
    --qos="${DGRAPH_SLURM_QOS:-priority}"
    --gres=gpu:b200:4
    --ntasks-per-node=1
    --cpus-per-task=32
    --mem=0
    --output="$LOG_DIR/%x_%j.out"
    --error="$LOG_DIR/%x_%j.err"
)

if [ "$NODES" = "1" ] && [ "$HAS_SEGMENT" = "0" ]; then
    EXTRA+=(--segment=1)
fi
if [ "$HAS_TIME" = "0" ]; then
    EXTRA+=(--time=00:20:00)
fi

exec sbatch "${EXTRA[@]}" "$@"
