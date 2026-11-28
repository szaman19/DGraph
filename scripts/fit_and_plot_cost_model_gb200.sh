#!/usr/bin/env bash
# Combined 1-node + 2-node GB200 cost-model fit & figure generator.
# Run on CPU (login node is fine) once both dg-cm-1n and dg-cm-2n finish.
#
# Usage:
#   bash scripts/fit_and_plot_cost_model_gb200.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
if [[ "${SKIP_ENV:-0}" != "1" && -f "${REPO_ROOT}/scripts/env.sh" ]]; then
  source "${REPO_ROOT}/scripts/env.sh"
fi
export MPLCONFIGDIR="/tmp/mpl_cm_$$"
mkdir -p "$MPLCONFIGDIR"

cd experiments/cost_model_benchmarks

DATA_DIR="${DATA_DIR:-data_gb200}"
FIG_DIR="${FIG_DIR:-figures_gb200}"
NICS_PER_NODE="${NICS_PER_NODE:-4}"  # GB200 beta nodes: 4x 400G IB HCAs (1 NIC/GPU)
REF_FEATURE_DIM="${REF_FEATURE_DIM:-128}"
FIT_FILTER="${FIT_FILTER:-world_size < 8}"

mkdir -p "$FIG_DIR"
shopt -s nullglob

echo "=== [0/4] Inspecting concurrency overlap ratio (if available) ==="
if [[ -f "${DATA_DIR}/concurrency.json" ]]; then
  python - "${DATA_DIR}/concurrency.json" <<'PY'
import json, sys, numpy as np
with open(sys.argv[1]) as f:
    d = json.load(f)
meds = {}
for m in d.get("measurements", []):
    cond = m["params"]["condition"]
    per_rank = m.get("per_rank_trials_seconds") or []
    if per_rank:
        meds[cond] = float(np.median(per_rank[0])) * 1e3
if {"intra_only", "inter_only", "concurrent"}.issubset(meds):
    ti, te, tc = meds["intra_only"], meds["inter_only"], meds["concurrent"]
    ts = meds.get("sequential_calls", float("nan"))
    ratio_max = tc / max(ti, te)
    ratio_sum = tc / (ti + te)
    print(f"  intra={ti:.3f} ms  inter={te:.3f} ms  concurrent={tc:.3f} ms  sequential={ts:.3f} ms")
    print(f"  T_conc / max(T_intra, T_inter) = {ratio_max:.3f}  |  T_conc / (T_intra + T_inter) = {ratio_sum:.3f}")
    if ratio_max < 1.15:
        print("  NOTE: Intra/inter overlap well on GB200; consider T_comm = max(T_intra, T_inter) in analysis/fit_overhead.py.")
    else:
        print("  NOTE: Intra/inter serialize on GB200; additive T_comm = T_intra + T_inter matches hardware.")
PY
else
  echo "  [skip] ${DATA_DIR}/concurrency.json not found yet."
fi

echo
echo "=== [1/4] fit_primitives (intra + inter + compute + gather) ==="
FIT_ARGS=()
[[ -f "${DATA_DIR}/pingpong_intra.json" ]] && FIT_ARGS+=(--pingpong-intra "${DATA_DIR}/pingpong_intra.json")
[[ -f "${DATA_DIR}/pingpong_inter.json" ]] && FIT_ARGS+=(--pingpong-inter "${DATA_DIR}/pingpong_inter.json")
for m in gcn edge gcn_spmm; do
  files=("${DATA_DIR}/compute_${m}_F"*_vswp.json "${DATA_DIR}/compute_${m}_F"*_eswp.json)
  if [[ ${#files[@]} -gt 0 ]]; then
    case "$m" in
      gcn)      FIT_ARGS+=(--compute-gcn "${files[@]}") ;;
      edge)     FIT_ARGS+=(--compute-edge "${files[@]}") ;;
      gcn_spmm) FIT_ARGS+=(--compute-gcn-spmm "${files[@]}") ;;
    esac
  fi
done
[[ -f "${DATA_DIR}/gather_contiguous.json" ]] && FIT_ARGS+=(--gather-contiguous "${DATA_DIR}/gather_contiguous.json")
[[ -f "${DATA_DIR}/gather_clustered.json" ]]  && FIT_ARGS+=(--gather-clustered "${DATA_DIR}/gather_clustered.json")
[[ -f "${DATA_DIR}/gather_random.json" ]]     && FIT_ARGS+=(--gather-random "${DATA_DIR}/gather_random.json")

python -m analysis.fit_primitives "${FIT_ARGS[@]}" --output "${DATA_DIR}/fitted_primitives.json"

E2E_FILES=("${DATA_DIR}/e2e_K"*.json)
if [[ ${#E2E_FILES[@]} -eq 0 ]]; then
  echo "[warn] No e2e_K*.json files in ${DATA_DIR}/; stopping after primitive fits."
  exit 0
fi

# If no W=8 runs exist yet, fall back to holding out W=4 so fit_overhead still works.
HAS_K8=0
for f in "${E2E_FILES[@]}"; do
  [[ "$(basename "$f")" == e2e_K8_* ]] && HAS_K8=1
done
if [[ "$HAS_K8" -eq 0 && "$FIT_FILTER" == "world_size < 8" ]]; then
  echo "[warn] No K=8 e2e files found yet; using FIT_FILTER='world_size < 4'"
  FIT_FILTER="world_size < 4"
fi

echo
echo "=== [2/4] fit_overhead (filter='${FIT_FILTER}', nics_per_node=${NICS_PER_NODE}) ==="
python -m analysis.fit_overhead \
  --primitives "${DATA_DIR}/fitted_primitives.json" \
  --e2e-runs "${E2E_FILES[@]}" \
  --fit-filter "${FIT_FILTER}" \
  --nics-per-node "${NICS_PER_NODE}" \
  --output "${DATA_DIR}/fitted_overhead.json"

echo
echo "=== [3/4] compute_predictions ==="
python -m analysis.compute_predictions \
  --primitives "${DATA_DIR}/fitted_primitives.json" \
  --overhead "${DATA_DIR}/fitted_overhead.json" \
  --e2e-runs "${E2E_FILES[@]}" \
  --fit-filter "${FIT_FILTER}" \
  --output "${DATA_DIR}/predictions.json"

echo
echo "=== [4/4] Generating GB200 figures into ${FIG_DIR}/ ==="
PLOT_COMPUTE_ARGS=()
for m in gcn edge gcn_spmm; do
  vf="${DATA_DIR}/compute_${m}_F${REF_FEATURE_DIM}_vswp.json"
  ef="${DATA_DIR}/compute_${m}_F${REF_FEATURE_DIM}_eswp.json"
  if [[ -f "$vf" && -f "$ef" ]]; then
    case "$m" in
      gcn)      PLOT_COMPUTE_ARGS+=(--gcn-vertex "$vf" --gcn-edge "$ef") ;;
      edge)     PLOT_COMPUTE_ARGS+=(--edge-vertex "$vf" --edge-edge "$ef") ;;
      gcn_spmm) PLOT_COMPUTE_ARGS+=(--spmm-vertex "$vf" --spmm-edge "$ef") ;;
    esac
  fi
done
if [[ ${#PLOT_COMPUTE_ARGS[@]} -gt 0 ]]; then
  python -m visualization.plot_compute "${PLOT_COMPUTE_ARGS[@]}" \
    --primitives "${DATA_DIR}/fitted_primitives.json" --output "${FIG_DIR}/compute"
fi

if [[ -f "${DATA_DIR}/gather_contiguous.json" ]]; then
  for op in gather scatter_add; do
    python -m visualization.plot_gather \
      --contiguous "${DATA_DIR}/gather_contiguous.json" \
      --clustered "${DATA_DIR}/gather_clustered.json" \
      --random "${DATA_DIR}/gather_random.json" \
      --fitted "${DATA_DIR}/fitted_primitives.json" \
      --operation "${op}" --output "${FIG_DIR}/${op}"
  done
fi

PINGPONG_ARGS=()
[[ -f "${DATA_DIR}/pingpong_intra.json" ]] && PINGPONG_ARGS+=(--intra "${DATA_DIR}/pingpong_intra.json")
[[ -f "${DATA_DIR}/pingpong_inter.json" ]] && PINGPONG_ARGS+=(--inter "${DATA_DIR}/pingpong_inter.json")
if [[ ${#PINGPONG_ARGS[@]} -gt 0 ]]; then
  python -m visualization.plot_pingpong "${PINGPONG_ARGS[@]}" \
    --primitives "${DATA_DIR}/fitted_primitives.json" --output "${FIG_DIR}/pingpong"
fi

for cf in "${DATA_DIR}/crossover_"*.json; do
  base="$(basename "$cf" .json)"
  python -m visualization.plot_crossover --input "$cf" --output "${FIG_DIR}/${base}.png"
  python -m visualization.plot_crossover --input "$cf" --output "${FIG_DIR}/${base}.pdf"
done

python -m visualization.plot_validation \
  --predictions "${DATA_DIR}/predictions.json" \
  --color-by world_size --output "${FIG_DIR}/validation"

echo
echo "[fit_and_plot_cost_model_gb200] DONE. Outputs in ${DATA_DIR}/ and ${FIG_DIR}/."
