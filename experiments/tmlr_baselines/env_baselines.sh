# Source this before running any TMLR baseline script (from repo root or anywhere):
#   source experiments/tmlr_baselines/env_baselines.sh

_bl_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_repo_root="$(cd "$_bl_dir/../.." && pwd)"

export DGRAPH_VENV="${DGRAPH_VENV:-$_repo_root/.venv-baselines}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$_repo_root:$_bl_dir${PYTHONPATH:+:$PYTHONPATH}"

# shellcheck disable=SC1091
source "$_repo_root/scripts/env.sh"

unset _bl_dir _repo_root
