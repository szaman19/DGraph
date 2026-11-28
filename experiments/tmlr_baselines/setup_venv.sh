#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv-baselines"

export CUDA_HOME="${CUDA_HOME:-$HOME/cuda/13.0.3}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0 9.0 10.0}"

if [ ! -d "$VENV_DIR" ]; then
    uv venv --python 3.12 "$VENV_DIR"
fi

# Install identical PyTorch 2.13.0+cu130 stack + scientific / baseline packages
uv pip install --python "$VENV_DIR/bin/python" \
    "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu130

uv pip install --python "$VENV_DIR/bin/python" \
    numpy scipy matplotlib fire ogb pymetis pytest networkx tqdm pyyaml pandas scikit-learn \
    scikit-build-core pybind11 cmake ninja torch-geometric

# Install NVIDIA PhysicsNeMo without downgrading torch==2.13.0+cu130
uv pip install --python "$VENV_DIR/bin/python" --no-deps nvidia-physicsnemo || \
uv pip install --python "$VENV_DIR/bin/python" --no-deps physicsnemo

# Install lightweight runtime deps PhysicsNeMo expects (without touching torch)
uv pip install --python "$VENV_DIR/bin/python" \
    einops termcolor wrapt typing-extensions packaging pydantic omegaconf hydra-core \
    jaxtyping treelib nvtx gitpython h5py cftime s3fs timm warp-lang tensordict

# Build torch-scatter against torch 2.13.0+cu130 if no wheel exists
export DGRAPH_VENV="$VENV_DIR"
source "$REPO_ROOT/scripts/env.sh"
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation torch-scatter

# Install DGraph editable against the exact same torch/CUDA env (NCCL-only)
uv pip install --python "$VENV_DIR/bin/python" -e "$REPO_ROOT" --no-deps --no-build-isolation \
    -C cmake.define.DGRAPH_ENABLE_NVSHMEM=OFF \
    -C cmake.define.CMAKE_CUDA_ARCHITECTURES="80;90;100" \
    -C cmake.define.TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0"

echo "[setup_venv.sh] Verifying imports..."
"$VENV_DIR/bin/python" -c "
import torch, DGraph, torch_geometric, pymetis, ogb, torch_scatter
import physicsnemo
from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet
print('torch:', torch.__version__, 'cuda:', torch.version.cuda)
print('torch_geometric:', torch_geometric.__version__)
print('physicsnemo:', getattr(physicsnemo, '__version__', 'installed'), 'GraphCastNet OK')
"
