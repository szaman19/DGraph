# Source this at the start of every session (and inside sbatch scripts)
# before building or running DGraph on this machine (aarch64 / GB200,
# driver CUDA 13, no system CUDA toolkit, no conda).
#
#   source scripts/env.sh
#
# Override CUDA_HOME / DGRAPH_VENV before sourcing to point elsewhere.

_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_repo_root="$(cd "$_env_dir/.." && pwd)"

export CUDA_HOME="${CUDA_HOME:-$HOME/cuda/13.0.3}"
export CUDAToolkit_ROOT="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Validated multi-node NCCL settings on Empire AI "beta" (GB200 NVL72 / 4x 400G IB):
#  - bond0 is the only routable OOB bootstrap interface (IPoIB 100.126.0.0/16 is unroutable)
#  - NCCL_MNNVL_ENABLE=2 (auto): uses inter-node NVLink (MNNVL/IMEX) within an NVL72 rack
#    and falls back to 400G IB across racks
#  - NCCL_IB_HCA pins the 4 IB NICs (avoids IB-vs-RoCE pairing aborts)
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-bond0}"
export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-2}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_4,mlx5_5}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1

# GB200 is Blackwell (sm_100); also keep Ampere/Hopper for portability.
# Torch's CMake ignores CMAKE_CUDA_ARCHITECTURES and drives nvcc -gencode from
# TORCH_CUDA_ARCH_LIST instead -- and its autodetect default still includes
# sm_50, which CUDA 13 rejects ("Unsupported gpu architecture 'compute_50'").
# Setting this pins the arch list for every extension's CUDA compile.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0 9.0 10.0}"

DGRAPH_VENV="${DGRAPH_VENV:-$_repo_root/.venv}"
if [ -f "$DGRAPH_VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$DGRAPH_VENV/bin/activate"
    # CMake's find_package(Torch) needs Torch's cmake config package on the
    # prefix path for both the initial build and any rebuild.
    _torch_cmake="$(python -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"share","cmake"))' 2>/dev/null || true)"
    [ -n "$_torch_cmake" ] && export CMAKE_PREFIX_PATH="$_torch_cmake${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    unset _torch_cmake
fi

unset _env_dir _repo_root
