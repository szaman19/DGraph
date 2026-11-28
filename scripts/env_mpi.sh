# Source this at the start of every session (and inside sbatch scripts)
# when running DGraph with GPU-aware MPI (OpenMPI + CUDA-aware UCX) on
# Empire AI "beta" (aarch64 GB200, 4x 400G IB HCAs).
#
#   source scripts/env_mpi.sh
#
# Uses the isolated .venv-mpi environment (leaves .venv untouched).

_mpi_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_mpi_repo_root="$(cd "$_mpi_env_dir/.." && pwd)"

export DGRAPH_VENV="${DGRAPH_VENV:-$_mpi_repo_root/.venv-mpi}"
# shellcheck disable=SC1091
source "$_mpi_env_dir/env.sh"

export DGRAPH_UCX_PREFIX="${DGRAPH_UCX_PREFIX:-$HOME/opt/ucx-cuda}"
export OMPI_HOME="${OMPI_HOME:-$HOME/opt/openmpi-cuda}"
export PMIX_HOME="${PMIX_HOME:-/cm/shared/apps/cm-pmix4/current}"
export HWLOC_HOME="${HWLOC_HOME:-/cm/shared/apps/hwloc2/current}"

export PATH="$OMPI_HOME/bin:$DGRAPH_UCX_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$OMPI_HOME/lib:$DGRAPH_UCX_PREFIX/lib:$PMIX_HOME/lib:$HWLOC_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# OpenMPI MCA settings validated for Empire AI "beta" (GB200 / 4x 400G IB):
#  - bond0 is the only routable OOB/TCP interface (IPoIB 100.126.0.0/16 is unroutable)
#  - Use UCX for both point-to-point (PML) and one-sided RMA (OSC) over CUDA buffers
export OMPI_MCA_oob_tcp_if_include="${OMPI_MCA_oob_tcp_if_include:-bond0}"
export OMPI_MCA_btl_tcp_if_include="${OMPI_MCA_btl_tcp_if_include:-bond0}"
export OMPI_MCA_pml="${OMPI_MCA_pml:-ucx}"
export OMPI_MCA_osc="${OMPI_MCA_osc:-ucx}"
export OMPI_MCA_btl="${OMPI_MCA_btl:-^openib}"

# UCX settings for GB200 intra-node (cuda_ipc/cuda_copy/sm) + inter-node (IB mlx5):
#  - Pin the 4 IB HCAs; exclude unroutable IPoIB / unused RoCE ports
#  - Disable memtype cache so PyTorch's caching CUDA allocator never triggers stale registrations
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-mlx5_0:1,mlx5_1:1,mlx5_4:1,mlx5_5:1}"
export UCX_TLS="${UCX_TLS:-rc_x,sm,self,cuda_copy,cuda_ipc}"
export UCX_MEMTYPE_CACHE="${UCX_MEMTYPE_CACHE:-n}"

unset _mpi_env_dir _mpi_repo_root
