# How to Run DGraph (this session)

Covers the environment set up on this machine (aarch64 GB200 login node +
`beta` partition B200 GPU nodes, CUDA 13.0.3, no MPI/NVSHMEM — NCCL only)
and how to run tests/experiments against it.

Last verified end-to-end (build + tests on 2x GPU via `srun`) on 2026-09-04.

---

## 0. System overview

| Item | Value |
|------|-------|
| Cluster | Slurm, `beta` partition |
| GPU nodes | B200, `gpu:b200:4` per node (Blackwell, compute cap `10.0`) |
| Slurm account | `su_kchiu_molecular` |
| CUDA (build + run) | 13.0.3 at `$HOME/cuda/13.0.3` (no system CUDA toolkit, no conda) |
| Python | 3.12.3 via `uv venv` |
| Package manager | [`uv`](https://docs.astral.sh/uv/) |
| Torch | `2.13.0+cu130` (bundles NCCL 2.29.7 for CUDA 13) |
| NVSHMEM / MPI | **disabled** — built with `-DDGRAPH_ENABLE_NVSHMEM=OFF` per current instructions; `test_mpi_backend.py` / `test_nvshmem_backend.py` are not usable |

---

## 1. Every new shell: source the env

```bash
cd /mnt/home/szaman5/DGraph
source scripts/env.sh
```

This sets `CUDA_HOME`, `PATH`, `LD_LIBRARY_PATH`, `TORCH_CUDA_ARCH_LIST="8.0 9.0 10.0"`,
activates `.venv`, and points `CMAKE_PREFIX_PATH` at Torch's CMake config. Do
this inside any interactive shell, `srun` command, or sbatch script before
running anything.

---

## 2. GPU allocation on this cluster

The `beta` partition only accepts QOS `test`, `interactive`, `standard`,
`long`, `priority`, or `benchmark` — **not** `normal`, and all of those
except `benchmark` (which is invalid for this account) require a minimum of
**4 GPUs** (`MinTRES gres/gpu=4`), i.e. effectively a whole node.

**Current reserved allocation** (as of 2026-09-04, ~4h from grant): job
`188925` (`no-shell`) is running on `b1-35-s1-dgx-01-c16` with all 4 GPUs.
Reuse it directly instead of submitting a new job:

```bash
srun --jobid=188925 bash -c '
  cd /mnt/home/szaman5/DGraph
  source scripts/env.sh
  <your command here>
'
```

Check remaining time with `squeue --me`. Once it expires, request a fresh
allocation with an explicit account + QOS:

```bash
srun --partition=beta --account=su_kchiu_molecular --qos=standard \
     --gres=gpu:b200:4 --time=00:30:00 --job-name=dgraph-run \
     bash -c '...'
```

(`--qos=normal` will hang in `PD` forever with reason "Job's QOS not
permitted to use this partition" — don't use it here.)

---

## 3. Build / rebuild

Already built once this session (editable install). If you change any
**Python-only** file, no rebuild needed. If you change anything under
`DGraph/distributed/csrc/` or `DGraph/distributed/include/` (C++/CUDA), rebuild:

```bash
source scripts/env.sh
uv pip install -e . --no-build-isolation \
  -C cmake.define.DGRAPH_ENABLE_NVSHMEM=OFF \
  -C cmake.define.CMAKE_CUDA_ARCHITECTURES="80;90;100" \
  -C cmake.define.TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0"
```

The explicit `CMAKE_CUDA_ARCHITECTURES` / `TORCH_CUDA_ARCH_LIST` overrides
are required: `CMakeLists.txt` tries `nvidia-smi` at configure time to
autodetect the arch list, which fails on a login node with no GPU and falls
back to `70;80;90` — CUDA 13's `nvcc` rejects `compute_70`
(`nvcc fatal: Unsupported gpu architecture 'compute_70'`).

If you start a totally fresh venv, see the one-time steps in the "Fresh
install" section at the bottom.

---

## 4. Running the test suite

Distributed tests (anything with a module-scoped fixture calling
`dist.init_process_group`) must be run **one file at a time** via `torchrun`
— running them together in one plain `pytest` process makes the second
file's `init_process_group` call fail with `"trying to initialize the
default process group twice"`, since the first file's fixture never tears
its process group down.

```bash
srun --jobid=188925 bash -c '
  cd /mnt/home/szaman5/DGraph
  source scripts/env.sh

  # non-distributed files: plain pytest
  python -m pytest tests/test_imports.py tests/test_local_kernels.py \
    tests/test_distributed_graph.py \
    --deselect tests/test_imports.py::test_import_nvshmem_p2p -v

  # distributed files: torchrun, one file per invocation, 2 GPUs
  torchrun --standalone --nnodes 1 --nproc-per-node 2 -m pytest tests/test_comm_info.py -v
  torchrun --standalone --nnodes 1 --nproc-per-node 2 -m pytest tests/test_NCCLCommPlan.py -v
  torchrun --standalone --nnodes 1 --nproc-per-node 2 -m pytest tests/test_nccl_backend.py -v
'
```

Skip `test_mpi_backend.py` and `test_nvshmem_backend.py` (not built).

### Known-failing tests (not environment issues — confirmed 2026-09-04)

- `test_comm_info.py::test_compute_halo_vertices_unique`,
  `test_compute_halo_vertices_heterogeneous`,
  `test_compute_local_edge_list_correct_remapping`,
  `test_compute_local_edge_list_source_always_local`,
  `test_communication_pattern_invariants`,
  `test_hetero_halo_and_boundary_distributed` — real assertion failures in
  the halo/edge-list/comm-pattern logic (`DGraph/distributed/commInfo.py`).
  Reproduce identically on CPU and on 2x GPU.
- `test_nccl_backend.py` (all 5 tests) — `AttributeError: type object
  'Communicator' has no attribute 'Communicator'`. Root cause:
  `DGraph/__init__.py` does `from DGraph.Communicator import Communicator`,
  which overwrites the `DGraph.Communicator` *submodule* attribute on the
  package with the *class* object. Any `import DGraph.Communicator as X`
  elsewhere (as this test file does) then binds `X` to the class instead of
  the module, since `import a.b as c` resolves via attribute access on the
  top-level package, not `sys.modules` directly.

Neither is fixed yet — ask if you want them fixed.

---

## 5. Running an experiment

Same pattern — `srun --jobid=188925`, source `scripts/env.sh`, then either
plain `python` (single GPU) or `torchrun --standalone --nproc-per-node N`
(multi-GPU) against whatever script under `experiments/`.

```bash
srun --jobid=188925 bash -c '
  cd /mnt/home/szaman5/DGraph
  source scripts/env.sh
  torchrun --standalone --nproc-per-node 2 experiments/<...>/your_script.py
'
```

---

## 6. OGB timing experiments (`experiments/OGB`)

Run 2026-09-04. `benchmark_OGB_end_to_end.py` is the timing benchmark (100
epochs, forward-only, `TimingReport` around halo exchange + GCN layers);
`main.py` is the full train/val/test loop with loss/accuracy logging.

One-time setup:

```bash
source scripts/env.sh
uv pip install fire ogb matplotlib   # not in pyproject; needed for experiments/OGB
```

Datasets (`ogbn-arxiv` ~80MB, `ogbn-products` ~1.4GB, prompts y/N for the
size confirmation — pipe `yes y |`) cache under `experiments/OGB/data/` once
downloaded, reused on every subsequent run:

```bash
cd experiments/OGB
python -c "from ogb.nodeproppred import NodePropPredDataset; NodePropPredDataset('ogbn-arxiv', root='data')"
yes y | python -c "from ogb.nodeproppred import NodePropPredDataset; NodePropPredDataset('ogbn-products', root='data')"
```

**Required fix**: `ogb` 1.3.6's cached `.pt` files predate torch 2.6's
`weights_only=True` default, so `NodePropPredDataset(...)` raises
`_pickle.UnpicklingError: Weights only load failed` on this torch version.
Already patched in `experiments/OGB/ogb_comm_dataset.py` — it monkeypatches
`torch.load` to default `weights_only=False` before importing
`NodePropPredDataset`. No action needed unless that patch is reverted.

Run the sweep:

```bash
srun --jobid=<job> bash -c '
  cd /mnt/home/szaman5/DGraph
  source scripts/env.sh
  cd experiments/OGB
  for ws in 1 2 4; do
    torchrun --standalone --nnodes 1 --nproc-per-node $ws benchmark_OGB_end_to_end.py --dataset=arxiv
    torchrun --standalone --nnodes 1 --nproc-per-node $ws benchmark_OGB_end_to_end.py --dataset=products
  done
'
```

Results land in `experiments/OGB/benchmark_results/ogbn_<dataset>-<world_size>_timing_report.json`
(rank-0 only, mean per-timer time in ms over epochs, first `warm_up=10`
epochs excluded). Confirmed working end-to-end on 1/2/4 B200 GPUs for both
`arxiv` and `products`; `total-training-time` scales roughly as expected
(products: 159ms → 96.6ms → 62.4ms going 1→2→4 GPUs).

---

## Fresh install (only if `.venv` is gone / starting over)

```bash
cd /mnt/home/szaman5/DGraph
uv venv --python 3.12 .venv
source scripts/env.sh
uv pip install "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install "scikit-build-core>=0.10" pybind11 cmake ninja numpy pytest

# link torch's bundled CUDA math libs into $CUDA_HOME (headers/libs the
# minimal toolkit doesn't ship: cublas, cusparse, cusolver, cufft, curand)
TORCH_NVIDIA="$(python -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13"))')"
for f in "$TORCH_NVIDIA"/include/*; do
  t="$CUDA_HOME/include/$(basename "$f")"; [ -e "$t" ] || ln -s "$f" "$t"
done
for f in "$TORCH_NVIDIA"/lib/lib{cublas,cublasLt,cusparse,cusolver,cusolverMg,cufft,cufftw,curand}.so*; do
  [ -e "$f" ] || continue
  t="$CUDA_HOME/lib64/$(basename "$f")"; [ -e "$t" ] || ln -s "$f" "$t"
done

# then build, per §3 above
```

---

## 7. GPU-Aware MPI (MPI-GDR) Setup & Verification on Empire AI `beta`

**Status**: Installed and end-to-end verified (2026-11-26) for both **intra-node (1 node / 4x GB200)** and **inter-node (2 nodes / 8x GB200)** GPU-buffer point-to-point, one-sided RMA (`MPI.Win.Create` + `Put` + `Fence`), and DGraph `HaloExchange` (forward + backward equivalence vs. NCCL).

`.venv` remains untouched (NCCL-only); all MPI + `mpi4py` dependencies live in the isolated **`.venv-mpi`** environment.

### Why local UCX + OpenMPI builds are required on Empire AI `beta`
- Cluster MPI installations (`/cm/shared/apps/openmpi4/gcc/4.1.8` and `/cm/shared/apps/mvapich2/gcc/64/2.3.7`) are **not CUDA-aware** (`opal_built_with_cuda_support:value:false`).
- System UCX (`/usr/lib/ucx`, UCX 1.20.0) on both login and `beta` compute nodes lacks the CUDA transport/memory-hook plugins (`libuct_cuda.so`, `libucm_cuda.so`), and `/usr/local/cuda` does not exist on compute nodes.

### Installed paths & versions
| Component | Path | Version / Key Features |
|-----------|------|------------------------|
| CUDA-aware UCX | `$HOME/opt/ucx-cuda` | UCX `1.23.0` built against `$HOME/cuda/13.0.3` (`sm_100` Blackwell), `--enable-mt --with-verbs --with-mlx5 --with-rdmacm`, modules: `cuda_copy`, `cuda_ipc`, `ib`/`mlx5`/`gda`, `rdmacm`, `cma`, `ucm_cuda` |
| CUDA-aware OpenMPI | `$HOME/opt/openmpi-cuda` | OpenMPI `4.1.8` built with `--with-cuda=$HOME/cuda/13.0.3 --with-ucx=$HOME/opt/ucx-cuda --with-pmix=/cm/shared/apps/cm-pmix4/current --with-hwloc=/cm/shared/apps/hwloc2/current --with-slurm --enable-mpi-thread-multiple --disable-mpi-fortran`; `mpi_built_with_cuda_support=true`, `pml/ucx`, `osc/ucx`, `pmix/ext3x`, `MPI_THREAD_MULTIPLE=yes` |
| Isolated Python env | `/mnt/home/szaman5/DGraph/.venv-mpi` | Python `3.12.3`, `torch==2.13.0+cu130`, `mpi4py==4.1.2` (built from source against `$HOME/opt/openmpi-cuda/bin/mpicc`), editable `DGraph` |
| Environment script | `/mnt/home/szaman5/DGraph/scripts/env_mpi.sh` | Sources `scripts/env.sh` with `DGRAPH_VENV=.venv-mpi` and exports validated `PATH`, `LD_LIBRARY_PATH`, `OMPI_MCA_*`, and `UCX_*` variables |

### Validated environment & MCA/UCX flags (`scripts/env_mpi.sh`)
```bash
source /mnt/home/szaman5/DGraph/scripts/env_mpi.sh
```
Key exported runtime settings:
- `OMPI_MCA_oob_tcp_if_include=bond0` and `OMPI_MCA_btl_tcp_if_include=bond0` — routes OOB/TCP over `bond0` (`100.126.0.0/16` IPoIB is unroutable).
- `OMPI_MCA_pml=ucx`, `OMPI_MCA_osc=ucx`, `OMPI_MCA_btl=^openib` — routes both point-to-point (PML) and one-sided RMA (OSC, used by `MPIBackendEngine.put()`) through CUDA-aware UCX.
- `UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_4:1,mlx5_5:1` — pins the 4x 400G IB HCAs on `beta` nodes.
- `UCX_TLS=rc_x,sm,self,cuda_copy,cuda_ipc` — enables NVLink `cuda_ipc` intra-node and `rc_mlx5` GPUDirect RDMA inter-node.
- `UCX_MEMTYPE_CACHE=n` — disables UCX's memtype cache so PyTorch's caching CUDA allocator never triggers stale registrations (adds small-message lookup overhead, while preserving full large-message bandwidth).

### Launching GPU-aware MPI jobs on `beta` (`srun --mpi=pmix`)
Always `unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK` inside `sbatch` scripts before `srun` (avoids Slurm's `SLURM_CPUS_PER_TASK=144 != SLURM_TRES_PER_TASK=cpu=32` error on `beta`):
```bash
#!/bin/bash
#SBATCH --partition=beta
#SBATCH --account=su_kchiu_molecular
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:b200:4
#SBATCH --time=00:15:00

set -euo pipefail
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

cd /mnt/home/szaman5/DGraph
source scripts/env_mpi.sh

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29518

srun --mpi=pmix -N "$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_NTASKS" --ntasks-per-node=4 bash -c '
  export RANK=$SLURM_PROCID
  export WORLD_SIZE=$SLURM_NTASKS
  export LOCAL_RANK=$SLURM_LOCALID
  python your_mpi_script.py
'
```
Note: `MPIBackendEngine.init_process_group()` also initializes PyTorch's `nccl` process group alongside MPI, so exporting `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE`, and `LOCAL_RANK` is required when calling `Communicator.init_process_group("mpi")`.

### End-to-end verification results (2026-11-26)
Verified with zero stderr warnings/errors on `beta` GB200 nodes:
- **Intra-node (1 node / 4 GPUs, Slurm job `238381`, `b3-18-s1-dgx-03-c08`)**:
  - `mpi4py` GPU P2P (`Sendrecv`, fp32/fp16/bf16/uint8): **PASSED**; 64 MB unidirectional ping-pong bandwidth **290.09 GB/s** (NVLink `cuda_ipc`; 16 MB: 54.74 GB/s, 1 MB: 3.68 GB/s).
  - `mpi4py` GPU one-sided RMA (`Win.Create` + `Fence` + `Put` + `Fence`, `MPI.BYTE`, fp32/fp16/bf16 all-to-all): **PASSED**.
  - DGraph `Communicator.init_process_group("mpi")` + `HaloExchange` forward+backward vs. NCCL (fp32/fp16/bf16, 1D/2D, + 5-epoch loop): **PASSED**.
- **Inter-node (2 nodes / 8 GPUs, Slurm job `238382`, `b2-34-s1-dgx-02-c15` & `b2-35-s1-dgx-02-c16`)**:
  - `mpi4py` GPU P2P (`Sendrecv`, fp32/fp16/bf16/uint8): **PASSED**; 64 MB cross-node unidirectional ping-pong bandwidth **23.12 GB/s** (`rc_mlx5`; 16 MB: 20.80 GB/s, 1 MB: 3.15 GB/s, 64 B half-RTT: 147.36 us with `UCX_MEMTYPE_CACHE=n`).
  - `mpi4py` GPU one-sided RMA (`Win.Create` + `Fence` + `Put` + `Fence`, `MPI.BYTE`, fp32/fp16/bf16 all-to-all across 8 ranks): **PASSED**.
  - DGraph `Communicator.init_process_group("mpi")` + `HaloExchange` forward+backward vs. NCCL (fp32/fp16/bf16, 1D/2D, + 5-epoch loop across 8 ranks): **PASSED**.
