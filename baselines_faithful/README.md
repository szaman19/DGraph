# Faithful Full-Graph Baselines (`PipeGCN-GF` & `PASSIONLab/CAGNET` Port)

Self-contained baseline implementations designed to drop into the DGraph
repository root (ready to archive as `baselines_faithful.zip`).

## 1. Faithful PipeGCN / PipeGCN-GF (`baselines_faithful/pipegcn.py`)

Implements **PipeGCN** (Wan et al., ICLR 2022) on `DGraph`'s
`CommunicationPattern`:

- **Single unified CSR SpMM**: Uses one `(adj_csr, adj_t_csr)` pair matching
  `DGraph`'s `PrecomputedTransposeSpMM` layout over `[x_local, cached_halo]`,
  eliminating the 4-CSR split and second SpMM.
- **True inter-iteration pipelining**: Launches `dist.all_to_all_single(..., async_op=True)`
  on dedicated per-layer `fwd_group` / `bwd_group` communicators into
  pre-allocated ping-pong buffers and waits on layer `l`'s transfer at layer `l`
  of iteration `t + 1` (overlapping communication across downstream layers,
  loss, backward, and optimizer steps).
- **Historical EMA smoothing (`pipegcn_f`, `pipegcn_g`, `pipegcn_gf`)**:
  Implements Wan et al. Eqs. 5–6 with configurable `--smooth_factor` (default
  `0.95`), alongside unsmoothed `--method=pipegcn`.
- **Static layer-0 caching**: Exchanges static input features once before
  training (`--cache_input_features=True`) and omits unused layer-0 input
  gradient buffers (`--layer0_grad_comm=False`).

## 2. Direct Port of `PASSIONLab/CAGNET` (`baselines_faithful/cagnet.py`)

Modernized direct port of [`PASSIONLab/cagnet`](https://github.com/PASSIONLab/cagnet)
at commit `c82081212ec56fe11f5ff2b8442d833d025b531d`:

- **CAGNET-1D** (`gcn_distr.py`): Staged column-block broadcasts with $O(N/W)$
  double-buffered temporary memory and async stage overlap (`--overlap=True`).
- **CAGNET-1.5D** (`gcn_distr_15d.py`): $p_r \times c$ process grid (`--c=2`
  default) maintaining replicated row-group activations across layers with a
  single `all_reduce` per layer (rather than per-layer `all_gather` +
  `reduce_scatter`), double-buffered async `col_group` stages, and exact DDP
  gradient scaling.
- **CAGNET-2D** (`gcn_distr_2d.py`): $p \times p$ square grid SUMMA sparse
  aggregation (`A[row, col]` per rank) + SUMMA dense linear layers + transpose
  weight-gradient SUMMA.
- **PyTorch 2.13 modernizations**:
  - Replaces legacy `torch.cuda.FloatTensor` and `sparse_coo_tensor_cpp.spmm_gpu`
    with native `torch.sparse_csr_tensor` and `torch.sparse.mm`.
  - Adds exact transpose-CSR backward pass so directed/asymmetric graphs match
    single-GPU autograd identically.
  - Supports `num_layers >= 2`, `fp32`/`fp16`, non-uniform partitions (METIS),
    and both `--mult_order=aggr_first` (`(AH)W`) and `--mult_order=auto`
    (`A(HW)` when `out_channels < in_channels`).

## 3. Running CPU Verification Tests

Run from the repository root using `.venv-baselines` (no GPU required):

```bash
GLOO_SOCKET_IFNAME=lo .venv-baselines/bin/python -m pytest \
  baselines_faithful/test_faithful_baselines_cpu.py -v
```

## 4. Running GPU Benchmarks & Convergence (`torchrun`)

> Note: Do **not** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on
> HBM-bound runs.

```bash
source scripts/env.sh

# Throughput / HBM benchmark
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  baselines_faithful/bench_fullgraph.py \
  --method=pipegcn_gf --dataset=products --partition=metis --dtype=fp32

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  baselines_faithful/bench_fullgraph.py \
  --method=cagnet15d --dataset=products --partition=metis --dtype=fp32 --c=2

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  baselines_faithful/bench_fullgraph.py \
  --method=cagnet2d --dataset=products --partition=metis --dtype=fp32

# 300-epoch convergence on ogbn-products
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  baselines_faithful/train_convergence.py \
  --method=pipegcn_gf --dataset=products --partition=metis --epochs=300
```

## 5. Creating a Standalone Zip Archive

```bash
zip -r baselines_faithful.zip baselines_faithful \
  -x 'baselines_faithful/__pycache__/*' 'baselines_faithful/partitions/*' \
     'baselines_faithful/results/*'
```
