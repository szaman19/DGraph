# DGraph Cost-Model Benchmarks

Microbenchmarking, analytical fitting, and validation suite for DGraph's hierarchical two-tier GNN cost model (`T_layer = T_comp + T_comm + T_buffer_copy + T_overhead`).

## Pipeline Overview

1. **Primitive microbenchmarks** (`benchmarks/`):
   - `bench_pingpong.py`: Intra-node (NVLink) and inter-node (IB/RoCE) Hockney bandwidth/latency sweeps (`T = t_L + bytes / B`).
   - `bench_concurrency.py`: Tests intra/inter overlap (`T_comm = max(T_intra, T_inter)` vs. additive).
   - `bench_compute.py`: Single-GPU forward and forward+backward compute sweeps over `|V|`, `|E|`, and `F` for `gcn`, `edge`, and `gcn_spmm`.
   - `bench_gather.py`: Contiguous, clustered, and random `gather` and `scatter_add` memory-copy sweeps.
2. **End-to-end & crossover benchmarks** (`benchmarks/`):
   - `bench_end_to_end.py`: Full forward+backward distributed layer timing using `DGraph.distributed.build_communication_pattern` and `HaloExchange`.
   - `bench_crossover.py`: Single-GPU vs. multi-GPU scaling crossover sweep.
3. **Fitting & validation** (`analysis/`):
   - `analysis/fit_primitives.py`: Fits network, NNLS compute (`edge_centric` / `vertex_centric`), and gather/`scatter_add` parameters (`fitted_primitives.json`).
   - `analysis/fit_overhead.py`: Fits scalar `T_overhead` by weighted median minimizing MAPE on the fit split (`world_size < 8`), accounting for both forward and backward halo exchanges (`T_comm_fwd + T_comm_bwd`) and buffer copies (`T_gather_fwd + T_scatter_bwd`) plus per-NIC inter-node bandwidth contention (`B_inter / ceil(ranks_per_node / nics_per_node)`).
   - `analysis/compute_predictions.py`: Evaluates in-sample, held-out, and overall MAPE (`predictions.json`).
   - `analysis/eval_real_graphs.py`: Offline CPU evaluation on real graphs (`ogbn-products` 3-layer SpMM-GCN under METIS vs. Round-Robin).
4. **Visualization** (`visualization/`):
   - `plot_compute.py`, `plot_gather.py`, `plot_pingpong.py`, `plot_crossover.py`, `plot_validation.py`, `plot_ablations.py`.

## Running on a New / Heterogeneous-Interconnect Cluster

1. **Inspect node GPU/NIC topology** on a compute node to determine `GPUS_PER_NODE` and `NICS_PER_NODE` (the number of network HCAs shared by co-located GPUs):
   ```bash
   nvidia-smi topo -m
   ```
   Leaving `NICS_PER_NODE=1` when `GPUS_PER_NODE > 1` assumes every rank has its own NIC; if a node has fewer NICs than GPUs (e.g., 4 GPUs sharing 2 NICs), set `NICS_PER_NODE=2` so `predict_layer_time()` scales per-rank inter-node bandwidth by `1 / ceil(ranks_per_node / nics_per_node)`.

2. **Run single-node benchmarks** (compute sweeps, gather/`scatter_add`, intra-node ping-pong, and single-node `K=2,4` end-to-end/crossover):
   ```bash
   cd experiments/cost_model_benchmarks
   DATA_DIR=data_<cluster> FIG_DIR=figures_<cluster> \
     GPU_COUNTS="2 4" ./run_experiments.sh
   ```

3. **Run multi-node benchmarks** (inter-node ping-pong, intra/inter concurrency check, and multi-node `K=NNODES*GPUS_PER_NODE` end-to-end/crossover):
   - **Option A — Standard Slurm allocation (`salloc` / `sbatch`) via `LAUNCHER=srun`**:
     ```bash
     cd experiments/cost_model_benchmarks
     LAUNCHER=srun DATA_DIR=data_<cluster> FIG_DIR=figures_<cluster> \
       NNODES=2 GPUS_PER_NODE=<gpus_per_node> NICS_PER_NODE=<nics_per_node> \
       ./run_experiments_multinode.sh
     ```
   - **Option B — LLNL `hpc-launcher` (`torchrun-hpc`, submits per-step jobs)**:
     ```bash
     cd experiments/cost_model_benchmarks
     LAUNCHER=torchrun-hpc DATA_DIR=data_<cluster> FIG_DIR=figures_<cluster> \
       NNODES=2 GPUS_PER_NODE=<gpus_per_node> NICS_PER_NODE=<nics_per_node> \
       TORCHRUN_HPC_QUEUE=<partition> TORCHRUN_HPC_ACCOUNT=<account> \
       ./run_experiments_multinode.sh
     ```

4. **Refit and regenerate figures offline on CPU**:
   ```bash
   # From repository root (set SKIP_ENV=1 if using your own active Python environment):
   SKIP_ENV=1 DATA_DIR=data_<cluster> FIG_DIR=figures_<cluster> \
     NICS_PER_NODE=<nics_per_node> \
     bash scripts/fit_and_plot_cost_model_gb200.sh
   ```
   Check the `[0/4] Inspecting concurrency overlap ratio` output to verify whether intra-node and inter-node traffic overlap (`T_conc / max(T_intra, T_inter) ~ 1`) or serialize on your cluster's interconnect.
