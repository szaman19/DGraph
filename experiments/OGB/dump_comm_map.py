# Copyright (c) 2014-2024, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# This file is part of LBANN: Livermore Big Artificial Neural Network
# Toolkit. For details, see http://software.llnl.gov/LBANN or
# https://github.com/LBANN and https://github.com/LLNL/LBANN.
#
# SPDX-License-Identifier: (Apache-2.0)
"""
Extracts just the rank x rank communication-volume matrix (comm_map) for a
given dataset + partitioning, without loading node features or running any
GPU model forward pass. Building the CommunicationPattern (comm_map included)
completes fine even where the actual GCN forward pass OOMs, since it only
touches [world_size]-length count tensors on GPU, not the full feature
matrix -- so this is far cheaper than the full benchmark and safe to run
after a papers100M OOM to characterize the round-robin partition's halo
volume without repeating the failure.
"""
import os
import time
import fire
import torch

from DGraph.Communicator import Communicator
from DGraph.data.graph import get_round_robin_node_rank_map, get_block_node_rank_map

from ogb_comm_dataset import generate_communication_pattern
from local_papers100m_dataset import LocalPapers100MDataset
from ogb.nodeproppred import NodePropPredDataset

_PARTITION_FNS = {
    "round_robin": get_round_robin_node_rank_map,
    "block": get_block_node_rank_map,
}


def main(
    dataset: str = "papers100M",
    partition: str = "round_robin",
    out_dir: str = "benchmark_results/comm_maps",
):
    comm = Communicator.init_process_group("nccl")
    rank = comm.get_rank()
    local_rank = rank % torch.cuda.device_count()
    world_size = comm.get_world_size()
    torch.cuda.set_device(local_rank)

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()

    def log(msg):
        if rank == 0:
            print(f"[dump_comm_map][rank0] +{time.time() - t0:6.1f}s {msg}", flush=True)

    if dataset == "papers100M":
        log("loading local papers100M adapter ...")
        ds = LocalPapers100MDataset(
            os.path.join(cur_dir, "data/papers100M_dgl/ogbn-papers100M-seeds"),
            os.path.join(cur_dir, "data/papers100M_dgl/converted"),
        )
    else:
        log(f"loading ogbn-{dataset} via ogb ...")
        ds = NodePropPredDataset(name=f"ogbn-{dataset}", root=f"{cur_dir}/data")

    graph_data, _ = ds[0]
    num_nodes = graph_data["num_nodes"]
    edge_index = torch.from_numpy(graph_data["edge_index"]).long().T  # [E, 2]
    log(f"edge_index ready: num_nodes={num_nodes:,} num_edges={edge_index.shape[0]:,}")

    node_rank_placement = _PARTITION_FNS[partition](num_nodes, world_size)
    log(f"'{partition}' node_rank_placement ready; building communication pattern ...")

    comm_pattern = generate_communication_pattern(
        edge_index, node_rank_placement, rank, world_size
    )
    log(
        f"comm pattern built: num_local_vertices={comm_pattern.num_local_vertices:,} "
        f"num_halo_vertices={comm_pattern.num_halo_vertices:,}"
    )

    if rank == 0:
        os.makedirs(os.path.join(cur_dir, out_dir), exist_ok=True)
        out_path = os.path.join(
            cur_dir, out_dir, f"{dataset}_comm_map_{partition}_ws{world_size}.pt"
        )
        torch.save(comm_pattern.comm_map.cpu(), out_path)
        print(f"comm_map (rows=src rank, cols=dst rank):\n{comm_pattern.comm_map}")
        print(f"Saved {out_path}")

        import json

        stats_path = os.path.join(
            cur_dir, out_dir, f"{dataset}_comm_map_{partition}_ws{world_size}_stats.json"
        )
        with open(stats_path, "w") as f:
            json.dump(
                {
                    "num_local_vertices": comm_pattern.num_local_vertices,
                    "num_halo_vertices": comm_pattern.num_halo_vertices,
                },
                f,
                indent=2,
            )
        print(f"Saved {stats_path}")

    comm.barrier()


if __name__ == "__main__":
    fire.Fire(main)
