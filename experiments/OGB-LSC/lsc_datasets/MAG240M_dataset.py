# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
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
from ogb.lsc import MAG240MDataset
import torch
import contextlib
from typing import Optional, Tuple

import os.path as osp
from DGraph.Communicator import Communicator
from DGraph.distributed.nccl import NCCLGraphCommPlan, COO_to_NCCLCommPlan
from .distributed_graph_dataset import (
    get_rank_mappings,
    get_vertex_offsets,
    DistributedHeteroGraphDataset,
)


@contextlib.contextmanager
def _trust_local_torch_load():
    """ogb.lsc.MAG240MDataset.__init__ calls torch.load(meta.pt / split_dict.pt)
    without weights_only=False. PyTorch >=2.6 defaults weights_only to True,
    which rejects the numpy-array pickles those files contain. They come
    straight from the official OGB S3 bucket (see
    download_mag240m_connectivity.py), so it's safe to disable that check for
    this one call rather than patching the installed ogb package.
    """
    original_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = original_load


def get_edge_mappings(src_indices, dst_indices, rank_mappings):
    edge_mappings = torch.zeros_like(src_indices)
    # The edges are mapped to the rank of the destination node
    # Because that is the accumulation rank
    edge_mappings = rank_mappings[dst_indices]
    return edge_mappings


def load_or_generate_vertex_rank_mask(
    rank_mapping: Optional[torch.Tensor], num_vertices: int, world_size: int, rank: int
):
    if rank_mapping is None:
        rank_mapping, vertices_cur_rank = get_rank_mappings(
            num_vertices, world_size, rank
        )
    rank_mask = rank_mapping == rank
    return rank_mask, vertices_cur_rank


class DGraph_MAG240M_Dataset(DistributedHeteroGraphDataset):

    # data_dir must be the location where all ranks can access
    def __init__(
        self,
        comm: Communicator,
        data_dir: str = "lsc_datasets/data/MAG240M",
        comm_plan_only: bool = True,
        paper_rank_mappings: Optional[torch.Tensor] = None,
        author_rank_mappings: Optional[torch.Tensor] = None,
        institution_rank_mappings: Optional[torch.Tensor] = None,
        cached_comm_plans: Optional[str] = None,
        embedding_dim: int = 128,
        build_nccl_comm_plans: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            embedding_dim: Width of the synthetic paper/author/institution
                features used in place of MAG240M's real 768-dim paper
                features. This dataset only downloads real MAG240M
                connectivity (edges/labels/splits) -- see
                download_mag240m_connectivity.py -- and never touches the
                ~187GB real node_feat.npy paper-feature matrix, so features
                are always synthetic here regardless of this value.
            build_nccl_comm_plans: Whether to load/generate the
                NCCLEdgeConditionedGraphCommPlan set RGAT (RGAT.py) uses.
                RGCN (RGCN.py) uses get_halo_comm_patterns() instead and
                never touches these, so set this to False to skip a slow,
                otherwise-wasted all_to_all-heavy construction pass over the
                (uncached) real MAG240M paper-citation edge list (~1.3B
                edges) -- this is what caused mag240m_benchmark.py
                --model=rgcn to time out before doing any RGCN-relevant
                work.
        """
        rank = comm.get_rank()
        world_size = comm.get_world_size()
        self.comm = comm
        with _trust_local_torch_load():
            self.dataset = MAG240MDataset(root=data_dir)

        num_papers = self.dataset.num_papers
        num_authors = self.dataset.num_authors
        num_institutions = self.dataset.num_institutions
        num_features = embedding_dim
        num_classes = self.dataset.num_classes

        self.train_mask = torch.from_numpy(self.dataset.get_idx_split("train")).long()
        self.val_mask = torch.from_numpy(self.dataset.get_idx_split("valid")).long()
        self.test_mask = torch.from_numpy(self.dataset.get_idx_split("test-dev")).long()

        local_papers_mask, num_local_papers = load_or_generate_vertex_rank_mask(
            paper_rank_mappings, num_papers, world_size, rank
        )

        local_authors_mask, num_local_authors = load_or_generate_vertex_rank_mask(
            author_rank_mappings, num_authors, world_size, rank
        )

        local_institutions_mask, num_local_institutions = (
            load_or_generate_vertex_rank_mask(
                institution_rank_mappings, num_institutions, world_size, rank
            )
        )

        self.num_local_papers = num_local_papers
        self.num_local_authors = num_local_authors
        self.num_local_institutions = num_local_institutions

        # Real MAG240M paper features (node_feat.npy, ~187GB, 768-dim) are not
        # downloaded -- see download_mag240m_connectivity.py. Every node type
        # gets synthetic embedding_dim-wide random features instead; edges,
        # labels, and splits below are all real MAG240M connectivity.
        paper_features = torch.randn(
            (num_local_papers, embedding_dim), dtype=dtype
        )
        author_features = torch.randn(
            (num_local_authors, embedding_dim), dtype=dtype
        )
        institution_features = torch.randn(
            (num_local_institutions, embedding_dim), dtype=dtype
        )

        labels = torch.from_numpy(self.dataset.paper_label).long()

        paper_2_paper_edges = torch.from_numpy(
            self.dataset.edge_index("paper", "cites", "paper")
        )
        author_2_paper_edges = torch.from_numpy(
            self.dataset.edge_index("author", "writes", "paper")
        )
        author_2_institution_edges = torch.from_numpy(
            self.dataset.edge_index("author", "institution")
        )

        paper_vertex_offsets = get_vertex_offsets(
            num_vertices=num_papers, world_size=world_size
        )
        author_vertex_offsets = get_vertex_offsets(
            num_vertices=num_authors, world_size=world_size
        )

        institution_vertex_offsets = get_vertex_offsets(
            num_vertices=num_institutions, world_size=world_size
        )

        super().__init__(
            rank=rank,
            world_size=world_size,
            num_features=num_features,
            num_classes=num_classes,
            num_relations=5,
            paper_features=paper_features,
            author_features=author_features,
            institution_features=institution_features,
            paper_vertex_offset=paper_vertex_offsets,
            author_vertex_offset=author_vertex_offsets,
            institution_vertex_offset=institution_vertex_offsets,
            paper_labels=labels,
            paper_2_paper_edges=paper_2_paper_edges,
            author_2_paper_edges=author_2_paper_edges,
            author_2_institution_edges=author_2_institution_edges,
            comm_plan_only=comm_plan_only,
            paper_vertex_rank_mapping=paper_rank_mappings,
            author_vertex_rank_mapping=author_rank_mappings,
            institution_vertex_rank_mapping=institution_rank_mappings,
        )

        if not build_nccl_comm_plans:
            return

        if cached_comm_plans is not None:
            comm_plans = torch.load(cached_comm_plans)
            self.paper_2_paper_comm_plan = comm_plans["paper_2_paper_comm_plan"]
            self.paper_2_author_comm_plan = comm_plans["paper_2_author_comm_plan"]
            self.author_2_institution_comm_plan = comm_plans[
                "author_2_institution_comm_plan"
            ]
            self.institution_2_author_comm_plan = comm_plans[
                "institution_2_author_comm_plan"
            ]
            self.author_2_paper_comm_plan = comm_plans["author_2_paper_comm_plan"]

        else:
            f_name = (
                f"MAG240M_dataset_rank_{self.rank}_of_{self.world_size}_comm_plans.pt"
            )
            f_name = osp.join(data_dir, f_name)
            if osp.exists(f_name):
                print(
                    f"Rank {rank} loading cached comm plans from {f_name}", flush=True
                )
                self._load_comm_plans(f_name)
            else:
                self._generate_comm_plans(f_name)

if __name__ == "__main__":
    import DGraph.Communicator as Comm

    class DummyCommunicator(Comm):
        def __init__(self, rank, world_size):
            self._rank = rank
            self._world_size = world_size

        def get_rank(self):
            return self._rank

        def get_world_size(self):
            return self._world_size

        def barrier(self):
            pass

    dataset = DGraph_MAG240M_Dataset(comm=DummyCommunicator(0, 1))
