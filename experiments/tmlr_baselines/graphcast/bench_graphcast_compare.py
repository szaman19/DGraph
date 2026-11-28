"""Inference-only GraphCast comparison: DGraphCast vs. NVIDIA PhysicsNeMo vs. Naive All-Gather.

Example usage (single GPU / multi-GPU via torchrun from repo root):
  source experiments/tmlr_baselines/env_baselines.sh
  torchrun --standalone --nproc_per_node=4 \
      experiments/tmlr_baselines/graphcast/bench_graphcast_compare.py \
      --method dgraph --backend nccl --mesh_level 6 --hidden_dim 512 --processor_layers 16
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

_THIS_DIR = Path(__file__).resolve().parent
_BASELINES_DIR = _THIS_DIR.parent
_REPO_ROOT = _BASELINES_DIR.parent.parent
_GRAPHCAST_DIR = _REPO_ROOT / "experiments" / "GraphCast"

if str(_BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(_BASELINES_DIR))
if str(_GRAPHCAST_DIR) not in sys.path:
    sys.path.insert(0, str(_GRAPHCAST_DIR))

import common  # noqa: E402


def str_to_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    lower = val.strip().lower()
    if lower in ("1", "true", "t", "yes", "y"):
        return True
    if lower in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {val!r}")


def ensure_physicsnemo_graphcast_importable() -> None:
    """Allow PhysicsNeMo's PyGGraphBackend to import for MessagePassing when torch_sparse is absent.

    ``physicsnemo.models.graphcast.utils.graph_backend`` guards ``PyGGraphBackend`` behind
    ``check_version_spec("torch_sparse")`` even though ``SparseTensor`` is only used by
    ``khop_adj_all_k`` (GraphTransformer), never by ``MessagePassing``. When ``torch_sparse``
    is not installed, register an in-process stub so ``MessagePassing`` benchmarks run cleanly.
    """
    if "torch_sparse" in sys.modules:
        return
    if importlib.util.find_spec("torch_sparse") is not None:
        return

    import physicsnemo.core.version_check as pn_vc

    if not getattr(pn_vc.get_installed_version, "_dgraph_torch_sparse_patched", False):
        orig_get_installed_version = pn_vc.get_installed_version

        def _patched_get_installed_version(dist_name: str):
            if dist_name == "torch_sparse":
                return "0.0.0"
            return orig_get_installed_version(dist_name)

        _patched_get_installed_version._dgraph_torch_sparse_patched = True  # type: ignore[attr-defined]
        pn_vc.get_installed_version = _patched_get_installed_version

    if "torch_sparse" not in sys.modules:
        stub = types.ModuleType("torch_sparse")
        stub.SparseTensor = None  # type: ignore[attr-defined]
        sys.modules["torch_sparse"] = stub


@dataclass
class CanonicalPhysicsNeMoGraph:
    """Canonical GraphCast topology and rank placements extracted from PhysicsNeMo."""

    mesh_level: int
    grid_res: tuple[int, int]
    world_size: int
    use_lat_lon_partitioning: bool
    lat_lon_grid: torch.Tensor  # [H, W, 2]
    grid_lat_lon: torch.Tensor  # [N_grid, 2]
    mesh_lat_lon: torch.Tensor  # [N_mesh, 2]
    mesh_ndata: torch.Tensor  # [N_mesh, 3]
    mesh_edge_index: torch.Tensor  # [2, E_mesh] (col0=src, col1=dst)
    mesh_edata: torch.Tensor  # [E_mesh, 4]
    g2m_edge_index: torch.Tensor  # [2, E_g2m] (col0=grid_src, col1=mesh_dst)
    g2m_edata: torch.Tensor  # [E_g2m, 4]
    m2g_edge_index: torch.Tensor  # [2, E_m2g] (col0=mesh_src, col1=grid_dst)
    m2g_edata: torch.Tensor  # [E_m2g, 4]
    grid_rank_placement: torch.Tensor  # [N_grid] int64
    mesh_rank_placement: torch.Tensor  # [N_mesh] int64


@dataclass
class ReferencePartitionStats:
    """Per-rank reference node/edge ownership matching PhysicsNeMo GraphPartition."""

    rank: int
    world_size: int
    global_mesh_edges: int
    global_g2m_edges: int
    global_m2g_edges: int
    local_grid_global_ids: torch.Tensor  # [N_grid_local] ascending global IDs
    local_mesh_global_ids: torch.Tensor  # [N_mesh_local] ascending global IDs
    local_grid_nodes: int
    local_mesh_nodes: int
    local_mesh_edges: int
    local_g2m_edges: int
    local_m2g_edges: int


def _assign_ranks_by_lat_lon_bbox(
    coordinates: torch.Tensor,
    min_seps: list[list[float | None]],
    max_seps: list[list[float | None]],
    partition_size: int,
) -> torch.Tensor:
    """Mirror PhysicsNeMo's partition_graph_by_coordinate_bbox rank assignment."""
    dim = coordinates.size(-1)
    mapping = torch.full((coordinates.size(0),), -1, dtype=torch.long)
    for p in range(partition_size):
        mask = torch.ones(coordinates.size(0), dtype=torch.bool)
        for d in range(dim):
            min_val = min_seps[p][d]
            max_val = max_seps[p][d]
            if min_val is not None:
                mask = mask & (coordinates[:, d] >= min_val)
            if max_val is not None:
                mask = mask & (coordinates[:, d] < max_val)
        mapping[mask] = p
    if (mapping < 0).any():
        raise ValueError(
            f"{int((mapping < 0).sum())} nodes lie outside every partition's bbox."
        )
    return mapping


def _renumber_by_rank(
    rank_placement: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable-sort vertices by owning rank so each rank owns a contiguous ID block.

    Using ``stable=True`` preserves ascending original global ID order within each rank,
    matching PhysicsNeMo's ``torch.nonzero(mapping == rank)`` order and guaranteeing that
    DGraph's global-ID halo sort matches ``HaloExchange``'s ``(src_rank, src_id)`` order.
    """
    sorted_ranks, forward_perm = torch.sort(rank_placement.long(), stable=True)
    inverse_perm = torch.empty_like(forward_perm)
    inverse_perm[forward_perm] = torch.arange(forward_perm.numel(), dtype=torch.long)
    return sorted_ranks, forward_perm, inverse_perm


def build_canonical_physicsnemo_graph_and_partitions(
    mesh_level: int,
    grid_res: tuple[int, int],
    world_size: int,
    use_lat_lon_partitioning: bool = True,
) -> CanonicalPhysicsNeMoGraph:
    """Construct canonical PhysicsNeMo GraphCast topology and exact rank placements."""
    ensure_physicsnemo_graphcast_importable()
    from physicsnemo.models.graphcast.graph_cast_net import (
        get_lat_lon_partition_separators,
    )
    from physicsnemo.models.graphcast.utils.graph import Graph

    latitudes = torch.linspace(-90, 90, steps=grid_res[0])
    longitudes = torch.linspace(-180, 180, steps=grid_res[1] + 1)[1:]
    lat_lon_grid = torch.stack(
        torch.meshgrid(latitudes, longitudes, indexing="ij"), dim=-1
    )

    pn_graph = Graph(
        lat_lon_grid,
        mesh_level,
        multimesh=True,
        khop_neighbors=0,
        backend="pyg",
    )
    mesh_graph, _ = pn_graph.create_mesh_graph(verbose=False)
    g2m_graph = pn_graph.create_g2m_graph(verbose=False)
    m2g_graph = pn_graph.create_m2g_graph(verbose=False)

    grid_lat_lon = g2m_graph["grid"].lat_lon.detach().cpu()
    mesh_lat_lon = mesh_graph.lat_lon.detach().cpu()
    num_grid = grid_lat_lon.shape[0]
    num_mesh = mesh_lat_lon.shape[0]

    if world_size == 1:
        grid_rank_placement = torch.zeros(num_grid, dtype=torch.long)
        mesh_rank_placement = torch.zeros(num_mesh, dtype=torch.long)
    elif use_lat_lon_partitioning:
        min_seps, max_seps = get_lat_lon_partition_separators(world_size)
        grid_rank_placement = _assign_ranks_by_lat_lon_bbox(
            grid_lat_lon, min_seps, max_seps, world_size
        )
        mesh_rank_placement = _assign_ranks_by_lat_lon_bbox(
            mesh_lat_lon, min_seps, max_seps, world_size
        )
    else:
        grid_per = (num_grid + world_size - 1) // world_size
        mesh_per = (num_mesh + world_size - 1) // world_size
        grid_rank_placement = torch.arange(num_grid, dtype=torch.long) // grid_per
        mesh_rank_placement = torch.arange(num_mesh, dtype=torch.long) // mesh_per

    return CanonicalPhysicsNeMoGraph(
        mesh_level=mesh_level,
        grid_res=grid_res,
        world_size=world_size,
        use_lat_lon_partitioning=use_lat_lon_partitioning,
        lat_lon_grid=lat_lon_grid,
        grid_lat_lon=grid_lat_lon,
        mesh_lat_lon=mesh_lat_lon,
        mesh_ndata=mesh_graph.x.detach().cpu().to(torch.float32).contiguous(),
        mesh_edge_index=mesh_graph.edge_index.detach().cpu().long().contiguous(),
        mesh_edata=mesh_graph.edge_attr.detach().cpu().to(torch.float32).contiguous(),
        g2m_edge_index=g2m_graph["g2m"].edge_index.detach().cpu().long().contiguous(),
        g2m_edata=g2m_graph.edge_attr.detach().cpu().to(torch.float32).contiguous(),
        m2g_edge_index=m2g_graph["m2g"].edge_index.detach().cpu().long().contiguous(),
        m2g_edata=m2g_graph.edge_attr.detach().cpu().to(torch.float32).contiguous(),
        grid_rank_placement=grid_rank_placement,
        mesh_rank_placement=mesh_rank_placement,
    )


def compute_physicsnemo_reference_partition(
    canonical: CanonicalPhysicsNeMoGraph,
    rank: int,
) -> ReferencePartitionStats:
    """Compute exact per-rank node/edge ownership via PhysicsNeMo's CSC partitioner."""
    world_size = canonical.world_size
    num_grid = canonical.grid_lat_lon.shape[0]
    num_mesh = canonical.mesh_lat_lon.shape[0]
    global_mesh_edges = int(canonical.mesh_edge_index.shape[1])
    global_g2m_edges = int(canonical.g2m_edge_index.shape[1])
    global_m2g_edges = int(canonical.m2g_edge_index.shape[1])

    if world_size == 1:
        return ReferencePartitionStats(
            rank=0,
            world_size=1,
            global_mesh_edges=global_mesh_edges,
            global_g2m_edges=global_g2m_edges,
            global_m2g_edges=global_m2g_edges,
            local_grid_global_ids=torch.arange(num_grid, dtype=torch.long),
            local_mesh_global_ids=torch.arange(num_mesh, dtype=torch.long),
            local_grid_nodes=num_grid,
            local_mesh_nodes=num_mesh,
            local_mesh_edges=global_mesh_edges,
            local_g2m_edges=global_g2m_edges,
            local_m2g_edges=global_m2g_edges,
        )

    ensure_physicsnemo_graphcast_importable()
    from physicsnemo.models.graphcast.graph_cast_net import (
        get_lat_lon_partition_separators,
    )
    from physicsnemo.nn.module.gnn_layers.distributed_graph import (
        edge_index_to_csc,
        partition_graph_by_coordinate_bbox,
        partition_graph_nodewise,
    )

    cpu_dev = torch.device("cpu")
    g2m_off, g2m_idx, _ = edge_index_to_csc(canonical.g2m_edge_index, num_mesh)
    mesh_off, mesh_idx, _ = edge_index_to_csc(canonical.mesh_edge_index, num_mesh)
    m2g_off, m2g_idx, _ = edge_index_to_csc(canonical.m2g_edge_index, num_grid)

    if canonical.use_lat_lon_partitioning:
        min_seps, max_seps = get_lat_lon_partition_separators(world_size)
        g2m_part = partition_graph_by_coordinate_bbox(
            g2m_off,
            g2m_idx,
            canonical.grid_lat_lon,
            canonical.mesh_lat_lon,
            min_seps,
            max_seps,
            world_size,
            rank,
            cpu_dev,
        )
        mesh_part = partition_graph_by_coordinate_bbox(
            mesh_off,
            mesh_idx,
            canonical.mesh_lat_lon,
            canonical.mesh_lat_lon,
            min_seps,
            max_seps,
            world_size,
            rank,
            cpu_dev,
        )
        m2g_part = partition_graph_by_coordinate_bbox(
            m2g_off,
            m2g_idx,
            canonical.mesh_lat_lon,
            canonical.grid_lat_lon,
            min_seps,
            max_seps,
            world_size,
            rank,
            cpu_dev,
        )
    else:
        g2m_part = partition_graph_nodewise(
            g2m_off,
            g2m_idx,
            world_size,
            rank,
            cpu_dev,
            num_src_nodes=num_grid,
        )
        mesh_part = partition_graph_nodewise(
            mesh_off,
            mesh_idx,
            world_size,
            rank,
            cpu_dev,
            num_src_nodes=num_mesh,
        )
        m2g_part = partition_graph_nodewise(
            m2g_off,
            m2g_idx,
            world_size,
            rank,
            cpu_dev,
            num_src_nodes=num_mesh,
        )

    assert torch.equal(
        g2m_part.map_partitioned_src_ids_to_global.cpu(),
        m2g_part.map_partitioned_dst_ids_to_global.cpu(),
    ), "PhysicsNeMo g2m src and m2g dst grid partitions diverged!"
    assert torch.equal(
        mesh_part.map_partitioned_dst_ids_to_global.cpu(),
        g2m_part.map_partitioned_dst_ids_to_global.cpu(),
    ), "PhysicsNeMo mesh and g2m dst mesh partitions diverged!"

    return ReferencePartitionStats(
        rank=rank,
        world_size=world_size,
        global_mesh_edges=global_mesh_edges,
        global_g2m_edges=global_g2m_edges,
        global_m2g_edges=global_m2g_edges,
        local_grid_global_ids=g2m_part.map_partitioned_src_ids_to_global.cpu().long(),
        local_mesh_global_ids=mesh_part.map_partitioned_dst_ids_to_global.cpu().long(),
        local_grid_nodes=int(g2m_part.num_src_nodes_in_each_partition[rank]),
        local_mesh_nodes=int(mesh_part.num_dst_nodes_in_each_partition[rank]),
        local_mesh_edges=int(mesh_part.num_local_indices),
        local_g2m_edges=int(g2m_part.num_local_indices),
        local_m2g_edges=int(m2g_part.num_local_indices),
    )


def build_dgraph_static_graph_from_physicsnemo(
    canonical: CanonicalPhysicsNeMoGraph,
    rank: int,
    device: torch.device,
) -> tuple[object, dict]:
    """Build DistributedGraphCastGraph directly from canonical PhysicsNeMo graph & partitions."""
    from data_utils.graphcast_graph import (
        DistributedGraphCastGraph,
        GraphCastTopology,
        build_graphcast_comm_patterns,
        move_graphcast_graph_to_device,
    )

    world_size = canonical.world_size
    sorted_mesh_ranks, mesh_forward_perm, mesh_inv_perm = _renumber_by_rank(
        canonical.mesh_rank_placement
    )
    sorted_grid_ranks, grid_forward_perm, grid_inv_perm = _renumber_by_rank(
        canonical.grid_rank_placement
    )

    mesh_src = mesh_inv_perm[canonical.mesh_edge_index[0]]
    mesh_dst = mesh_inv_perm[canonical.mesh_edge_index[1]]
    g2m_src = grid_inv_perm[canonical.g2m_edge_index[0]]
    g2m_dst = mesh_inv_perm[canonical.g2m_edge_index[1]]
    m2g_src = mesh_inv_perm[canonical.m2g_edge_index[0]]
    m2g_dst = grid_inv_perm[canonical.m2g_edge_index[1]]

    topology = GraphCastTopology(
        rank=rank,
        world_size=world_size,
        ranks_per_graph=world_size,
        mesh_rank_placement=sorted_mesh_ranks,
        grid_rank_placement=sorted_grid_ranks,
        mesh_graph_src_indices=mesh_src,
        mesh_graph_dst_indices=mesh_dst,
        mesh2grid_graph_src_indices=m2g_src,
        mesh2grid_graph_dst_indices=m2g_dst,
        grid2mesh_graph_src_indices=g2m_src,
        grid2mesh_graph_dst_indices=g2m_dst,
    )

    # Guard compute_comm_map when running single-process W=1 without dist.init_process_group
    import DGraph.distributed.commInfo as comm_info

    orig_compute_comm_map = comm_info.compute_comm_map
    patched_comm_map = False
    if not dist.is_initialized() or not torch.cuda.is_available():
        def _safe_compute_comm_map(send_offset: torch.Tensor, ws: int) -> torch.Tensor:
            send_counts = (send_offset[1:] - send_offset[:-1]).detach().cpu().long()
            if dist.is_initialized() and ws > 1:
                comm_map_list = [
                    torch.zeros(ws, dtype=torch.long) for _ in range(ws)
                ]
                dist.all_gather(comm_map_list, send_counts)
                return torch.stack(comm_map_list)
            return send_counts.unsqueeze(0)

        comm_info.compute_comm_map = _safe_compute_comm_map
        patched_comm_map = True

    try:
        comm_patterns = build_graphcast_comm_patterns(topology)
    finally:
        if patched_comm_map:
            comm_info.compute_comm_map = orig_compute_comm_map

    local_grid_original_indices = grid_forward_perm[sorted_grid_ranks == rank]
    local_mesh_original_indices = mesh_forward_perm[sorted_mesh_ranks == rank]

    mesh_ndata_renum = canonical.mesh_ndata[mesh_forward_perm]
    local_mesh_node_features = mesh_ndata_renum[sorted_mesh_ranks == rank]

    mesh_edge_local_mask = sorted_mesh_ranks[mesh_dst] == rank
    local_mesh_edge_features = canonical.mesh_edata[mesh_edge_local_mask]

    g2m_edge_local_mask = sorted_mesh_ranks[g2m_dst] == rank
    local_g2m_edge_features = canonical.g2m_edata[g2m_edge_local_mask]

    m2g_edge_local_mask = sorted_grid_ranks[m2g_dst] == rank
    local_m2g_edge_features = canonical.m2g_edata[m2g_edge_local_mask]

    static_graph = DistributedGraphCastGraph(
        rank=rank,
        world_size=world_size,
        ranks_per_graph=world_size,
        mesh_level=canonical.mesh_level,
        lat_lon_grid=canonical.lat_lon_grid,
        mesh_graph_node_features=local_mesh_node_features,
        mesh_graph_edge_features=local_mesh_edge_features,
        mesh2grid_graph_node_features=torch.tensor([]),
        grid2mesh_graph_node_features=torch.tensor([]),
        mesh2grid_graph_edge_features=local_m2g_edge_features,
        grid2mesh_graph_edge_features=local_g2m_edge_features,
        distributed_comm_patterns=comm_patterns,
        local_grid_original_indices=local_grid_original_indices,
    )
    move_graphcast_graph_to_device(static_graph, device)

    info = {
        "local_grid_original_indices": local_grid_original_indices,
        "local_mesh_original_indices": local_mesh_original_indices,
        "local_grid_nodes": int(local_grid_original_indices.numel()),
        "local_mesh_nodes": int(local_mesh_original_indices.numel()),
        "local_mesh_edges": int(local_mesh_edge_features.shape[0]),
        "local_g2m_edges": int(local_g2m_edge_features.shape[0]),
        "local_m2g_edges": int(local_m2g_edge_features.shape[0]),
    }
    return static_graph, info


def align_dgraphcast_finale_with_physicsnemo(model) -> None:
    """Remove trailing LayerNorm on DGraphCast.final_prediction to match PhysicsNeMo (norm_type=None).

    PhysicsNeMo's ``self.finale`` uses ``norm_type=None`` (no output LayerNorm), whereas
    ``experiments/GraphCast/layers.py::MeshGraphMLP`` appends ``nn.LayerNorm(output_dim)``
    unconditionally (+146 params at output_grid_dim=73). Stripping that LayerNorm yields
    exact parameter parity (35,296,329 params at L6/H512/P16).
    """
    last = model.final_prediction._model[-1]
    if isinstance(last, torch.nn.LayerNorm):
        model.final_prediction._model = torch.nn.Sequential(
            *list(model.final_prediction._model.children())[:-1]
        )


# ---------------------------------------------------------------------------
# All-Gather Baseline for DGraphCast
# ---------------------------------------------------------------------------


@dataclass
class AllGatherPlan:
    rank: int
    world_size: int
    local_src_count: int
    src_counts: list[int]
    max_local_src: int
    halo_global_idx: torch.Tensor  # [num_halo] int64 on target device


def build_allgather_plan(
    comm_pattern,
    num_local_src: int,
    device: torch.device,
) -> AllGatherPlan:
    """Precompute padded all_gather sizes and halo gather indices matching HaloExchange order."""
    is_dist = dist.is_initialized() and dist.get_world_size() > 1
    if not is_dist:
        return AllGatherPlan(
            rank=0,
            world_size=1,
            local_src_count=num_local_src,
            src_counts=[num_local_src],
            max_local_src=num_local_src,
            halo_global_idx=torch.empty(0, dtype=torch.long, device=device),
        )

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    src_counts: list[int] = [0] * world_size
    dist.all_gather_object(src_counts, int(num_local_src))
    max_local_src = max(src_counts)

    rank_offsets = [0]
    for c in src_counts[:-1]:
        rank_offsets.append(rank_offsets[-1] + c)
    my_offset = rank_offsets[rank]

    send_local_idx = comm_pattern.send_local_idx.detach().to(
        device=device, dtype=torch.long
    )
    send_global_ids = send_local_idx + my_offset
    send_offset_list = comm_pattern.send_offset.detach().cpu().tolist()
    total_sends = int(send_global_ids.numel())

    all_send_counts: list[int] = [0] * world_size
    dist.all_gather_object(all_send_counts, total_sends)
    max_sends = max(all_send_counts) if all_send_counts else 0

    all_send_offsets: list[list[int]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(all_send_offsets, [int(x) for x in send_offset_list])

    if max_sends > 0:
        padded_sends = torch.zeros(max_sends, dtype=torch.long, device=device)
        if total_sends > 0:
            padded_sends[:total_sends] = send_global_ids
        gathered_sends = [
            torch.empty(max_sends, dtype=torch.long, device=device)
            for _ in range(world_size)
        ]
        dist.all_gather(gathered_sends, padded_sends)

        recv_chunks = []
        for sender in range(world_size):
            s0 = int(all_send_offsets[sender][rank])
            s1 = int(all_send_offsets[sender][rank + 1])
            if s1 > s0:
                recv_chunks.append(gathered_sends[sender][s0:s1])
        if recv_chunks:
            halo_global_idx = torch.cat(recv_chunks, dim=0)
        else:
            halo_global_idx = torch.empty(0, dtype=torch.long, device=device)
    else:
        halo_global_idx = torch.empty(0, dtype=torch.long, device=device)

    assert halo_global_idx.numel() == int(comm_pattern.num_halo_vertices), (
        f"Rank {rank}: reconstructed {halo_global_idx.numel()} halo ids, "
        f"expected {comm_pattern.num_halo_vertices}"
    )

    return AllGatherPlan(
        rank=rank,
        world_size=world_size,
        local_src_count=num_local_src,
        src_counts=src_counts,
        max_local_src=max_local_src,
        halo_global_idx=halo_global_idx,
    )


class AllGatherHaloExchange:
    """Drop-in replacement for DGraph HaloExchange using padded dist.all_gather."""

    def __init__(self, plan: AllGatherPlan) -> None:
        self.plan = plan

    def __call__(self, x_local: torch.Tensor, comm_pattern) -> torch.Tensor:
        if self.plan.world_size == 1:
            return torch.empty(
                (0, x_local.shape[1]), dtype=x_local.dtype, device=x_local.device
            )

        feat_dim = x_local.shape[1]
        max_local = self.plan.max_local_src
        local_count = x_local.shape[0]

        if local_count < max_local:
            x_padded = torch.zeros(
                (max_local, feat_dim), dtype=x_local.dtype, device=x_local.device
            )
            x_padded[:local_count] = x_local
        else:
            x_padded = x_local.contiguous()

        gathered = [
            torch.empty(
                (max_local, feat_dim), dtype=x_local.dtype, device=x_local.device
            )
            for _ in range(self.plan.world_size)
        ]
        dist.all_gather(gathered, x_padded)

        x_global = torch.cat(
            [g[:c] for g, c in zip(gathered, self.plan.src_counts)], dim=0
        )
        return x_global[self.plan.halo_global_idx]


def build_allgather_graphcast(
    cfg,
    static_graph,
    num_local_grid: int,
    device: torch.device,
):
    """Instantiate DGraphCast with HaloExchange replaced by AllGatherHaloExchange."""
    from dist_utils import SingleProcessDummyCommunicator
    from model import DGraphCast

    class AllGatherGraphCast(DGraphCast):
        def __init__(self, model_cfg, graph, local_grid_count: int, dev: torch.device):
            super().__init__(model_cfg, SingleProcessDummyCommunicator())
            cps = graph.distributed_comm_patterns
            local_mesh_count = int(graph.mesh_graph_node_features.shape[0])

            g2m_plan = build_allgather_plan(cps.grid2mesh, local_grid_count, dev)
            mesh_plan = build_allgather_plan(cps.mesh, local_mesh_count, dev)
            m2g_plan = build_allgather_plan(cps.mesh2grid, local_mesh_count, dev)

            self.encoder.exchanger = AllGatherHaloExchange(g2m_plan)
            self.processor.exchanger = AllGatherHaloExchange(mesh_plan)
            self.decoder.exchanger = AllGatherHaloExchange(m2g_plan)
            self.allgather_plans = {
                "grid2mesh": g2m_plan,
                "mesh": mesh_plan,
                "mesh2grid": m2g_plan,
            }

    return AllGatherGraphCast(cfg, static_graph, num_local_grid, device)


# ---------------------------------------------------------------------------
# Helpers for NVSHMEM workspace sizing & distributed audit aggregation
# ---------------------------------------------------------------------------


def _ensure_nvshmem_workspace_for_graphcast(comm, static_graph, hidden_dim: int) -> None:
    """Size NVSHMEM symmetric memory workspace for GraphCast FP32 halo exchanges."""
    cps = static_graph.distributed_comm_patterns
    row_bytes = int(hidden_dim) * 4  # FP32
    max_bytes = 16 * 1024 * 1024
    for cp in (cps.grid2mesh, cps.mesh, cps.mesh2grid):
        recv_bytes = int(cp.recv_offset[-1].item()) * row_bytes
        send_off = cp.send_offset.tolist()
        remote_off = cp.put_forward_remote_offset.tolist()
        needed = recv_bytes
        for pe in range(len(send_off) - 1):
            cnt = int(send_off[pe + 1]) - int(send_off[pe])
            if cnt > 0:
                needed = max(needed, (int(remote_off[pe]) + cnt) * row_bytes)
        if needed > max_bytes:
            max_bytes = needed
    comm.ensure_workspace(max_bytes)


def _global_sum_int(val: int, device: torch.device) -> int:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return int(val)
    if dist.get_backend() == "nccl" and device.type == "cuda":
        t = torch.tensor([val], dtype=torch.int64, device=device)
    else:
        t = torch.tensor([val], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t.item())


def _global_gather_ints(val: int, world_size: int) -> list[int]:
    if not dist.is_initialized() or world_size == 1:
        return [int(val)]
    out: list[int] = [0] * world_size
    dist.all_gather_object(out, int(val))
    return [int(x) for x in out]


def assert_dgraph_matches_physicsnemo(
    method: str,
    static_graph,
    graph_info: dict,
    ref_part: ReferencePartitionStats,
    device: torch.device,
    model=None,
) -> dict:
    """Hard runtime assertions verifying DGraph / AllGather match PhysicsNeMo topology & partitions."""
    rank = ref_part.rank
    world_size = ref_part.world_size
    cps = static_graph.distributed_comm_patterns

    local_grid_nodes = int(graph_info["local_grid_nodes"])
    local_mesh_nodes = int(graph_info["local_mesh_nodes"])
    local_mesh_edges = int(static_graph.mesh_graph_edge_features.shape[0])
    local_g2m_edges = int(static_graph.grid2mesh_graph_edge_features.shape[0])
    local_m2g_edges = int(static_graph.mesh2grid_graph_edge_features.shape[0])

    assert local_grid_nodes == ref_part.local_grid_nodes, (
        f"[{method}] Rank {rank}: local_grid_nodes={local_grid_nodes} != "
        f"PhysicsNeMo {ref_part.local_grid_nodes}"
    )
    assert local_mesh_nodes == ref_part.local_mesh_nodes, (
        f"[{method}] Rank {rank}: local_mesh_nodes={local_mesh_nodes} != "
        f"PhysicsNeMo {ref_part.local_mesh_nodes}"
    )
    assert local_mesh_edges == ref_part.local_mesh_edges, (
        f"[{method}] Rank {rank}: local_mesh_edges={local_mesh_edges} != "
        f"PhysicsNeMo {ref_part.local_mesh_edges}"
    )
    assert local_g2m_edges == ref_part.local_g2m_edges, (
        f"[{method}] Rank {rank}: local_g2m_edges={local_g2m_edges} != "
        f"PhysicsNeMo {ref_part.local_g2m_edges}"
    )
    assert local_m2g_edges == ref_part.local_m2g_edges, (
        f"[{method}] Rank {rank}: local_m2g_edges={local_m2g_edges} != "
        f"PhysicsNeMo {ref_part.local_m2g_edges}"
    )
    assert int(cps.mesh.local_edge_list.shape[0]) == local_mesh_edges
    assert int(cps.grid2mesh.local_edge_list.shape[0]) == local_g2m_edges
    assert int(cps.mesh2grid.local_edge_list.shape[0]) == local_m2g_edges
    assert int(cps.mesh.num_local_vertices) == local_mesh_nodes
    assert int(cps.grid2mesh.num_local_vertices) == local_mesh_nodes
    assert int(cps.mesh2grid.num_local_vertices) == local_grid_nodes

    assert torch.equal(
        graph_info["local_grid_original_indices"].cpu(),
        ref_part.local_grid_global_ids,
    ), f"[{method}] Rank {rank}: local grid vertex IDs do not match PhysicsNeMo partition!"
    assert torch.equal(
        graph_info["local_mesh_original_indices"].cpu(),
        ref_part.local_mesh_global_ids,
    ), f"[{method}] Rank {rank}: local mesh vertex IDs do not match PhysicsNeMo partition!"

    if method == "allgather" and model is not None:
        assert model.allgather_plans["grid2mesh"].local_src_count == local_grid_nodes
        assert model.allgather_plans["mesh"].local_src_count == local_mesh_nodes
        assert model.allgather_plans["mesh2grid"].local_src_count == local_mesh_nodes

    global_mesh_edges = _global_sum_int(local_mesh_edges, device)
    global_g2m_edges = _global_sum_int(local_g2m_edges, device)
    global_m2g_edges = _global_sum_int(local_m2g_edges, device)

    assert global_mesh_edges == ref_part.global_mesh_edges, (
        f"[{method}] global mesh_edges={global_mesh_edges} != {ref_part.global_mesh_edges}"
    )
    assert global_g2m_edges == ref_part.global_g2m_edges, (
        f"[{method}] global g2m_edges={global_g2m_edges} != {ref_part.global_g2m_edges}"
    )
    assert global_m2g_edges == ref_part.global_m2g_edges, (
        f"[{method}] global m2g_edges={global_m2g_edges} != {ref_part.global_m2g_edges}"
    )

    return {
        "mesh_edges": global_mesh_edges,
        "g2m_edges": global_g2m_edges,
        "m2g_edges": global_m2g_edges,
        "local_grid_nodes_per_rank": _global_gather_ints(local_grid_nodes, world_size),
        "local_mesh_nodes_per_rank": _global_gather_ints(local_mesh_nodes, world_size),
        "local_mesh_edges_per_rank": _global_gather_ints(local_mesh_edges, world_size),
        "local_g2m_edges_per_rank": _global_gather_ints(local_g2m_edges, world_size),
        "local_m2g_edges_per_rank": _global_gather_ints(local_m2g_edges, world_size),
    }


def assert_physicsnemo_matches_reference(
    model,
    ref_part: ReferencePartitionStats,
    device: torch.device,
) -> dict:
    """Hard runtime assertions verifying PhysicsNeMo GraphCastNet matches canonical topology & partitions."""
    rank = ref_part.rank
    world_size = ref_part.world_size

    if world_size > 1:
        local_grid_nodes = int(
            model.g2m_graph.graph_partition.num_src_nodes_in_each_partition[rank]
        )
        local_mesh_nodes = int(model.mesh_ndata.shape[0])
        local_mesh_edges = int(model.mesh_edata.shape[0])
        local_g2m_edges = int(model.g2m_edata.shape[0])
        local_m2g_edges = int(model.m2g_edata.shape[0])

        assert local_mesh_nodes == int(
            model.mesh_graph.graph_partition.num_dst_nodes_in_each_partition[rank]
        )
        assert local_mesh_edges == int(model.mesh_graph.graph_partition.num_local_indices)
        assert local_g2m_edges == int(model.g2m_graph.graph_partition.num_local_indices)
        assert local_m2g_edges == int(model.m2g_graph.graph_partition.num_local_indices)
        assert torch.equal(
            model.g2m_graph.graph_partition.map_partitioned_src_ids_to_global.cpu(),
            ref_part.local_grid_global_ids,
        )
        assert torch.equal(
            model.mesh_graph.graph_partition.map_partitioned_dst_ids_to_global.cpu(),
            ref_part.local_mesh_global_ids,
        )
    else:
        local_grid_nodes = int(model.input_res[0]) * int(model.input_res[1])
        local_mesh_nodes = int(model.mesh_ndata.shape[0])
        local_mesh_edges = int(model.mesh_graph.edge_index.shape[1])
        local_g2m_edges = int(model.g2m_graph["g2m"].edge_index.shape[1])
        local_m2g_edges = int(model.m2g_graph["m2g"].edge_index.shape[1])

    assert local_grid_nodes == ref_part.local_grid_nodes, (
        f"[physicsnemo] Rank {rank}: local_grid_nodes={local_grid_nodes} != {ref_part.local_grid_nodes}"
    )
    assert local_mesh_nodes == ref_part.local_mesh_nodes, (
        f"[physicsnemo] Rank {rank}: local_mesh_nodes={local_mesh_nodes} != {ref_part.local_mesh_nodes}"
    )
    assert local_mesh_edges == ref_part.local_mesh_edges, (
        f"[physicsnemo] Rank {rank}: local_mesh_edges={local_mesh_edges} != {ref_part.local_mesh_edges}"
    )
    assert local_g2m_edges == ref_part.local_g2m_edges, (
        f"[physicsnemo] Rank {rank}: local_g2m_edges={local_g2m_edges} != {ref_part.local_g2m_edges}"
    )
    assert local_m2g_edges == ref_part.local_m2g_edges, (
        f"[physicsnemo] Rank {rank}: local_m2g_edges={local_m2g_edges} != {ref_part.local_m2g_edges}"
    )

    global_mesh_edges = _global_sum_int(local_mesh_edges, device)
    global_g2m_edges = _global_sum_int(local_g2m_edges, device)
    global_m2g_edges = _global_sum_int(local_m2g_edges, device)

    assert global_mesh_edges == ref_part.global_mesh_edges
    assert global_g2m_edges == ref_part.global_g2m_edges
    assert global_m2g_edges == ref_part.global_m2g_edges

    return {
        "mesh_edges": global_mesh_edges,
        "g2m_edges": global_g2m_edges,
        "m2g_edges": global_m2g_edges,
        "local_grid_nodes_per_rank": _global_gather_ints(local_grid_nodes, world_size),
        "local_mesh_nodes_per_rank": _global_gather_ints(local_mesh_nodes, world_size),
        "local_mesh_edges_per_rank": _global_gather_ints(local_mesh_edges, world_size),
        "local_g2m_edges_per_rank": _global_gather_ints(local_g2m_edges, world_size),
        "local_m2g_edges_per_rank": _global_gather_ints(local_m2g_edges, world_size),
    }


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def _collect_dgraph_audit(model, static_graph, verified: dict) -> dict:
    cps = static_graph.distributed_comm_patterns
    return {
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "mesh_edges": verified["mesh_edges"],
        "g2m_edges": verified["g2m_edges"],
        "m2g_edges": verified["m2g_edges"],
        "local_grid_nodes_rank0": verified["local_grid_nodes_per_rank"][0],
        "local_mesh_nodes_rank0": verified["local_mesh_nodes_per_rank"][0],
        "local_mesh_edges_rank0": verified["local_mesh_edges_per_rank"][0],
        "local_g2m_edges_rank0": verified["local_g2m_edges_per_rank"][0],
        "local_m2g_edges_rank0": verified["local_m2g_edges_per_rank"][0],
        "local_grid_nodes_per_rank": verified["local_grid_nodes_per_rank"],
        "local_mesh_nodes_per_rank": verified["local_mesh_nodes_per_rank"],
        "local_mesh_edges_per_rank": verified["local_mesh_edges_per_rank"],
        "local_g2m_edges_per_rank": verified["local_g2m_edges_per_rank"],
        "local_m2g_edges_per_rank": verified["local_m2g_edges_per_rank"],
        "num_halo_g2m_rank0": int(cps.grid2mesh.num_halo_vertices),
        "num_halo_mesh_rank0": int(cps.mesh.num_halo_vertices),
        "num_halo_m2g_rank0": int(cps.mesh2grid.num_halo_vertices),
    }


def run_dgraph_or_allgather(args: argparse.Namespace) -> dict:
    from graphcast_config import Config
    from model import DGraphCast
    from dist_utils import SingleProcessDummyCommunicator
    from DGraph.Communicator import Communicator

    common.disable_dgraph_timing_report()
    common.seed_everything(args.seed)

    has_dist_env = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    default_dist_backend = "nccl" if torch.cuda.is_available() else "gloo"
    if args.method == "dgraph":
        if args.backend == "nvshmem" and not torch.cuda.is_available():
            raise RuntimeError("NVSHMEM backend requires CUDA GPUs.")
        init_backend = "nccl" if args.backend == "nvshmem" else (
            args.backend if torch.cuda.is_available() else "gloo"
        )
    else:
        init_backend = default_dist_backend

    if has_dist_env:
        rank, world_size, local_rank = common.setup_distributed(backend=init_backend)
    else:
        rank, world_size, local_rank = 0, 1, 0
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    comm = None
    if args.method == "dgraph":
        if world_size == 1:
            comm = SingleProcessDummyCommunicator()
        else:
            if (
                args.backend == "nvshmem"
                and "DGRAPH_NVSHMEM_BUF_MB" in os.environ
                and "DGRAPH_NVSHMEM_WORKSPACE_MB" not in os.environ
            ):
                os.environ["DGRAPH_NVSHMEM_WORKSPACE_MB"] = os.environ[
                    "DGRAPH_NVSHMEM_BUF_MB"
                ]
            comm = Communicator.init_process_group(
                args.backend, ranks_per_graph=world_size
            )

    cfg = Config()
    cfg.model.mesh_level = args.mesh_level
    cfg.model.hidden_dim = args.hidden_dim
    cfg.model.processor_layers = args.processor_layers
    cfg.model.input_grid_dim = 73
    cfg.model.output_grid_dim = 73

    grid_res = (args.grid_lat, args.grid_lon)
    canonical = build_canonical_physicsnemo_graph_and_partitions(
        mesh_level=args.mesh_level,
        grid_res=grid_res,
        world_size=world_size,
        use_lat_lon_partitioning=args.use_lat_lon_partitioning,
    )
    ref_part = compute_physicsnemo_reference_partition(canonical, rank)
    static_graph, graph_info = build_dgraph_static_graph_from_physicsnemo(
        canonical=canonical,
        rank=rank,
        device=device,
    )
    in_data = torch.randn(
        1, graph_info["local_grid_nodes"], 73, dtype=torch.float32, device=device
    )

    if args.method == "dgraph" and args.backend == "nvshmem" and world_size > 1:
        _ensure_nvshmem_workspace_for_graphcast(comm, static_graph, args.hidden_dim)

    common.seed_everything(args.seed)
    if args.method == "dgraph":
        model = DGraphCast(cfg, comm).to(device).eval()
    else:
        model = build_allgather_graphcast(
            cfg, static_graph, num_local_grid=int(in_data.shape[1]), device=device
        ).to(device).eval()

    align_dgraphcast_finale_with_physicsnemo(model)
    verified = assert_dgraph_matches_physicsnemo(
        method=args.method,
        static_graph=static_graph,
        graph_info=graph_info,
        ref_part=ref_part,
        device=device,
        model=model,
    )
    audit = _collect_dgraph_audit(model, static_graph, verified)
    if args.method == "allgather":
        audit["allgather_max_local_grid"] = model.allgather_plans[
            "grid2mesh"
        ].max_local_src
        audit["allgather_max_local_mesh"] = model.allgather_plans["mesh"].max_local_src

    def _step(_idx: int) -> None:
        with torch.no_grad():
            _ = model(in_data, static_graph)

    effective_backend = (
        args.backend if args.method == "dgraph" else init_backend
    )
    res = common.benchmark_step_loop(
        _step,
        warmup=args.warmup,
        trials=args.trials,
        device=device,
    )

    return _finalize_and_save(
        args=args,
        effective_backend=effective_backend,
        rank=rank,
        world_size=world_size,
        res=res,
        audit=audit,
    )


def run_physicsnemo(args: argparse.Namespace) -> dict:
    ensure_physicsnemo_graphcast_importable()
    from physicsnemo.distributed import DistributedManager
    from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet

    common.seed_everything(args.seed)
    DistributedManager.initialize()
    dm = DistributedManager()
    rank = int(dm.rank)
    world_size = int(dm.world_size)
    device = dm.device

    grid_res = (args.grid_lat, args.grid_lon)
    model = GraphCastNet(
        mesh_level=args.mesh_level,
        multimesh=True,
        input_res=grid_res,
        input_dim_grid_nodes=73,
        input_dim_mesh_nodes=3,
        input_dim_edges=4,
        output_dim_grid_nodes=73,
        processor_type="MessagePassing",
        processor_layers=args.processor_layers,
        hidden_layers=1,
        hidden_dim=args.hidden_dim,
        aggregation="sum",
        activation_fn="silu",
        norm_type="LayerNorm",
        do_concat_trick=args.do_concat_trick,
        partition_size=world_size,
        partition_group_name=None,
        use_lat_lon_partitioning=args.use_lat_lon_partitioning,
        expect_partitioned_input=(world_size > 1),
        produce_aggregated_output=(world_size == 1),
        produce_aggregated_output_on_all_ranks=False,
    ).to(device).eval()

    if world_size > 1:
        local_grid_nodes = int(
            model.g2m_graph.graph_partition.num_src_nodes_in_each_partition[rank]
        )
        in_data = torch.randn(
            local_grid_nodes, 73, dtype=torch.float32, device=device
        )
    else:
        local_grid_nodes = grid_res[0] * grid_res[1]
        in_data = torch.randn(
            1, 73, grid_res[0], grid_res[1], dtype=torch.float32, device=device
        )

    canonical = build_canonical_physicsnemo_graph_and_partitions(
        mesh_level=args.mesh_level,
        grid_res=grid_res,
        world_size=world_size,
        use_lat_lon_partitioning=args.use_lat_lon_partitioning,
    )
    ref_part = compute_physicsnemo_reference_partition(canonical, rank)
    verified = assert_physicsnemo_matches_reference(
        model=model,
        ref_part=ref_part,
        device=device,
    )

    audit = {
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "mesh_edges": verified["mesh_edges"],
        "g2m_edges": verified["g2m_edges"],
        "m2g_edges": verified["m2g_edges"],
        "local_grid_nodes_rank0": verified["local_grid_nodes_per_rank"][0],
        "local_mesh_nodes_rank0": verified["local_mesh_nodes_per_rank"][0],
        "local_mesh_edges_rank0": verified["local_mesh_edges_per_rank"][0],
        "local_g2m_edges_rank0": verified["local_g2m_edges_per_rank"][0],
        "local_m2g_edges_rank0": verified["local_m2g_edges_per_rank"][0],
        "local_grid_nodes_per_rank": verified["local_grid_nodes_per_rank"],
        "local_mesh_nodes_per_rank": verified["local_mesh_nodes_per_rank"],
        "local_mesh_edges_per_rank": verified["local_mesh_edges_per_rank"],
        "local_g2m_edges_per_rank": verified["local_g2m_edges_per_rank"],
        "local_m2g_edges_per_rank": verified["local_m2g_edges_per_rank"],
        "do_concat_trick": bool(args.do_concat_trick),
        "use_lat_lon_partitioning": bool(args.use_lat_lon_partitioning),
        "expect_partitioned_input": bool(world_size > 1),
        "produce_aggregated_output": bool(world_size == 1),
    }

    def _step(_idx: int) -> None:
        with torch.no_grad():
            _ = model(in_data)

    effective_backend = (
        dist.get_backend()
        if dist.is_initialized()
        else ("nccl" if torch.cuda.is_available() else "gloo")
    )
    res = common.benchmark_step_loop(
        _step,
        warmup=args.warmup,
        trials=args.trials,
        device=device,
    )

    return _finalize_and_save(
        args=args,
        effective_backend=effective_backend,
        rank=rank,
        world_size=world_size,
        res=res,
        audit=audit,
    )


def _finalize_and_save(
    args: argparse.Namespace,
    effective_backend: str,
    rank: int,
    world_size: int,
    res: dict,
    audit: dict,
) -> dict:
    num_grid_points = int(args.grid_lat) * int(args.grid_lon)
    timing = res["timing"]
    p50_ms: Optional[float] = timing["p50_ms"]
    throughput = (
        (num_grid_points / (p50_ms / 1000.0))
        if (p50_ms is not None and p50_ms > 0)
        else None
    )

    payload = {
        "benchmark": "graphcast_inference_compare",
        "method": args.method,
        "backend": effective_backend,
        "world_size": world_size,
        "oom": res["oom"],
        "oom_per_rank": res["oom_per_rank"],
        "p50_ms": p50_ms,
        "p95_ms": timing["p95_ms"],
        "mean_ms": timing["mean_ms"],
        "std_ms": timing["std_ms"],
        "trials_ms": timing["trials_ms"],
        "throughput_grid_pts_per_sec": throughput,
        "max_peak_memory_gb": res["max_peak_memory_gb"],
        "max_peak_memory_bytes": res["max_peak_memory_bytes"],
        "peak_memory_bytes_per_rank": res["peak_memory_bytes_per_rank"],
        "config": {
            "method": args.method,
            "backend": effective_backend,
            "world_size": world_size,
            "mesh_level": args.mesh_level,
            "input_res": [args.grid_lat, args.grid_lon],
            "hidden_dim": args.hidden_dim,
            "processor_layers": args.processor_layers,
            "input_dim_grid_nodes": 73,
            "output_dim_grid_nodes": 73,
            "dtype": "float32",
            "warmup": args.warmup,
            "trials": args.trials,
            "do_concat_trick": args.do_concat_trick,
            "use_lat_lon_partitioning": args.use_lat_lon_partitioning,
            "seed": args.seed,
        },
        "audit": audit,
        "metadata": common.collect_metadata(),
    }

    if rank == 0:
        out_name = (
            f"graphcast_{args.method}_{effective_backend}"
            f"_W{world_size}_L{args.mesh_level}_H{args.hidden_dim}_P{args.processor_layers}.json"
        )
        out_path = Path(args.output_dir) / out_name
        common.write_result(out_path, payload)
        if res["oom"]:
            print(
                f"[graphcast_compare] method={args.method} backend={effective_backend} "
                f"W={world_size} L={args.mesh_level} H={args.hidden_dim} P={args.processor_layers}: OOM",
                flush=True,
            )
        else:
            print(
                f"[graphcast_compare] method={args.method} backend={effective_backend} "
                f"W={world_size} L={args.mesh_level} H={args.hidden_dim} P={args.processor_layers}: "
                f"p50={p50_ms:.2f}ms p95={timing['p95_ms']:.2f}ms "
                f"throughput={throughput:.1f} grid-pts/s "
                f"peak_mem={res['max_peak_memory_gb']:.3f} GiB "
                f"params={audit['num_parameters']}",
                flush=True,
            )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return payload


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GraphCast L6 inference benchmark comparison: DGraph vs PhysicsNeMo vs AllGather."
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=("dgraph", "physicsnemo", "allgather"),
        help="Implementation to benchmark.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        choices=("nccl", "nvshmem"),
        help="Communication backend for dgraph ('nccl' or 'nvshmem').",
    )
    parser.add_argument("--mesh_level", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--processor_layers", type=int, default=16)
    parser.add_argument("--grid_lat", type=int, default=721)
    parser.add_argument("--grid_lon", type=int, default=1440)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument(
        "--do_concat_trick",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="PhysicsNeMo do_concat_trick flag (default False to match DGraphCast).",
    )
    parser.add_argument(
        "--use_lat_lon_partitioning",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="PhysicsNeMo use_lat_lon_partitioning flag (default True).",
    )
    parser.add_argument(
        "--partition_dir",
        type=str,
        default=str(_GRAPHCAST_DIR / "partitions"),
        help="Directory containing cached METIS mesh partitions.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(_BASELINES_DIR / "results" / "graphcast"),
        help="Directory for output benchmark JSON files.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.method == "physicsnemo":
        run_physicsnemo(args)
    else:
        run_dgraph_or_allgather(args)


if __name__ == "__main__":
    main()
