"""CPU smoke & parity test for DGraphCast, PhysicsNeMo GraphCastNet, and AllGatherGraphCast.

Runs on CPU (single-process + 2-rank Gloo) with small mesh/grid dimensions to verify:
1. DGraphCast, PhysicsNeMo GraphCastNet, and AllGatherGraphCast instantiate and run forward cleanly.
2. Model audit (parameter & edge counts) for DGraphCast vs. PhysicsNeMo GraphCastNet.
3. Exact output parity (atol=1e-4, rtol=1e-3) between DGraphCast and AllGatherGraphCast
   on both world_size=1 and distributed world_size=2 (Gloo), and against W=1 reference.

Usage (from repo root):
  source experiments/tmlr_baselines/env_baselines.sh
  GLOO_SOCKET_IFNAME=lo python experiments/tmlr_baselines/graphcast/test_graphcast_cpu.py
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_THIS_DIR = Path(__file__).resolve().parent
_BASELINES_DIR = _THIS_DIR.parent
_REPO_ROOT = _BASELINES_DIR.parent.parent
_GRAPHCAST_DIR = _REPO_ROOT / "experiments" / "GraphCast"

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(_BASELINES_DIR))
if str(_GRAPHCAST_DIR) not in sys.path:
    sys.path.insert(0, str(_GRAPHCAST_DIR))

import bench_graphcast_compare as bgc  # noqa: E402
import common  # noqa: E402


def _patch_comm_map_for_cpu() -> None:
    """DGraph.distributed.commInfo.compute_comm_map calls .cuda() unconditionally; patch for CPU tests."""
    if torch.cuda.is_available():
        return
    import DGraph.distributed.commInfo as comm_info

    def _cpu_compute_comm_map(send_offset: torch.Tensor, world_size: int) -> torch.Tensor:
        send_counts = (send_offset[1:] - send_offset[:-1]).detach().cpu().long()
        if dist.is_initialized() and world_size > 1:
            comm_map_list = [
                torch.zeros(world_size, dtype=torch.long) for _ in range(world_size)
            ]
            dist.all_gather(comm_map_list, send_counts)
            return torch.stack(comm_map_list)
        return send_counts.unsqueeze(0)

    comm_info.compute_comm_map = _cpu_compute_comm_map


class GlooHaloCommunicator:
    """CPU/Gloo communicator implementing HaloExchange's put() contract for CPU parity tests.

    PyTorch's Gloo backend does not support unequal-sized dist.all_to_all / all_to_all_single,
    so we exchange send slices via padded dist.all_gather and unpack in exact (src_rank, slot) order.
    """

    def __init__(self) -> None:
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self.backend = "gloo_test"

    def get_rank(self) -> int:
        return self._rank

    def get_world_size(self) -> int:
        return self._world_size

    def barrier(self) -> None:
        dist.barrier()

    def alloc_buffer(
        self, size: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def put(
        self,
        send_buffer: torch.Tensor,
        recv_buffer: torch.Tensor,
        send_offsets: torch.Tensor,
        recv_offsets: torch.Tensor,
        remote_offsets=None,
    ) -> None:
        _ = recv_offsets, remote_offsets
        if self._world_size == 1:
            recv_buffer.copy_(send_buffer)
            return

        feat_dim = send_buffer.shape[1] if send_buffer.ndim == 2 else 1
        send_2d = send_buffer.reshape(-1, feat_dim).contiguous()
        send_off_list = [int(x) for x in send_offsets.detach().cpu().tolist()]
        total_send = int(send_off_list[-1])

        all_send_offs: list[list[int]] = [None] * self._world_size  # type: ignore[list-item]
        dist.all_gather_object(all_send_offs, send_off_list)
        max_send = max(int(o[-1]) for o in all_send_offs)

        if max_send == 0:
            return

        padded = torch.zeros(
            (max_send, feat_dim), dtype=send_buffer.dtype, device=send_buffer.device
        )
        if total_send > 0:
            padded[:total_send] = send_2d

        gathered = [
            torch.empty_like(padded) for _ in range(self._world_size)
        ]
        dist.all_gather(gathered, padded)

        chunks = []
        for src in range(self._world_size):
            s0 = int(all_send_offs[src][self._rank])
            s1 = int(all_send_offs[src][self._rank + 1])
            if s1 > s0:
                chunks.append(gathered[src][s0:s1])

        if chunks:
            received = torch.cat(chunks, dim=0)
            recv_buffer.copy_(received.view(recv_buffer.shape))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_single_process_and_audit() -> None:
    from dist_utils import SingleProcessDummyCommunicator
    from graphcast_config import Config
    from model import DGraphCast

    _patch_comm_map_for_cpu()
    common.disable_dgraph_timing_report()
    bgc.ensure_physicsnemo_graphcast_importable()
    from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet

    mesh_level = 2
    hidden_dim = 16
    processor_layers = 4
    grid_res = (32, 64)
    in_channels = 73
    out_channels = 73
    device = torch.device("cpu")

    cfg = Config()
    cfg.model.mesh_level = mesh_level
    cfg.model.hidden_dim = hidden_dim
    cfg.model.processor_layers = processor_layers
    cfg.model.input_grid_dim = in_channels
    cfg.model.output_grid_dim = out_channels

    canonical = bgc.build_canonical_physicsnemo_graph_and_partitions(
        mesh_level=mesh_level,
        grid_res=grid_res,
        world_size=1,
        use_lat_lon_partitioning=True,
    )
    ref_part = bgc.compute_physicsnemo_reference_partition(canonical, rank=0)
    static_graph, graph_info = bgc.build_dgraph_static_graph_from_physicsnemo(
        canonical=canonical,
        rank=0,
        device=device,
    )

    x_grid = torch.randn(1, graph_info["local_grid_nodes"], in_channels, device=device)

    common.seed_everything(42)
    dgraph_model = DGraphCast(cfg, SingleProcessDummyCommunicator()).eval()
    bgc.align_dgraphcast_finale_with_physicsnemo(dgraph_model)

    common.seed_everything(42)
    ag_model = bgc.build_allgather_graphcast(
        cfg, static_graph, num_local_grid=x_grid.shape[1], device=device
    ).eval()
    bgc.align_dgraphcast_finale_with_physicsnemo(ag_model)

    dg_verified = bgc.assert_dgraph_matches_physicsnemo(
        method="dgraph",
        static_graph=static_graph,
        graph_info=graph_info,
        ref_part=ref_part,
        device=device,
        model=dgraph_model,
    )
    ag_verified = bgc.assert_dgraph_matches_physicsnemo(
        method="allgather",
        static_graph=static_graph,
        graph_info=graph_info,
        ref_part=ref_part,
        device=device,
        model=ag_model,
    )

    with torch.no_grad():
        y_dg = dgraph_model(x_grid, static_graph)
        y_ag = ag_model(x_grid, static_graph)

    assert y_dg.shape == (grid_res[0] * grid_res[1], out_channels)
    assert torch.isfinite(y_dg).all()
    assert torch.allclose(y_dg, y_ag, atol=1e-6, rtol=1e-6)

    pn_model = GraphCastNet(
        mesh_level=mesh_level,
        multimesh=True,
        input_res=grid_res,
        input_dim_grid_nodes=in_channels,
        input_dim_mesh_nodes=3,
        input_dim_edges=4,
        output_dim_grid_nodes=out_channels,
        processor_type="MessagePassing",
        processor_layers=processor_layers,
        hidden_layers=1,
        hidden_dim=hidden_dim,
        aggregation="sum",
        activation_fn="silu",
        norm_type="LayerNorm",
        do_concat_trick=False,
        partition_size=1,
    ).eval()
    pn_verified = bgc.assert_physicsnemo_matches_reference(
        model=pn_model,
        ref_part=ref_part,
        device=device,
    )

    x_pn = torch.randn(1, in_channels, grid_res[0], grid_res[1], device=device)
    with torch.no_grad():
        y_pn = pn_model(x_pn)

    assert y_pn.shape == (1, out_channels, grid_res[0], grid_res[1])
    assert torch.isfinite(y_pn).all()

    dg_params = sum(p.numel() for p in dgraph_model.parameters())
    ag_params = sum(p.numel() for p in ag_model.parameters())
    pn_params = sum(p.numel() for p in pn_model.parameters())
    assert dg_params == pn_params, f"Param mismatch: DGraph={dg_params} vs PhysicsNeMo={pn_params}"
    assert ag_params == pn_params, f"Param mismatch: AllGather={ag_params} vs PhysicsNeMo={pn_params}"
    assert dg_verified == pn_verified
    assert ag_verified == pn_verified

    dg_edges = (
        dg_verified["mesh_edges"],
        dg_verified["g2m_edges"],
        dg_verified["m2g_edges"],
    )
    pn_edges = (
        pn_verified["mesh_edges"],
        pn_verified["g2m_edges"],
        pn_verified["m2g_edges"],
    )
    print(
        f"[test_single_process] PASS | L={mesh_level} H={hidden_dim} P={processor_layers} "
        f"grid={grid_res} | DGraph params={dg_params} edges(mesh,g2m,m2g)={dg_edges} | "
        f"PhysicsNeMo params={pn_params} edges(mesh,g2m,m2g)={pn_edges}",
        flush=True,
    )


def _dist_parity_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

    bgc.ensure_physicsnemo_graphcast_importable()
    from physicsnemo.distributed import DistributedManager
    from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet

    DistributedManager.initialize()
    try:
        from dist_utils import SingleProcessDummyCommunicator
        from graphcast_config import Config
        from model import DGraphCast

        _patch_comm_map_for_cpu()
        common.disable_dgraph_timing_report()

        mesh_level = 2
        hidden_dim = 64
        processor_layers = 4
        grid_res = (32, 64)
        in_channels = 73
        out_channels = 73
        seed = 123
        device = torch.device("cpu")

        cfg = Config()
        cfg.model.mesh_level = mesh_level
        cfg.model.hidden_dim = hidden_dim
        cfg.model.processor_layers = processor_layers
        cfg.model.input_grid_dim = in_channels
        cfg.model.output_grid_dim = out_channels

        canonical = bgc.build_canonical_physicsnemo_graph_and_partitions(
            mesh_level=mesh_level,
            grid_res=grid_res,
            world_size=world_size,
            use_lat_lon_partitioning=True,
        )
        ref_part = bgc.compute_physicsnemo_reference_partition(canonical, rank)
        static_graph, graph_info = bgc.build_dgraph_static_graph_from_physicsnemo(
            canonical=canonical,
            rank=rank,
            device=device,
        )
        local_grid_orig_idx = static_graph.local_grid_original_indices.long()

        common.seed_everything(seed)
        canonical_input = torch.randn(grid_res[0] * grid_res[1], in_channels)
        dist_input = canonical_input[local_grid_orig_idx].unsqueeze(0)

        gloo_comm = GlooHaloCommunicator()
        common.seed_everything(seed)
        dg_dist = DGraphCast(cfg, gloo_comm).eval()
        bgc.align_dgraphcast_finale_with_physicsnemo(dg_dist)

        common.seed_everything(seed)
        ag_dist = bgc.build_allgather_graphcast(
            cfg, static_graph, num_local_grid=int(dist_input.shape[1]), device=device
        ).eval()
        bgc.align_dgraphcast_finale_with_physicsnemo(ag_dist)

        dg_verified = bgc.assert_dgraph_matches_physicsnemo(
            method="dgraph",
            static_graph=static_graph,
            graph_info=graph_info,
            ref_part=ref_part,
            device=device,
            model=dg_dist,
        )
        ag_verified = bgc.assert_dgraph_matches_physicsnemo(
            method="allgather",
            static_graph=static_graph,
            graph_info=graph_info,
            ref_part=ref_part,
            device=device,
            model=ag_dist,
        )

        # Also instantiate distributed PhysicsNeMo GraphCastNet and verify exact partition & param parity.
        pn_dist = GraphCastNet(
            mesh_level=mesh_level,
            multimesh=True,
            input_res=grid_res,
            input_dim_grid_nodes=in_channels,
            input_dim_mesh_nodes=3,
            input_dim_edges=4,
            output_dim_grid_nodes=out_channels,
            processor_type="MessagePassing",
            processor_layers=processor_layers,
            hidden_layers=1,
            hidden_dim=hidden_dim,
            aggregation="sum",
            activation_fn="silu",
            norm_type="LayerNorm",
            do_concat_trick=False,
            partition_size=world_size,
            partition_group_name=None,
            use_lat_lon_partitioning=True,
            expect_partitioned_input=True,
            produce_aggregated_output=False,
            produce_aggregated_output_on_all_ranks=False,
        ).eval()
        pn_verified = bgc.assert_physicsnemo_matches_reference(
            model=pn_dist,
            ref_part=ref_part,
            device=device,
        )
        assert dg_verified == pn_verified
        assert ag_verified == pn_verified

        dg_params = sum(p.numel() for p in dg_dist.parameters())
        pn_params = sum(p.numel() for p in pn_dist.parameters())
        assert dg_params == pn_params, f"Param mismatch: DGraph={dg_params} vs PhysicsNeMo={pn_params}"

        with torch.no_grad():
            y_dg_dist = dg_dist(dist_input, static_graph)
            y_ag_dist = ag_dist(dist_input, static_graph)
            if dist.get_backend() != "gloo":
                y_pn_dist = pn_dist(dist_input.squeeze(0))
                assert y_pn_dist.shape == (ref_part.local_grid_nodes, out_channels)
                assert torch.isfinite(y_pn_dist).all()

        assert torch.allclose(y_dg_dist, y_ag_dist, atol=1e-4, rtol=1e-3), (
            f"Rank {rank}: DGraphCast vs AllGatherGraphCast mismatch, "
            f"max_diff={(y_dg_dist - y_ag_dist).abs().max().item()}"
        )

        # Verify against W=1 reference on the exact same canonical PhysicsNeMo topology.
        ref_canonical = bgc.build_canonical_physicsnemo_graph_and_partitions(
            mesh_level=mesh_level,
            grid_res=grid_res,
            world_size=1,
            use_lat_lon_partitioning=True,
        )
        ref_static, _ = bgc.build_dgraph_static_graph_from_physicsnemo(
            canonical=ref_canonical,
            rank=0,
            device=device,
        )
        ref_orig_idx = ref_static.local_grid_original_indices.long()
        ref_input = canonical_input[ref_orig_idx].unsqueeze(0)

        common.seed_everything(seed)
        dg_ref = DGraphCast(cfg, SingleProcessDummyCommunicator()).eval()
        bgc.align_dgraphcast_finale_with_physicsnemo(dg_ref)
        with torch.no_grad():
            y_ref = dg_ref(ref_input, ref_static)

        y_ref_orig = torch.zeros_like(y_ref)
        y_ref_orig[ref_orig_idx] = y_ref
        expected_local = y_ref_orig[local_grid_orig_idx]

        max_diff_dg_ag = float((y_dg_dist - y_ag_dist).abs().max().item())
        max_diff_dg_ref = float((y_dg_dist - expected_local).abs().max().item())
        max_diff_ag_ref = float((y_ag_dist - expected_local).abs().max().item())

        assert torch.allclose(y_dg_dist, expected_local, atol=1e-4, rtol=1e-3), (
            f"Rank {rank}: DGraphCast W={world_size} vs W=1 mismatch: {max_diff_dg_ref}"
        )
        assert torch.allclose(y_ag_dist, expected_local, atol=1e-4, rtol=1e-3), (
            f"Rank {rank}: AllGatherGraphCast W={world_size} vs W=1 mismatch: {max_diff_ag_ref}"
        )

        stats = [None] * world_size
        dist.all_gather_object(
            stats,
            (
                rank,
                int(dist_input.shape[1]),
                int(static_graph.mesh_graph_node_features.shape[0]),
                int(static_graph.mesh_graph_edge_features.shape[0]),
                int(static_graph.grid2mesh_graph_edge_features.shape[0]),
                int(static_graph.mesh2grid_graph_edge_features.shape[0]),
                int(static_graph.distributed_comm_patterns.grid2mesh.num_halo_vertices),
                int(static_graph.distributed_comm_patterns.mesh.num_halo_vertices),
                int(static_graph.distributed_comm_patterns.mesh2grid.num_halo_vertices),
                max_diff_dg_ag,
                max_diff_dg_ref,
                max_diff_ag_ref,
            ),
        )
        if rank == 0:
            print(
                f"[test_distributed_parity W={world_size} L={mesh_level} H={hidden_dim} P={processor_layers}] "
                f"PASS | params={dg_params} global_edges=({dg_verified['mesh_edges']}, "
                f"{dg_verified['g2m_edges']}, {dg_verified['m2g_edges']}) | "
                f"per-rank (rank, grid, mesh, mesh_e, g2m_e, m2g_e, halo_g2m, halo_mesh, halo_m2g, "
                f"max|dg-ag|, max|dg-ref|, max|ag-ref|): {stats}",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def test_distributed_parity() -> None:
    port = _find_free_port()
    mp.spawn(_dist_parity_worker, args=(2, port), nprocs=2, join=True)


def main() -> None:
    test_single_process_and_audit()
    test_distributed_parity()
    print("[test_graphcast_cpu] ALL TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
