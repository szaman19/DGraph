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
"""NVSHMEM communication backend for DGraph.

Supports two execution paths:
1. **PyTorch SymmetricMemory + NVSHMEM host API (default for ``HaloExchange``)**:
   Bootstraps NVSHMEM over ``torch.distributed`` (UID bootstrap via PyTorch's
   ``_symmetric_memory`` NVSHMEM backend — no MPI required), maintains a
   double-buffered symmetric receive workspace, and executes one-sided
   ``nvshmemx_putmem_nbi_on_stream`` + ``nvshmemx_barrier_all_on_stream`` using
   ``CommunicationPattern.put_forward_remote_offset`` /
   ``put_backward_remote_offset``.
2. **Legacy ``DGraph.torch_nvshmem_p2p`` C++/CUDA extension (optional)**:
   Used only if the caller invokes legacy edge-level ``gather()`` /
   ``scatter()`` or explicitly passes ``use_legacy_p2p=True``.
"""
import ctypes
import glob
import os
from typing import Optional, Tuple
import warnings

import torch
import torch.distributed as dist
from torch.autograd import Function

from DGraph.distributed.Engine import BackendEngine

try:
    import DGraph.torch_nvshmem_p2p as nvshmem  # type: ignore
except ImportError:
    nvshmem = None

try:
    import torch.distributed._symmetric_memory as symm_mem
except ImportError:
    symm_mem = None


def _load_nvshmem_host_lib() -> ctypes.CDLL:
    """Locate and bind the in-process ``libnvshmem_host.so.3`` shared library."""
    lib = None
    try:
        import nvidia.nvshmem as nvs_pkg

        base = list(nvs_pkg.__path__)[0]
        candidates = sorted(glob.glob(os.path.join(base, "lib", "libnvshmem_host.so*")))
        if candidates:
            lib = ctypes.CDLL(candidates[0])
    except Exception:
        lib = None

    if lib is None:
        for name in ("libnvshmem_host.so.3", "libnvshmem_host.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue

    if lib is None:
        raise RuntimeError(
            "Could not load libnvshmem_host.so. Ensure PyTorch with bundled "
            "nvidia-nvshmem-cu* or system NVSHMEM is on LD_LIBRARY_PATH."
        )

    # Explicitly bind 64-bit pointer/size argtypes (essential on aarch64/x86_64).
    lib.nvshmemx_putmem_nbi_on_stream.argtypes = [
        ctypes.c_void_p,  # dest (symmetric ptr)
        ctypes.c_void_p,  # source (local GPU ptr)
        ctypes.c_size_t,  # nelems (bytes)
        ctypes.c_int,     # pe (target rank)
        ctypes.c_void_p,  # cudaStream_t
    ]
    lib.nvshmemx_putmem_nbi_on_stream.restype = None

    lib.nvshmemx_barrier_all_on_stream.argtypes = [ctypes.c_void_p]
    lib.nvshmemx_barrier_all_on_stream.restype = None

    lib.nvshmem_barrier_all.argtypes = []
    lib.nvshmem_barrier_all.restype = None

    lib.nvshmem_my_pe.argtypes = []
    lib.nvshmem_my_pe.restype = ctypes.c_int

    lib.nvshmem_n_pes.argtypes = []
    lib.nvshmem_n_pes.restype = ctypes.c_int

    return lib


def _require_legacy_nvshmem():
    if nvshmem is None:
        raise RuntimeError(
            "Legacy DGraph.torch_nvshmem_p2p extension is not built "
            "(DGRAPH_ENABLE_NVSHMEM=OFF). Use HaloExchange (put) instead, "
            "which runs on PyTorch SymmetricMemory NVSHMEM."
        )


def _nvshmmem_gather(send_tensor, indices, rank_mappings):
    _require_legacy_nvshmem()
    bs = send_tensor.shape[0]
    num_input_rows = send_tensor.shape[1]
    num_output_rows = indices.shape[1]
    num_features = send_tensor.shape[2]

    num_elem = bs * num_output_rows * num_features
    gathered_tensor = nvshmem.NVSHMEMP2P.allocate_symmetric_memory(
        num_elem, send_tensor.device.index
    )
    gathered_tensor.fill_(0).float()
    gathered_tensor = gathered_tensor.reshape((bs, num_output_rows, num_features))

    nvshmem_send_tensor = nvshmem.NVSHMEMP2P.clone_tensor(send_tensor)

    nvshmem.NVSHMEMP2P.dist_get(
        nvshmem_send_tensor,
        gathered_tensor,
        indices,
        rank_mappings,
        bs,
        num_input_rows,
        num_features,
        num_output_rows,
    )
    return gathered_tensor


def _nvshmem_scatter(input_tensor, indices, rank_mappings, num_output_rows):
    _require_legacy_nvshmem()
    bs = input_tensor.shape[0]
    num_input_rows = input_tensor.shape[1]
    num_features = input_tensor.shape[2]
    device = input_tensor.device

    num_elem = num_output_rows * num_features
    scattered_tensor = nvshmem.NVSHMEMP2P.allocate_symmetric_memory(
        num_elem, device.index
    )[: num_output_rows * num_features].reshape((bs, num_output_rows, num_features))
    scattered_tensor.zero_()

    cur_rank = nvshmem.NVSHMEMP2P.get_rank()
    indices = indices % num_output_rows
    local_send_tensor = input_tensor[rank_mappings == cur_rank].unsqueeze(0)
    local_indices = (
        indices[rank_mappings == cur_rank]
        .unsqueeze(0)
        .unsqueeze(-1)
        .expand(1, -1, num_features)
    )
    scattered_tensor.scatter_add_(1, local_indices, local_send_tensor)
    nvshmem.NVSHMEMP2P.dist_put(
        input_tensor,
        scattered_tensor,
        indices,
        rank_mappings,
        bs,
        num_input_rows,
        num_features,
        num_output_rows,
    )

    torch.cuda.synchronize()
    return scattered_tensor


class NVSHMEMGatherFunction(Function):
    @staticmethod
    def forward(ctx, send_tensor, indices, rank_mappings):
        ctx.save_for_backward(indices, rank_mappings)
        num_rows = indices.shape[1]
        ctx.num_rows = num_rows
        return _nvshmmem_gather(send_tensor, indices, rank_mappings)

    @staticmethod
    def backward(ctx, grad_output):
        indices, rank_mappings = ctx.saved_tensors
        num_output_rows = ctx.num_rows
        input_grad = _nvshmem_scatter(
            grad_output, indices, rank_mappings, num_output_rows
        )
        return input_grad, None, None


class NVSHMEMScatterFunction(Function):
    @staticmethod
    def forward(ctx, input_tensor, indices, rank_mappings, num_output_rows):
        ctx.save_for_backward(indices, rank_mappings)
        return _nvshmem_scatter(
            input_tensor, indices, rank_mappings, num_output_rows
        )

    @staticmethod
    def backward(ctx, grad_output):
        _require_legacy_nvshmem()
        nvshmem.register_memory(grad_output)
        indices, rank_mappings = ctx.saved_tensors
        input_grad = _nvshmmem_gather(grad_output, indices, rank_mappings)
        nvshmem.deregister_memory(grad_output)
        return input_grad, None, None, None


class NVSHMEMBackendEngine(BackendEngine):
    _is_initialized = False
    _mode: Optional[str] = None  # "symm_mem" or "legacy_p2p"
    _rank = -1
    _world_size = -1
    _ranks_per_graph = -1
    _nvshmem_p2p_obj = None
    _partition_size = -1
    _local_rank = -1
    _partition_num = -1
    _device: Optional[torch.device] = None
    _lib = None
    _workspaces: list[torch.Tensor] = []
    _workspace_hdls: list = []
    _workspace_bytes: int = 0
    _put_epoch: int = 0

    def __init__(self, ranks_per_graph=-1, *args, **kwargs):
        if not NVSHMEMBackendEngine._is_initialized:
            self.init_process_group(ranks_per_graph=ranks_per_graph, *args, **kwargs)

    def init_process_group(
        self,
        ranks_per_graph: int = -1,
        use_legacy_p2p: bool = False,
        workspace_bytes: Optional[int] = None,
        *args,
        **kwargs,
    ):
        if NVSHMEMBackendEngine._is_initialized:
            return

        if use_legacy_p2p or (
            (symm_mem is None or not symm_mem.is_nvshmem_available())
            and nvshmem is not None
        ):
            _require_legacy_nvshmem()
            nvshmem.NVSHMEMP2P.init()
            NVSHMEMBackendEngine._mode = "legacy_p2p"
            NVSHMEMBackendEngine._rank = nvshmem.NVSHMEMP2P.get_rank()
            NVSHMEMBackendEngine._world_size = nvshmem.NVSHMEMP2P.get_world_size()
            NVSHMEMBackendEngine._nvshmem_p2p_obj = nvshmem.NVSHMEMP2P
        else:
            if symm_mem is None or not symm_mem.is_nvshmem_available():
                raise RuntimeError(
                    "NVSHMEM is unavailable: PyTorch SymmetricMemory NVSHMEM "
                    "backend is not available and legacy torch_nvshmem_p2p is not built."
                )
            if "LOCAL_RANK" in os.environ:
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl", *args, **kwargs)

            rank = dist.get_rank()
            world_size = dist.get_world_size()
            local_rank = int(
                os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count()))
            )
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")

            if workspace_bytes is None:
                ws_mb = int(os.environ.get("DGRAPH_NVSHMEM_WORKSPACE_MB", "256"))
                workspace_bytes = max(4096, ws_mb * 1024 * 1024)

            if "NVSHMEM_SYMMETRIC_SIZE" not in os.environ:
                # Double-buffered workspace plus headroom for NVSHMEM internal state.
                min_heap = max(
                    1024 * 1024 * 1024, 2 * int(workspace_bytes) + 512 * 1024 * 1024
                )
                os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(min_heap)

            symm_mem.set_backend("NVSHMEM")

            NVSHMEMBackendEngine._mode = "symm_mem"
            NVSHMEMBackendEngine._rank = rank
            NVSHMEMBackendEngine._world_size = world_size
            NVSHMEMBackendEngine._device = device
            NVSHMEMBackendEngine._put_epoch = 0
            NVSHMEMBackendEngine._allocate_workspaces(workspace_bytes)
            NVSHMEMBackendEngine._lib = _load_nvshmem_host_lib()

            pe = NVSHMEMBackendEngine._lib.nvshmem_my_pe()
            npes = NVSHMEMBackendEngine._lib.nvshmem_n_pes()
            if pe != rank or npes != world_size:
                warnings.warn(
                    f"NVSHMEM PE/npes ({pe}/{npes}) differs from torch.distributed "
                    f"rank/world_size ({rank}/{world_size})."
                )

        NVSHMEMBackendEngine._is_initialized = True
        if ranks_per_graph > 0:
            assert (
                NVSHMEMBackendEngine._world_size % ranks_per_graph == 0
            ), "World size not divisible by ranks per graph"
            NVSHMEMBackendEngine._ranks_per_graph = ranks_per_graph
            NVSHMEMBackendEngine._partition_size = ranks_per_graph
            NVSHMEMBackendEngine._local_rank = (
                NVSHMEMBackendEngine._rank % ranks_per_graph
            )
            NVSHMEMBackendEngine._partition_num = (
                NVSHMEMBackendEngine._rank // ranks_per_graph
            )
        else:
            NVSHMEMBackendEngine._ranks_per_graph = NVSHMEMBackendEngine._world_size
            NVSHMEMBackendEngine._partition_size = NVSHMEMBackendEngine._world_size
            NVSHMEMBackendEngine._local_rank = NVSHMEMBackendEngine._rank
            NVSHMEMBackendEngine._partition_num = 0

    @classmethod
    def _allocate_workspaces(cls, num_bytes: int) -> None:
        """Allocate two symmetric uint8 slabs (double-buffered ping-pong) so
        consecutive ``put()`` calls need only a single trailing barrier with no
        write-after-read hazard."""
        assert symm_mem is not None and cls._device is not None
        if cls._workspaces:
            torch.cuda.synchronize(cls._device)
            dist.barrier()
            cls._workspaces = []
            cls._workspace_hdls = []
        aligned_bytes = ((int(num_bytes) + 255) // 256) * 256
        ws0 = symm_mem.empty((aligned_bytes,), dtype=torch.uint8, device=cls._device)
        ws1 = symm_mem.empty((aligned_bytes,), dtype=torch.uint8, device=cls._device)
        hdl0 = symm_mem.rendezvous(ws0, group=dist.group.WORLD)
        hdl1 = symm_mem.rendezvous(ws1, group=dist.group.WORLD)
        cls._workspaces = [ws0, ws1]
        cls._workspace_hdls = [hdl0, hdl1]
        cls._workspace_bytes = aligned_bytes

    def ensure_workspace(self, min_bytes: int) -> None:
        """Collective: grow the symmetric receive workspace if any rank needs
        more than the current capacity."""
        if NVSHMEMBackendEngine._mode != "symm_mem":
            return
        req = torch.tensor(
            [int(min_bytes)], dtype=torch.int64, device=NVSHMEMBackendEngine._device
        )
        dist.all_reduce(req, op=dist.ReduceOp.MAX)
        global_max = int(req.item())
        if global_max > NVSHMEMBackendEngine._workspace_bytes:
            NVSHMEMBackendEngine._allocate_workspaces(global_max)

    @staticmethod
    def get_rank() -> int:
        return NVSHMEMBackendEngine._rank

    @staticmethod
    def get_world_size() -> int:
        return NVSHMEMBackendEngine._world_size

    @staticmethod
    def get_local_rank() -> int:
        return NVSHMEMBackendEngine._local_rank

    @staticmethod
    def get_partition_num() -> int:
        return NVSHMEMBackendEngine._partition_num

    @staticmethod
    def get_partition_size() -> int:
        return NVSHMEMBackendEngine._partition_size

    def allocate_buffer(
        self,
        size: Tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Allocate the output receive tensor for HaloExchange.

        Uses regular device memory so multi-layer autograd graphs can retain
        per-layer halo tensors safely while ``put()`` stages remote one-sided
        writes into the persistent double-buffered NVSHMEM symmetric workspace.
        """
        return torch.empty(size, dtype=dtype, device=device)

    def put(
        self,
        send_buffer: torch.Tensor,
        recv_buffer: torch.Tensor,
        send_offsets: torch.Tensor,
        recv_offsets: torch.Tensor,
        remote_offsets: Optional[torch.Tensor] = None,
    ) -> None:
        """One-sided NVSHMEM halo exchange using precomputed remote offsets.

        Issues non-blocking ``nvshmemx_putmem_nbi_on_stream`` transfers for
        every non-empty peer slice into the current double-buffered symmetric
        workspace, synchronizes via ``nvshmemx_barrier_all_on_stream``, and
        copies the received slice into ``recv_buffer`` on the active CUDA
        stream.
        """
        _ = recv_offsets  # remote_offsets determines remote write positions
        if NVSHMEMBackendEngine._mode != "symm_mem":
            raise RuntimeError(
                "NVSHMEMBackendEngine.put() requires SymmetricMemory NVSHMEM mode."
            )
        if remote_offsets is None:
            raise ValueError(
                "NVSHMEMBackendEngine.put() requires remote_offsets "
                "(comm_pattern.put_forward_remote_offset / put_backward_remote_offset)."
            )

        send_buf = send_buffer.contiguous()
        row_elems = send_buf.shape[1] if send_buf.ndim == 2 else 1
        row_bytes = row_elems * send_buf.element_size()
        recv_bytes = recv_buffer.numel() * recv_buffer.element_size()

        send_off = send_offsets.tolist()
        remote_off = remote_offsets.tolist()
        world_size = len(send_off) - 1

        max_remote_end = recv_bytes
        for pe in range(world_size):
            count = int(send_off[pe + 1]) - int(send_off[pe])
            if count > 0:
                end_b = (int(remote_off[pe]) + count) * row_bytes
                if end_b > max_remote_end:
                    max_remote_end = end_b

        if max_remote_end > NVSHMEMBackendEngine._workspace_bytes:
            raise RuntimeError(
                f"NVSHMEM symmetric workspace too small: transfer requires "
                f"{max_remote_end / (1024**2):.1f} MiB, workspace is "
                f"{NVSHMEMBackendEngine._workspace_bytes / (1024**2):.1f} MiB. "
                f"Set DGRAPH_NVSHMEM_WORKSPACE_MB or call comm.ensure_workspace()."
            )

        ws = NVSHMEMBackendEngine._workspaces[NVSHMEMBackendEngine._put_epoch & 1]
        NVSHMEMBackendEngine._put_epoch += 1

        ws_ptr = ws.data_ptr()
        src_base = send_buf.data_ptr()
        stream = (
            torch.cuda.current_stream(send_buf.device).cuda_stream
            if send_buf.is_cuda
            else 0
        )
        lib = NVSHMEMBackendEngine._lib
        part_base = (
            NVSHMEMBackendEngine._partition_num * NVSHMEMBackendEngine._partition_size
        )

        for pe in range(world_size):
            s0 = int(send_off[pe])
            count = int(send_off[pe + 1]) - s0
            if count <= 0:
                continue
            nbytes = count * row_bytes
            dst_ptr = ws_ptr + int(remote_off[pe]) * row_bytes
            src_ptr = src_base + s0 * row_bytes
            lib.nvshmemx_putmem_nbi_on_stream(
                ctypes.c_void_p(dst_ptr),
                ctypes.c_void_p(src_ptr),
                ctypes.c_size_t(nbytes),
                ctypes.c_int(part_base + pe),
                ctypes.c_void_p(stream),
            )

        lib.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))

        if recv_bytes > 0:
            received = ws[:recv_bytes].view(recv_buffer.dtype).view(recv_buffer.shape)
            recv_buffer.copy_(received)

    def gather(self, input_tensor, indices, rank_mappings):
        _require_legacy_nvshmem()
        assert (
            len(input_tensor.shape) == 3
        ), "Input tensor must be 3D of shape (bs, N, F)"
        assert len(indices.shape) == 2, "Indices tensor must be 2D of shape (bs, E)"
        assert (
            input_tensor.shape[0] == indices.shape[0]
        ), "Batch size of input tensor and indices tensor must match"
        assert input_tensor.shape[0] == 1, "Batch size must be 1"
        assert rank_mappings.shape == indices.shape, "Rank mappings shape mismatch"
        assert input_tensor.is_cuda, "Input tensor must be on CUDA"
        assert indices.is_cuda, "Indices tensor must be on CUDA"
        assert rank_mappings.is_cuda, "Rank mappings tensor must be on CUDA"

        rank_mappings = (
            NVSHMEMBackendEngine._ranks_per_graph * NVSHMEMBackendEngine._partition_num
            + rank_mappings
        )
        return NVSHMEMGatherFunction.apply(input_tensor, indices, rank_mappings)

    def scatter(self, input_tensor, indices, rank_mappings, num_output_rows):
        _require_legacy_nvshmem()
        assert (
            len(input_tensor.shape) == 3
        ), "Input tensor must be 3D of shape (bs, N, F)"
        assert len(indices.shape) == 2, "Indices tensor must be 2D of shape (bs, E)"
        assert input_tensor.shape[0] == 1, "Batch size must be 1"
        assert (
            input_tensor.shape[0] == indices.shape[0]
        ), "Batch size of input tensor and indices tensor must match"
        assert rank_mappings.shape == indices.shape, "Rank mappings shape mismatch"

        rank_mappings = (
            NVSHMEMBackendEngine._ranks_per_graph * NVSHMEMBackendEngine._partition_num
            + rank_mappings
        )
        return NVSHMEMScatterFunction.apply(
            input_tensor, indices, rank_mappings, num_output_rows
        )

    def get_max(self, val) -> int:
        assert dist.is_initialized(), "Distributed not initialized"
        dist.all_reduce(val, op=dist.ReduceOp.MAX)
        return val

    def barrier(self):
        assert NVSHMEMBackendEngine._is_initialized, "NVSHMEM not initialized"
        if NVSHMEMBackendEngine._mode == "legacy_p2p":
            assert NVSHMEMBackendEngine._nvshmem_p2p_obj is not None
            NVSHMEMBackendEngine._nvshmem_p2p_obj.barrier()
        else:
            if torch.cuda.is_available():
                stream = torch.cuda.current_stream().cuda_stream
                NVSHMEMBackendEngine._lib.nvshmemx_barrier_all_on_stream(
                    ctypes.c_void_p(stream)
                )
            elif NVSHMEMBackendEngine._lib is not None:
                NVSHMEMBackendEngine._lib.nvshmem_barrier_all()

    def finalize(self):
        self.destroy()

    def destroy(self):
        if not NVSHMEMBackendEngine._is_initialized:
            return
        if NVSHMEMBackendEngine._mode == "legacy_p2p":
            if NVSHMEMBackendEngine._nvshmem_p2p_obj is not None:
                NVSHMEMBackendEngine._nvshmem_p2p_obj.finalize()
        else:
            NVSHMEMBackendEngine._workspaces = []
            NVSHMEMBackendEngine._workspace_hdls = []
            NVSHMEMBackendEngine._workspace_bytes = 0
            NVSHMEMBackendEngine._put_epoch = 0
        NVSHMEMBackendEngine._is_initialized = False
        NVSHMEMBackendEngine._mode = None
        NVSHMEMBackendEngine._rank = -1
        NVSHMEMBackendEngine._world_size = -1
        NVSHMEMBackendEngine._ranks_per_graph = -1
        NVSHMEMBackendEngine._nvshmem_p2p_obj = None

    def get_local_rank_slice(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert NVSHMEMBackendEngine._is_initialized, "NVSHMEM not initialized"
        rank = NVSHMEMBackendEngine._rank
        world_size = NVSHMEMBackendEngine._world_size

        tensor_size = tensor.shape[dim]
        assert tensor_size % world_size == 0, "Tensor size not divisible by world size"
        local_size = tensor_size // world_size
        start_index = rank * local_size
        return tensor.narrow(dim, start_index, local_size)
