import glob
import os
import sys
import traceback
import torch
import torch.distributed as dist


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "nccl"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("nccl", device_id=device)
    rank, ws = dist.get_rank(), dist.get_world_size()

    if mode == "nccl":
        send = torch.full((ws * 16,), float(rank), device=device)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        torch.cuda.synchronize()
        expected = torch.arange(ws, dtype=torch.float32, device=device).repeat_interleave(16)
        assert torch.allclose(recv, expected), f"rank {rank} mismatch"
        if rank == 0:
            print(f"[NCCL smoke] PASS across {ws} ranks", flush=True)
    elif mode == "nvshmem":
        if rank == 0:
            try:
                import nvidia.nvshmem as nvs

                base = list(nvs.__path__)[0]
                libs = glob.glob(os.path.join(base, "lib", "*.so*"))
                print(f"[NVSHMEM] bundled path={base} ({len(libs)} libs)", flush=True)
            except Exception as e:
                print(f"[NVSHMEM] import check failed: {e}", flush=True)
        try:
            import torch.distributed._symmetric_memory as symm_mem

            if rank == 0:
                print(
                    "[Torch SymmMem] available backends:",
                    getattr(symm_mem, "_backend_map", "n/a"),
                    flush=True,
                )
            symm_mem.set_backend("NVSHMEM")
            # Must use explicit indexed cuda:<local_rank> device so PyTorch's
            # NVSHMEM TeamManager singleton sees the exact same c10::Device as
            # NVSHMEMBackendEngine (c10::Device(CUDA, -1) != c10::Device(CUDA, 0)).
            t = symm_mem.empty((1024,), dtype=torch.float32, device=device)
            hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
            t.fill_(float(rank))
            hdl.barrier()
            if rank == 0:
                print(f"[Torch SymmMem NVSHMEM] PASS across {ws} ranks!", flush=True)

            # End-to-end DGraph HaloExchange check: NVSHMEMBackendEngine vs NCCL
            from DGraph.Communicator import Communicator
            from DGraph.distributed.commInfo import build_communication_pattern
            from DGraph.distributed.haloExchange import HaloExchange

            torch.manual_seed(42)
            num_v = ws * 64
            src = torch.randint(0, num_v, (ws * 512,), device=device)
            dst = torch.randint(0, num_v, (ws * 512,), device=device)
            edges = torch.stack([src, dst], dim=1)
            part = torch.arange(num_v, device=device) % ws
            cp = build_communication_pattern(edges, part, rank, ws)

            x_ref = torch.randn(cp.num_local_vertices, 32, device=device, requires_grad=True)
            x_nvs = x_ref.detach().clone().requires_grad_(True)

            nccl_comm = Communicator("nccl")
            out_nccl = HaloExchange(nccl_comm)(x_ref, cp)
            grad_out = torch.randn_like(out_nccl)
            out_nccl.backward(grad_out)

            nvs_comm = Communicator("nvshmem", workspace_bytes=16 * 1024 * 1024)
            out_nvs = HaloExchange(nvs_comm)(x_nvs, cp)
            out_nvs.backward(grad_out)
            torch.cuda.synchronize()

            assert torch.allclose(out_nvs, out_nccl, atol=1e-6), f"rank {rank} fwd mismatch"
            assert torch.allclose(x_nvs.grad, x_ref.grad, atol=1e-5), f"rank {rank} bwd mismatch"
            # Run a second fwd+bwd iteration to verify double-buffered epoch wraparound
            x_ref2 = torch.randn(cp.num_local_vertices, 32, device=device, requires_grad=True)
            x_nvs2 = x_ref2.detach().clone().requires_grad_(True)
            out_nccl2 = HaloExchange(nccl_comm)(x_ref2, cp)
            grad_out2 = torch.randn_like(out_nccl2)
            out_nccl2.backward(grad_out2)
            out_nvs2 = HaloExchange(nvs_comm)(x_nvs2, cp)
            out_nvs2.backward(grad_out2)
            torch.cuda.synchronize()
            assert torch.allclose(out_nvs2, out_nccl2, atol=1e-6), f"rank {rank} fwd2 mismatch"
            assert torch.allclose(x_nvs2.grad, x_ref2.grad, atol=1e-5), f"rank {rank} bwd2 mismatch"

            if rank == 0:
                print(
                    f"[DGraph HaloExchange NVSHMEM vs NCCL] PASS fwd+bwd (2 iters) across {ws} ranks!",
                    flush=True,
                )
        except Exception as e:
            print(f"[rank {rank}] [Torch SymmMem NVSHMEM] FAILED: {repr(e)}", flush=True)
            traceback.print_exc()
            raise

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
