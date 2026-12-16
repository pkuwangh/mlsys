#!/usr/bin/env python3
"""Under torchrun, check NCCL and symmetric-memory peer reads/writes and multicast mapping."""

import argparse
import os
from datetime import timedelta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=args.timeout_seconds))
    rank, size = dist.get_rank(), dist.get_world_size()

    def check(ok, message):
        failed = torch.tensor(int(not ok), device=device)
        dist.all_reduce(failed)
        if failed.item():
            raise RuntimeError(f"{message}: failed on {failed.item()}/{size} ranks")
        if rank == 0:
            print("PASS: " + message, flush=True)

    try:
        value = torch.tensor(rank + 1, device=device)
        dist.all_reduce(value)
        check(value.item() == size * (size + 1) // 2, "NCCL all-reduce")
        name = dist.group.WORLD.group_name
        symm.enable_symm_mem_for_group(name)
        buffer = symm.empty(size, dtype=torch.int32, device=device)
        buffer.fill_(rank + 1)
        handle = symm.rendezvous(buffer, name)
        check(len(handle.buffer_ptrs) == size and all(handle.buffer_ptrs), "symmetric-memory mappings")
        check(bool(handle.multicast_ptr), "multicast mapping")
        torch.cuda.synchronize()
        dist.barrier()
        peers = [handle.get_buffer(peer, (size,), torch.int32) for peer in range(size)]
        check(all(torch.all(peer == i + 1).item() for i, peer in enumerate(peers)), "peer reads")
        for peer in peers:
            peer[rank].fill_(100 + rank)
        torch.cuda.synchronize()
        dist.barrier()
        check(torch.equal(buffer, torch.arange(size, device=device, dtype=torch.int32) + 100), "peer writes")
        torch.cuda.synchronize()
        dist.barrier()
        # Keep the symmetric allocation alive until every peer has finished.
        del peers, handle, buffer
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
