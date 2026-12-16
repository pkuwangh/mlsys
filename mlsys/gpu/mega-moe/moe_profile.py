"""Optional Nsight capture and NVTX labels, enabled only after warmup."""

from contextlib import contextmanager
from functools import wraps

_enabled = False
_capture_enabled = False


@contextmanager
def capture_annotations(enabled):
    """Let Nsight nvtx-precapture retain stage labels when recording a graph."""
    global _capture_enabled
    previous = _capture_enabled
    _capture_enabled = enabled
    try:
        yield
    finally:
        _capture_enabled = previous


def stage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if not (_enabled or _capture_enabled):
                return function(*args, **kwargs)
            import torch

            with torch.cuda.nvtx.range(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def start(enabled):
    global _enabled
    if not enabled:
        return
    import torch
    import torch.distributed as dist

    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    dist.barrier()
    torch.cuda.synchronize()
    _enabled = True
    torch.cuda.nvtx.range_push(f"moe/rank{dist.get_rank()}/steady_state")


def stop(enabled):
    global _enabled
    if not enabled:
        return
    import torch
    import torch.distributed as dist

    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    # Every rank has finished its last pair before any rank ends collection.
    dist.barrier()
    torch.cuda.synchronize()
    _enabled = False
    torch.cuda.profiler.stop()
