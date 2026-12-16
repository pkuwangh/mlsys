"""Select DeepEP v2, the existing TE overlay, and NCCL 2.32 before importing Torch."""

import os
from pathlib import Path


def configure():
    from nccl_ep_runtime import configure as configure_te

    configure_te()
    root = Path(__file__).resolve().parent
    paths = os.environ["PYTHONPATH"].split(os.pathsep)
    paths = [p for p in paths if "DeepEP-hybridep" not in p]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(root.parent / "backends/DeepEP-v2"), *paths])
    os.environ["EP_NCCL_ROOT_DIR"] = os.environ["NCCL_HOME"]
    os.environ["EP_JIT_CACHE_DIR"] = str(root / ".deepep-cache")
    os.environ["EP_NUM_TOPK_IDX_BITS"] = "32"

    # This runbook targets one NVLink domain; no RDMA device communicator is needed.
    os.environ["EP_DISABLE_GIN"] = "1"
