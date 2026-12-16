"""Reuse the TE overlay and select NCCL EP's NCCL before importing PyTorch."""

import os
import sys
from pathlib import Path


def configure():
    from hybridep_runtime import configure as configure_te

    configure_te()
    root = Path(__file__).resolve().parent
    suffix = Path("lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site = Path(sys.prefix) / suffix
    te_site = root / ".venv-hybridep" / suffix
    # Reuse the already-built TE extension; keep this environment first for NCCL.
    os.environ["PYTHONPATH"] = os.pathsep.join((str(site), str(te_site), os.environ.get("PYTHONPATH", "")))
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        (
            str(site / "nvidia/nccl/lib"),
            str(te_site / "nvidia/cu13/lib"),
            str(te_site / "nvidia/cudnn/lib"),
            os.environ.get("LD_LIBRARY_PATH", ""),
        )
    )
    os.environ["CUDNN_PATH"] = str(te_site / "nvidia/cudnn")
    os.environ["NCCL_HOME"] = str(site / "nvidia/nccl")
    os.environ["NCCL_EP_JIT_BUILD_INCLUDE_DIR"] = str(site / "nvidia/nccl/include")
    os.environ["NCCL_EP_JIT_CACHE_DIR"] = str(root / ".nccl-ep-cache")
