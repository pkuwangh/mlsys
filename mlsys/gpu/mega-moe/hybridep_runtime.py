"""Configure CUDA libraries and HybridEP JIT before torchrun imports PyTorch."""

import os
import platform
import sys
from pathlib import Path


def configure():
    root = Path(__file__).resolve().parent
    cuda = Path(sys.base_prefix)
    suffix = Path("lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site, base_site = Path(sys.prefix) / suffix, cuda / suffix
    target = cuda / "targets" / (platform.machine() + "-linux")
    for name, paths in {
        "PATH": [cuda / "bin"],
        "PYTHONPATH": [root.parent / "backends/DeepEP-hybridep"],
        "CPATH": [
            target / "include",
            target / "include/cccl",
            site / "nvidia/cudnn/include",
            site / "nvidia/cu13/include",
            base_site / "nvidia/nccl/include",
            base_site / "nvidia/cu13/include",
        ],
        "LIBRARY_PATH": [target / "lib", base_site / "nvidia/cu13/lib"],
        "LD_LIBRARY_PATH": [
            site / "nvidia/cu13/lib",
            site / "nvidia/cudnn/lib",
            base_site / "nvidia/cu13/lib",
            target / "lib",
        ],
    }.items():
        os.environ[name] = os.pathsep.join(map(str, paths)) + os.pathsep + os.environ.get(name, "")
    os.environ["CUDA_HOME"] = str(cuda)
    os.environ["CUDNN_PATH"] = str(site / "nvidia/cudnn")
    # TE otherwise recursively scans CUDA_HOME, which contains the whole Python environment.
    os.environ["NVRTC_PATH"] = str(base_site / "nvidia/cu13/lib")
    os.environ["CURAND_PATH"] = str(base_site / "nvidia/cu13/lib")
    os.environ["NVTE_GROUPED_LINEAR_SINGLE_PARAM"] = "1"
    os.environ["NVCC_CCBIN"] = str(cuda / "bin/g++")
    os.environ["CXX"] = str(cuda / "bin/g++")
    os.environ["CC"] = str(cuda / "bin/gcc")
    os.environ["HYBRID_EP_CACHE_DIR"] = str(root / ".hybridep-cache")
