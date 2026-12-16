#!/usr/bin/env python3
"""Run the editable checkout's small BF16 forward/backward reference tests under torchrun."""

import argparse
import os
import sys
from pathlib import Path


class Results:
    def __init__(self):
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report):
        self.passed += report.when == "call" and report.passed
        self.skipped += report.skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cudnn-source", type=Path, default=Path(__file__).resolve().parent.parent / "backends/cudnn-frontend"
    )
    args = parser.parse_args()
    # Keep exactly the torchrun processes: no pytest-xdist workers or unrelated plugins.
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    import pytest
    import torch  # noqa: F401 -- preload PyTorch's CUDA libraries before the cuDNN extension

    # isort: split
    import cudnn

    source = args.cudnn_source.resolve()
    if Path(cudnn.__file__).resolve().parent != source / "python/cudnn":
        raise RuntimeError(f"Imported {cudnn.__file__}, expected the editable checkout at {source}")
    tests = source / "test/python"
    sys.path.insert(0, str(tests))  # upstream test_utils and determinism_utils
    test = tests / "moe_ep/cutemok/test_cutemok.py"
    cases = [str(test) + f"::test_forward_backward[{case}]" for case in ("bf16", "no_shared_expert")]
    results = Results()
    code = pytest.main(["--noconftest", "-o", "addopts=", "-q", "-rA", *cases], plugins=[results])
    if code or results.skipped or results.passed != len(cases):
        print(f"FAILED: pytest={code}, passed={results.passed}, skipped={results.skipped}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
