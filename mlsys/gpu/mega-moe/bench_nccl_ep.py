#!/usr/bin/env python3
"""Run the shared TE MoE benchmark using NCCL EP high-throughput dispatch/combine."""

from bench_hybridep import main

if __name__ == "__main__":
    main(backend="nccl_ep")
