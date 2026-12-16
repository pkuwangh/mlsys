#!/usr/bin/env python3
"""Validate four-rank MoE capture coverage in an Nsight Systems SQLite export."""

import argparse
import json
import sqlite3
from pathlib import Path


def inspect(path, iterations):
    with sqlite3.connect(str(path)) as db:
        db.row_factory = sqlite3.Row
        kernels = [
            dict(row)
            for row in db.execute(
                "SELECT deviceId, COUNT(*) AS kernels FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId"
            )
        ]
        ranges = [
            dict(row)
            for row in db.execute(
                "SELECT text, globalTid, COUNT(*) AS count, MIN(start) AS start, MAX(end) AS end "
                "FROM NVTX_EVENTS WHERE text LIKE 'moe/%' AND end IS NOT NULL GROUP BY text, globalTid"
            )
        ]
        ranks = [row for row in ranges if row["text"].endswith("/steady_state")]
        if len(ranks) != 4 or len(kernels) != 4:
            raise ValueError("Expected four rank ranges and four devices with CUDA kernels")
        for rank in ranks:
            paired = any(row["globalTid"] == rank["globalTid"] and row["text"] == "moe/pair" for row in ranges)
            for direction in ("pair",) if paired else ("forward", "backward"):
                matches = [
                    row for row in ranges if row["globalTid"] == rank["globalTid"] and row["text"] == "moe/" + direction
                ]
                if len(matches) != 1 or matches[0]["count"] != iterations:
                    raise ValueError(f"Incomplete {direction} coverage for {rank['text']}")
        # Require metric samples inside the common steady-state interval.
        begin = max(row["start"] for row in ranks)
        end = min(row["end"] for row in ranks)
        metrics = [
            dict(row)
            for row in db.execute(
                "SELECT g.typeId, COUNT(DISTINCT g.timestamp) AS sample_timestamps, "
                "COUNT(DISTINCT g.metricId) AS metric_count "
                "FROM GPU_METRICS g WHERE g.timestamp BETWEEN ? AND ? GROUP BY g.typeId",
                (begin, end),
            )
        ]
        if len(metrics) != 4 or any(row["sample_timestamps"] < 1 for row in metrics):
            raise ValueError("Expected GPU metric samples for four devices during steady state")
        metric_names = [
            row[0] for row in db.execute("SELECT DISTINCT metricName FROM TARGET_INFO_GPU_METRICS ORDER BY metricName")
        ]
        for prefix in ("SMs Active", "Tensor Active", "DRAM Read", "DRAM Write"):
            if not any(name.startswith(prefix) for name in metric_names):
                raise ValueError("Missing metric: " + prefix)
        diagnostics = [
            dict(row) for row in db.execute("SELECT severity, text FROM DIAGNOSTIC_EVENT WHERE severity >= 2")
        ]
        integrity_issues = [
            row["text"]
            for row in diagnostics
            if any(
                phrase in row["text"]
                for phrase in (
                    "CUDA tracing did not finish cleanly",
                    "CUDA trace data may be incomplete",
                    "Timeout while waiting for injected process",
                )
            )
        ]
    return {
        "sqlite": str(path.resolve()),
        "kernels": kernels,
        "nvtx_ranges": ranges,
        "gpu_metrics": metrics,
        "metric_names": metric_names,
        "diagnostics": diagnostics,
        "integrity_issues": integrity_issues,
        "common_steady_state_ms": (end - begin) / 1e6,
        "coverage": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="+")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {path.stem: inspect(path, args.iterations) for path in args.sqlite}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, result in report.items():
        print(
            f"{name}: {result['coverage']}, 4 ranks x {args.iterations} pairs, "
            f"4 GPU metric streams, {result['common_steady_state_ms']:.1f} ms common interval, "
            f"{len(result['integrity_issues'])} flush/data-loss issues"
        )
    if any(result["integrity_issues"] for result in report.values()):
        raise SystemExit("Review trace integrity issues recorded in the output JSON")


if __name__ == "__main__":
    main()
