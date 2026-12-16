#!/usr/bin/env python3
"""Attribute warmed-up MoE GPU work to NVTX forward/backward or graph-pair ranges."""

import argparse
import bisect
import collections
import json
import sqlite3
import statistics
from pathlib import Path


def union_ns(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def analyze(path):
    with sqlite3.connect(str(path)) as db:
        db.row_factory = sqlite3.Row
        strings = dict(db.execute("SELECT id, value FROM StringIds"))
        ranges = [
            dict(row)
            for row in db.execute(
                "SELECT start, end, globalTid, text FROM NVTX_EVENTS WHERE text LIKE 'moe/%' AND end IS NOT NULL"
            )
        ]
        phase_names = (
            ("moe/pair",) if any(row["text"] == "moe/pair" for row in ranges) else ("moe/forward", "moe/backward")
        )
        phases = [row for row in ranges if row["text"] in phase_names]
        by_process = collections.defaultdict(list)
        for row in phases:
            # Preserve machine/VM identity, remove the low 24-bit thread ID.
            by_process[row["globalTid"] >> 24].append(row)
        for group in by_process.values():
            group.sort(key=lambda row: row["start"])
            counts = collections.Counter()
            for row in group:
                row["iteration"] = counts[row["text"]]
                counts[row["text"]] += 1
                row["activities"] = []
            if counts != {name: 20 for name in phase_names}:
                raise ValueError("Expected 20 complete forward/backward ranges per rank")
        if len(by_process) != 4:
            raise ValueError("Expected four rank processes")
        runtime = {
            (row["globalTid"] >> 24, row["correlationId"]): dict(row)
            for row in db.execute(
                "SELECT start, end, globalTid, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
            )
        }
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        graph_nodes = {}
        if "CUDA_GRAPH_NODE_EVENTS" in tables:
            for node in db.execute("SELECT * FROM CUDA_GRAPH_NODE_EVENTS ORDER BY start"):
                graph_nodes.setdefault((node["globalTid"] >> 24, node["graphNodeId"]), dict(node))
        graph_launches = {}
        if phase_names == ("moe/pair",):
            for process, group in by_process.items():
                steady_end = next(
                    row["end"]
                    for row in ranges
                    if row["globalTid"] >> 24 == process and row["text"].endswith("/steady_state")
                )
                for index, phase in enumerate(group):
                    phase["synchronized_gpu_end_bound"] = (
                        group[index + 1]["start"] if index + 1 < len(group) else steady_end
                    )
                    launches = [
                        launch
                        for (pid, _), launch in runtime.items()
                        if pid == process
                        and phase["start"] <= launch["start"] < phase["end"]
                        and "cudaGraphLaunch" in strings[launch["nameId"]]
                    ]
                    if len(launches) != 1:
                        raise ValueError("Expected one graph launch per synchronized pair")
                    graph_launches[process, phase["iteration"]] = launches[0]
        for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table not in tables:
                continue
            for event in db.execute("SELECT * FROM " + table):
                event = dict(event)
                process = event["globalPid"] >> 24
                graph_node = event.get("graphNodeId")
                if graph_node and phase_names == ("moe/pair",):
                    # Nsight node tracing exports correlationId=0. Each benchmark
                    # synchronizes replay before the next pair: use that bounded
                    # GPU interval, and require exactly one host graph launch.
                    matches = [
                        row
                        for row in by_process.get(process, [])
                        if row["start"] <= event["start"] and event["end"] <= row["synchronized_gpu_end_bound"]
                    ]
                    if not matches:
                        continue
                    launch = graph_launches[process, matches[0]["iteration"]]
                    source = event.get("sourceGraphNodeId")
                    node = graph_nodes.get((process, source or graph_node))
                    while node and node["originalGraphNodeId"]:
                        node = graph_nodes.get((process, node["originalGraphNodeId"]))
                    stage_time = node["start"] if node else launch["start"]
                else:
                    launch = runtime.get((process, event["correlationId"]))
                    if launch is None:
                        continue
                    matches = [
                        row for row in by_process.get(process, []) if row["start"] <= launch["start"] < row["end"]
                    ]
                    stage_time = launch["start"]
                if not matches:
                    continue  # Benchmark barriers and teardown are outside operator NVTX ranges.
                if len(matches) != 1:
                    raise ValueError("Ambiguous operator attribution")
                stage = [
                    row["text"]
                    for row in ranges
                    if row["globalTid"] >> 24 == process
                    and row["start"] <= stage_time < row["end"]
                    and row["text"] not in phase_names
                    and not row["text"].endswith("/steady_state")
                ]
                stage = sorted(set(stage))
                name = strings[event["demangledName"]] if table.endswith("KERNEL") else table
                matches[0]["activities"].append(
                    {
                        "start": event["start"],
                        "end": event["end"],
                        "device": event["deviceId"],
                        "stream": event["streamId"],
                        "launch_start": launch["start"],
                        "name": name,
                        "stage": stage,
                    }
                )
        windows = collections.defaultdict(list)
        for row in phases:
            work = sorted(row["activities"], key=lambda event: event["start"])
            if not work:
                raise ValueError("No correlated GPU work for operator range")
            row["activities"] = work
            row["gpu_start"], row["gpu_end"] = work[0]["start"], max(event["end"] for event in work)
            row["gpu_busy_ms"] = union_ns((event["start"], event["end"]) for event in work) / 1e6
            row["gpu_span_ms"] = (row["gpu_end"] - row["gpu_start"]) / 1e6
            row["gpu_gap_ms"] = row["gpu_span_ms"] - row["gpu_busy_ms"]
            row["stage_windows"] = {}
            if phase_names == ("moe/pair",):
                for label in {label for event in work for label in event["stage"]}:
                    selected = [event for event in work if label in event["stage"]]
                    row["stage_windows"][label] = [
                        min(event["start"] for event in selected),
                        max(event["end"] for event in selected),
                    ]
            row["host_late_submission_ms"] = 0
            row["gaps"] = []
            previous_name = work[0]["name"]
            previous_end = work[0]["end"]
            for event in work[1:]:
                if event["start"] > previous_end:
                    row["host_late_submission_ms"] += (
                        max(0, min(event["launch_start"], event["start"]) - previous_end) / 1e6
                    )
                    row["gaps"].append(
                        {
                            "previous": previous_name,
                            "next": event["name"],
                            "gap_ms": (event["start"] - previous_end) / 1e6,
                            "host_late_ms": max(0, min(event["launch_start"], event["start"]) - previous_end) / 1e6,
                        }
                    )
                if event["end"] >= previous_end:
                    previous_name = event["name"]
                previous_end = max(previous_end, event["end"])
            windows[work[0]["device"]].append(row)
        for device in windows:
            windows[device].sort(key=lambda row: row["gpu_start"])
        starts = {device: [row["gpu_start"] for row in group] for device, group in windows.items()}
        metric_names = {
            (row["typeId"], row["metricId"]): row["metricName"]
            for row in db.execute("SELECT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS")
        }
        metrics = collections.defaultdict(list)
        for row in db.execute("SELECT timestamp, typeId, metricId, value FROM GPU_METRICS"):
            # Nsight's documented typeId layout stores GPU ID in the low 8 bits.
            device = row["typeId"] & 0xFF
            if device not in windows or row["value"] is None:
                continue
            index = bisect.bisect_right(starts[device], row["timestamp"]) - 1
            if index < 0:
                continue
            phase = windows[device][index]
            if row["timestamp"] <= phase["gpu_end"]:
                metrics[(phase["text"], metric_names[row["typeId"], row["metricId"]])].append(row["value"])
                for label, (start, end) in phase["stage_windows"].items():
                    if start <= row["timestamp"] <= end:
                        metrics[(label, metric_names[row["typeId"], row["metricId"]])].append(row["value"])
    summary = {}
    for direction in phase_names:
        selected = [row for row in phases if row["text"] == direction]
        kernel_times = collections.defaultdict(list)
        for row in selected:
            for event in row["activities"]:
                kernel_times[(event["name"], ",".join(event["stage"]))].append((event["end"] - event["start"]) / 1e6)
        summary[direction] = {
            "rank_iterations": len(selected),
            "mean_ms": {
                key: statistics.mean(row[key] for row in selected)
                for key in ("gpu_span_ms", "gpu_busy_ms", "gpu_gap_ms", "host_late_submission_ms")
            },
            "mean_cpu_range_ms": statistics.mean((row["end"] - row["start"]) / 1e6 for row in selected),
            "activities": [
                {
                    "name": key[0],
                    "stage": key[1],
                    "calls_per_rank_iteration": len(values) / len(selected),
                    "mean_ms_per_rank_iteration": sum(values) / len(selected),
                }
                for key, values in sorted(kernel_times.items(), key=lambda item: -sum(item[1]))
            ],
            "gpu_metrics_raw_sample_means": {
                name: statistics.mean(values) for (phase, name), values in metrics.items() if phase == direction
            },
        }
    graph_stages = {}
    if phase_names == ("moe/pair",):
        for stage in sorted({label for row in phases for event in row["activities"] for label in event["stage"]}):
            durations = []
            spans = []
            for row in phases:
                work = [event for event in row["activities"] if stage in event["stage"]]
                if work:
                    durations.append(union_ns((event["start"], event["end"]) for event in work) / 1e6)
                    spans.append((max(event["end"] for event in work) - min(event["start"] for event in work)) / 1e6)
            graph_stages[stage] = {
                "rank_iterations": len(durations),
                "gpu_busy_mean_ms": statistics.mean(durations),
                "gpu_span_mean_ms": statistics.mean(spans),
                "gpu_metrics_raw_sample_means": {
                    name: statistics.mean(values) for (phase, name), values in metrics.items() if phase == stage
                },
            }
    return {"source": str(path.resolve()), "summary": summary, "graph_stages": graph_stages, "rank_iterations": phases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {path.stem: analyze(path) for path in args.sqlite}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, result in report.items():
        for direction, values in result["summary"].items():
            print(name, direction, values["mean_ms"])


if __name__ == "__main__":
    main()
