#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Split an observed Chrome trace into computation and execution JSON views.

This is a report adapter, not a simulator. Never synthesize idle activity,
change timestamps, or pretend Chrome JSON supports arbitrary track nesting.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VIEWS = ("kernel", "execution")


def split(source, destination, operator, reticles=4, cores=30, pes=4, entry_names=None):  # noqa: PLR0912
    entry_names = entry_names or {}
    raw = source.read_bytes()
    data = json.loads(raw)
    events = data["traceEvents"]
    metadata = data["metadata"]
    if metadata.get("clock") != "CLOCK_MONOTONIC":
        raise ValueError("Require an explicitly measured CLOCK_MONOTONIC origin.")
    origin = metadata["timeline_origin_ns"]
    processes, threads = {}, {}
    for event in events:
        if event["ph"] != "M":
            continue
        if event["name"] == "process_name":
            processes[event["pid"]] = event["args"]["name"]
        elif event["name"] == "thread_name":
            threads[event["pid"], event["tid"]] = event["args"]["name"]

    # Keep physical lane IDs stable between the two views, and isolate operators.
    base = (int(hashlib.sha256(operator.encode()).hexdigest()[:6], 16) % 10000 + 1) * 100000

    def lane(event):
        process = processes[event["pid"]]
        name = threads[event["pid"], event["tid"]]
        match = re.search(r"Reticle (\d+)", process)
        location = re.fullmatch(r"Core (\d+) / (?:PE (\d+)|(DMA))", name)
        if not match or not location:
            raise ValueError(f"Unrecognized physical lane: {process}: {name}")
        device, core = int(match[1]), int(location[1])
        pe = int(location[2]) if location[2] is not None else None
        if not (0 <= device < reticles and 0 <= core < cores and (pe is None or 0 <= pe < pes)):
            raise ValueError(f"Out-of-topology lane: {device}/{core}/{pe}")
        args = event.get("args", {})
        for key, expected in (("device_id", device), ("core_id", core)):
            if key in args and args[key] != expected:
                raise ValueError(f"Physical metadata disagrees with {key}: {event}")
        if pe is not None and "pe_id" in args and args["pe_id"] != pe:
            raise ValueError(f"Physical metadata disagrees with pe_id: {event}")
        pid = base + device
        tid = base + 1000 + device * 1000 + core * (pes + 1) + (pes if pe is None else pe)
        return pid, tid, device, core, pe

    grouped = {view: [] for view in VIEWS}
    excluded = []
    counts = {view: Counter() for view in VIEWS}
    for index, event in enumerate(events):
        if event["ph"] == "M":
            continue
        if event["ph"] not in {"X", "i", "s", "f"}:
            raise ValueError(f"Unsupported observed event phase: {event}")
        if event.get("cat") == "wse.kernel":
            if event["ph"] != "X":
                raise ValueError("Expected complete kernel intervals.")
            view = "kernel"
        elif event.get("cat") == "wse.scheduler" and event["ph"] == "X" and event["name"] == "Kernel running":
            excluded.append(index)
            continue
        else:
            view = "execution"
        pid, tid, device, core, pe = lane(event)
        converted = dict(event, pid=pid, tid=tid)
        converted["args"] = dict(
            event.get("args", {}),
            device_id=device,
            core_id=core,
            source_event_index=index,
            source_pid=event["pid"],
            source_tid=event["tid"],
        )
        entry = event.get("args", {}).get("original_entry") or event.get("args", {}).get("stage")
        if entry in entry_names:
            converted["args"]["original_entry"] = entry_names[entry]
            if view == "kernel":
                converted["args"]["source_event_name"] = event["name"]
                converted["name"] = entry_names[entry]
        # A DMA engine is shared by the Core. Its args.pe_id still identifies
        # the requesting PE; do not claim the engine is a private PE resource.
        if pe is not None:
            converted["args"]["pe_id"] = pe
        grouped[view].append(converted)
        counts[view][f"{event.get('cat', '')}/{event['ph']}"] += 1

    pairs = defaultdict(Counter)
    for event in grouped["execution"]:
        if event["ph"] in {"s", "f"}:
            pairs[str(event["id"])][event["ph"]] += 1
    if any(pair != {"s": 1, "f": 1} for pair in pairs.values()):
        raise ValueError("Unpaired or duplicate flow endpoints in execution view.")

    destination.mkdir(parents=True, exist_ok=True)
    result = {
        "operator": operator,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "origin_ns": origin,
        "excluded_scheduler_kernel_running": len(excluded),
        "paired_execution_flows": len(pairs),
        "views": {},
    }
    for view in VIEWS:
        annotations = []
        for device in range(reticles):
            pid = base + device
            annotations.extend(
                [
                    {"ph": "M", "name": "process_name", "pid": pid, "args": {"name": f"{operator} · Reticle {device}"}},
                    {"ph": "M", "name": "process_sort_index", "pid": pid, "args": {"sort_index": device}},
                ]
            )
            for core in range(cores):
                for role in range(pes + (view == "execution")):
                    tid = base + 1000 + device * 1000 + core * (pes + 1) + role
                    label = f"Core {core:02d} / " + (f"PE {role}" if role < pes else "DMA engine (Core shared)")
                    annotations.extend(
                        [
                            {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": label}},
                            {
                                "ph": "M",
                                "name": "thread_sort_index",
                                "pid": pid,
                                "tid": tid,
                                "args": {"sort_index": core * (pes + 1) + role},
                            },
                        ]
                    )
        out_metadata = dict(metadata)
        out_metadata.update(
            {
                "operator": operator,
                "view": view,
                "source_sha256": result["source_sha256"],
                "topology": {"reticles": reticles, "cores_per_reticle": cores, "pes_per_core": pes},
                "json_grouping": "Reticle process -> named Core/PE or Core-shared DMA thread; no four-level collapse",
                "idle_tracks": "Declared in metadata without fabricated events; Perfetto may hide unused tracks.",
                "kernel_interval_semantics": (
                    "Observed entry begin/end, includes any waits inside the entry; not pure arithmetic time."
                ),
                "execution_semantics": (
                    "Observed scheduling, DMA, synchronization and flows; "
                    "duplicate scheduler Kernel running intervals omitted."
                ),
                "excluded_scheduler_kernel_running": len(excluded),
                "source_event_counts": dict(counts[view]),
                "verified_entry_names": entry_names,
            }
        )
        timeline = sorted(grouped[view], key=lambda e: (e["ts"], e["args"]["source_event_index"]))
        output = destination / f"{view}.perfetto.json"
        output.write_text(
            json.dumps(
                {"traceEvents": annotations + timeline, "displayTimeUnit": "ms", "metadata": out_metadata},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        result["views"][view] = {
            "file": output.name,
            "events": len(timeline),
            "counts": dict(counts[view]),
            "processes": reticles,
            "declared_threads": reticles * cores * (pes + (view == "execution")),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="observed complete operator Chrome trace with physical metadata")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--reticles", type=int, default=4)
    parser.add_argument("--cores", type=int, default=30)
    parser.add_argument("--pes", type=int, default=4)
    parser.add_argument(
        "--entry-name",
        action="append",
        default=[],
        metavar="STAGE=ENTRY",
        help="source-verified stage to semantic entry name; retained in provenance",
    )
    args = parser.parse_args()
    names = dict(value.split("=", 1) for value in args.entry_name)
    print(
        json.dumps(
            split(args.source, args.destination, args.operator, args.reticles, args.cores, args.pes, names), indent=2
        )
    )


if __name__ == "__main__":
    main()
