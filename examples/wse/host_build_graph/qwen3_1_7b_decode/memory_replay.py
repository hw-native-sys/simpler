# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Render Host deployment, measured Qwen memory copies and synchronization as an offline animation."""

import argparse
import json
from html import escape
from pathlib import Path

from . import calendar_replay
from .communication_report import Communication, events, read_json
from .output_projection import output_carry_pes

GLOBAL, HOST, SYNC = -1, -2, -3


def endpoint(label):
    return GLOBAL if label == "Global" else int(label.removeprefix("Core "))


def transfer_semantic(args):
    semantic = [args["layer"], args["stage"]]
    if "encoding" in args and "fragment_bytes" in args:
        semantic.append([args["encoding"], args["fragment_bytes"]])
    if args["category"] == "Embedding broadcast" and "raw_bytes" in args:
        semantic.append(
            [
                args["encoding"],
                args["raw_bytes"],
                args.get("embedding_lanes"),
                args.get("embedding_columns"),
            ]
        )
    if "kv_operand" in args:
        semantic.append(
            [
                args["kv_operand"],
                args.get("prefetched", False),
                args.get("started_before_softmax_ready", False),
                args.get("kv_tokens"),
                args.get("before_queries_ready", False),
                args.get("started_before_all_scores_ready", False),
                args.get("before_qkv_carry_wait", False),
                args.get("hidden_rms_overlap_ns"),
            ]
        )
    if "residual_bytes" in args:
        semantic.append([args["residual_columns"], args["residual_bytes"]])
    if "logical_shards" in args:
        semantic.append([args["logical_shards"], args["activation_rows"], args.get("collector_rows")])
    if "local_ffn_rows" in args:
        semantic.append([args["local_ffn_rows"], args["local_ffn_bytes"], args.get("ffn_collector_first_row")])
    if args.get("direct_ffn_spill"):
        semantic.append("producer")
    return semantic


def replay_data(run, trace, communication):
    layout = read_json(run / "layout.json")
    plan = read_json(run / "phase_names.json")
    name_map = run / "name_map_qwen.json"
    task_names = read_json(name_map).get("task_id_to_name", {}) if name_map.is_file() else {}
    origin = trace["metadata"]["timeline_origin_ns"]
    categories = []
    records = []

    def append(begin, end, task, category, path, issuer, offsets, size, op, semantic=None):
        if category not in categories:
            categories.append(category)
        records.append([end, begin, task, categories.index(category), *path, *issuer, *offsets, size, op, semantic])

    def sync_access(stamp, task, role, core, pe, offset, size, operation, semantic):
        if operation == "read":
            path, offsets = (SYNC, core), (offset, None)
        else:
            path, offsets = (core, SYNC), (None, offset)
        append(stamp, stamp, task, role, path, (core, pe), offsets, size, "sync " + operation, semantic)

    windows = [(item["core_id"], item) for item in layout["cores"]]
    windows.append((GLOBAL, layout["global_kv"]))
    for dst, window in windows:
        upload = window["host_copy"]
        append(
            upload["begin_ns"] - origin,
            upload["end_ns"] - origin,
            -1,
            "Host upload",
            (HOST, dst),
            (HOST, -1),
            (None, upload["offset"]),
            upload["bytes"],
            "upload",
        )

    for copy in layout.get("logits_readbacks", ()):
        append(
            copy["begin_ns"] - origin,
            copy["end_ns"] - origin,
            -1,
            "Logits readback",
            (copy["core_id"], HOST),
            (HOST, -1),
            (copy["offset"], None),
            copy["bytes"],
            "readback",
            [copy["token_begin"], copy["token_end"]],
        )

    starts = {}
    kernel_end = None
    for event in trace["traceEvents"]:
        args = event.get("args", {})
        category = event.get("cat")
        start = round(event.get("ts", 0) * 1000)
        if category == "wse.kernel":
            task = args["task_id"]
            first = (start, args["core_id"], args["pe_id"])
            starts[task] = min(first, starts.get(task, first))
            end = start + round(event["dur"] * 1000)
            kernel_end = end if kernel_end is None else max(kernel_end, end)
        elif category == "qwen.transfer":
            semantic = transfer_semantic(args)
            append(
                start,
                start + round(event["dur"] * 1000),
                args["task_id"],
                args["category"],
                (endpoint(args["source"]), endpoint(args["destination"])),
                (args["core_id"], args["pe_id"]),
                (args["source_offset"], args["destination_offset"]),
                args["payload_bytes"],
                args["operation"],
                semantic,
            )
    capture = read_json(run / "chip_swimlane_records.json")
    calendar_roles = {
        "completion": "Calendar completion",
        "predecessor": "Calendar predecessor",
        "block_join": "Calendar Group join",
    }
    for row in capture.get("calendar_sync", ()):
        sync_access(
            row["monotonic_ns"] - origin,
            row["task_id"],
            calendar_roles.get(row["role"], row["role"]),
            row["core_id"],
            row["pe_id"],
            row["offset"],
            row.get("bytes", 4),
            "read" if row["operation"] == "load" else row["operation"],
            [row["value"], row.get("target"), row.get("previous")],
        )
    roles = communication.kernel_sync_roles()
    for begin, end, layer, stage, core, pe, offset, store, value in events(run, "sync"):
        task, _ = communication.window(begin, end, layer, stage, core, pe)
        role = offset // (4 * communication.pes * communication.deployed_cores) % len(roles)
        sync_access(
            end - origin,
            task,
            roles[role],
            core,
            pe,
            offset,
            4,
            "read" if not store else "write" if value else "clear",
            [value, None, None, begin - origin],
        )
    if set(starts) != {row["task_id"] for row in plan}:
        raise ValueError("The run calendar and trace must contain the same tasks")
    for task, (start, core, pe) in starts.items():
        append(start, start, task, "Kernel begin", (core, core), (core, pe), (None, None), 0, "kernel")

    cores = [None] * communication.cores
    for core in layout["cores"]:
        window = {
            name: core[name]
            for name in (
                "capacity",
                "weight_bytes",
                "weight_end",
                "scratch_offset",
                "scratch_bytes",
                "application_bytes",
            )
        }
        window["metadata_bytes"] = core.get("metadata_bytes", 0)
        window["first_weight"] = min((shard["offset"] for shard in core.get("weights", ())), default=core["weight_end"])
        cores[core["core_id"]] = window
    sram_path = run / "wse_sram.json"
    sram = read_json(sram_path) if sram_path.is_file() else {}
    sync = sram.get("sync_memory", {})
    return {
        "rows": sorted(records, key=lambda row: (row[1], row[0])),
        "categories": categories,
        "task_names": task_names,
        "execution": [min(stamp for stamp, _, _ in starts.values()), kernel_end],
        "cores": cores,
        "physical_cores": [[core["capacity"], core["reserve"]] for core in sram.get("cores", ())],
        "global_kv": {name: layout["global_kv"][name] for name in ("offset", "bytes", "window_bytes")},
        "sync": {
            "capacity": sync.get("bytes"),
            "calendar_offset": sync.get("calendar_offset"),
            "dma_offset": sync.get("dma_offset"),
        },
        "scratch": layout["scratch"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Complete, single-launch decode directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if read_json(args.run / "manifest.json").get("layer_calendar"):
        calendar_replay.build(args.run, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    swimlane = args.output / f"{args.run.name}-communication.json"
    communication = Communication(args.run)
    report = communication.result(swimlane)
    data = replay_data(args.run, read_json(swimlane), communication)
    data["head_owned_qkv"] = report["manifest"].get("head_owned_qkv", False)
    data["qkv_column_cuts"] = report["manifest"].get("qkv_column_cuts", ())
    data["paired_context"] = report["manifest"].get("paired_context", False)
    data["output_column_cuts"] = report["manifest"].get("output_column_cuts", ())
    data["output_context_slices"] = report["manifest"].get("output_context_slices", False)
    data["output_carry_pes"] = output_carry_pes(report["manifest"], 4)
    data["packed_residual"] = report["manifest"].get("packed_residual", False)
    data["shared_hidden_rms"] = report["manifest"].get("shared_hidden_rms", False)
    data["shared_attention_rms"] = report["manifest"].get("shared_attention_rms", False)
    data["down_column_groups"] = report["manifest"].get("down_column_groups", False)
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    output = args.output / "memory-replay.html"
    output.write_text(template.replace("__DATA__", payload).replace("__TRACE_URL__", escape(swimlane.name, quote=True)))
    print(output.resolve())


if __name__ == "__main__":
    main()
