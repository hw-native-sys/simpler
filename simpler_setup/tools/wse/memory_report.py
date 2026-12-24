# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate an offline report from one WSE access capture and its application annotations."""

import argparse
import json
import os
from html import escape
from itertools import chain
from pathlib import Path
from urllib.parse import quote

from . import gm_report
from .memory_capture import RUN, SUMMARY
from .memory_events import correlate_accesses


def build_report(capture, annotations, swimlane):
    if capture.get("mode", "all") != "all":
        raise ValueError("replaying memory placement requires an all-access capture")
    report = correlate_accesses(capture, swimlane, annotations)
    origin = swimlane["metadata"]["timeline_origin_ns"]
    for row in report.get("runtime_activity", ()):
        for group in row["groups"]:
            group["first"] -= origin
            group["last"] -= origin
    return report


def _window_grid(windows: dict[str, int]) -> str:
    labels = {"host": "Host", "global": "Global memory", "sync": "Sync SRAM"}
    core_keys = sorted((k for k in windows if k.startswith("core-")), key=lambda k: int(k[5:]))
    keys = ["host", *sorted(windows.keys() - set(core_keys)), *core_keys]
    return "".join(
        f'<span class="window-node" data-key="{escape(key)}">'
        f"{escape('Core ' + key[5:] if key.startswith('core-') else labels.get(key, key))}</span>"
        for key in keys
    )


def _select_replay(report, capture, selection):
    scopes = chain(capture["kernel_scopes"], capture.get("local_copies", ()))
    if not any(all(scope[k] == v for k, v in selection.items()) for scope in scopes):
        raise ValueError("no captured PE invocation matches the replay selection")
    task, core, pe = (selection.get(k) for k in ("task_id", "core_id", "pe_id"))

    def matches_pe(core_id, pe_id):
        return (core is None or core_id == core) and (pe is None or pe_id == pe)

    def matches(task_id, core_id, pe_id):
        return (task is None or task_id == task) and matches_pe(core_id, pe_id)

    accesses = report["accesses"]
    report["replay_selection"] = selection
    report["captured_pe_accesses"] = sum(a["actor"] == "pe" for a in accesses)
    report["accesses"] = [a for a in accesses if a["actor"] == "host" or matches(a.get("task"), a["core"], a["pe"])]
    if "runtime_activity" in report:
        # Runtime has physical issuers but no kernel task identity.
        report["runtime_activity"] = [
            r for r in report["runtime_activity"] if r["actor"] == "host" or matches_pe(r["core"], r["pe"])
        ]
    sync = report["sync_accesses"]
    visible = [i for i, a in enumerate(sync) if matches(a["task_id"], a["issuer_core_id"], a["pe_id"])]
    report["sync_accesses"] = [sync[i] for i in visible]
    indices = {old: new for new, old in enumerate(visible)}
    for protocol in report["sync_protocols"]:
        edge = protocol["edge"]
        if edge:
            protocol["edge"] = [indices[i] for i in edge] if all(i in indices for i in edge) else None
    report["empty_pto_calls"] = [
        a for a in report["empty_pto_calls"] if matches(a["task_id"], a["issuer_core_id"], a["pe_id"])
    ]


def write_report(directory, annotations=None, output=None, *, task=None, core=None, pe=None):
    directory = Path(directory)
    inputs = [
        directory / "memory_accesses.json",
        Path(annotations) if annotations else directory / "memory_annotations.json",
        directory / "merged_swimlane.json",
    ]
    selection = {k: v for k, v in (("task_id", task), ("core_id", core), ("pe_id", pe)) if v is not None}
    if any(v < 0 for v in selection.values()) or (pe is not None and core is None):
        raise ValueError("select nonnegative IDs and include --core with --pe")
    suffix = "".join(f"-{k.removesuffix('_id')}{v}" for k, v in selection.items())
    destination = Path(output) if output else directory / f"wse_memory_report{suffix}.html"
    sources = [
        *inputs,
        directory / RUN,
        directory / SUMMARY,
        directory / "chip_swimlane_records.json",
        directory / "memory_access_records.jsonl",
        *directory.glob("memory_access_records.jsonl.*"),
    ]
    layout = directory / "wse_gm_layout.json"
    if any(path.exists() and destination.exists() and destination.samefile(path) for path in [*sources, layout]):
        raise ValueError("report output would overwrite an input")
    capture, labels, trace = inputs
    if not capture.is_file() and (directory / SUMMARY).is_file():
        from . import whole_run  # noqa: PLC0415

        if whole_run.is_large_capture(directory):
            if selection:
                raise ValueError(
                    "select a task or PE in the whole-run report, or export exact events with wse.memory_capture --task"
                )
            summary = whole_run.ensure_summary(directory)
            if summary.get("memory_capture", True) is False:
                raise ValueError("memory collection was disabled for this run")
            if "devices" in summary:
                raise ValueError("open the per-Device memory reports in this recording")
            return whole_run.write_report(
                directory, summary, json.loads(trace.read_bytes()), output=destination, annotations=annotations
            )
    annotations = json.loads(labels.read_text(encoding="utf-8")) if annotations or labels.exists() else None
    capture = json.loads(capture.read_text(encoding="utf-8"))
    if "devices" in capture:
        if selection:
            raise ValueError("task and PE replay selection requires a single-device capture")
        if any(path.exists() and layout.exists() and layout.samefile(path) for path in sources):
            raise ValueError("GM layout output would overwrite an input")
        summary = gm_report.summarize(capture, annotations)
        gm_report.write(summary, directory, destination)
        return destination
    report = build_report(capture, annotations, json.loads(trace.read_text(encoding="utf-8")))
    if selection:
        _select_replay(report, capture, selection)
    del capture
    # Browser JSON numbers cannot retain every uint64_t synchronization value.
    for row in report["sync_accesses"]:
        for key in ("observed", "written"):
            if key in row:
                row[key] = str(row[key])
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    trace_link = quote(os.path.relpath(trace.resolve(), destination.parent.resolve()))
    template = template.replace("{{SWIMLANE_LINK}}", trace_link)
    template = template.replace("{{WINDOW_GRID}}", _window_grid(report["windows"]))
    destination.write_text(template.replace("{{REPORT_DATA}}", payload), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--task", type=int, help="display accesses issued by PEs executing this task")
    parser.add_argument("--core", type=int, help="limit the replay to accesses issued by PEs on this Core")
    parser.add_argument("--pe", type=int, help="limit the replay to this PE on --core")
    args = parser.parse_args()
    try:
        print(write_report(args.directory, args.annotations, args.output, task=args.task, core=args.core, pe=args.pe))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Cannot build WSE memory report: {exc}\n")


if __name__ == "__main__":
    main()
