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
from pathlib import Path

from . import gm_report
from .memory_events import correlate_accesses


def build_report(capture, annotations, swimlane):
    if capture.get("mode", "all") != "all":
        raise ValueError("replaying memory placement requires an all-access capture")
    return correlate_accesses(capture, swimlane, annotations)


def write_report(directory, annotations=None, output=None):
    directory = Path(directory)
    inputs = [
        directory / "memory_accesses.json",
        Path(annotations) if annotations else directory / "memory_annotations.json",
        directory / "merged_swimlane.json",
    ]
    destination = Path(output) if output else directory / "wse_memory_report.html"
    sources = [
        *inputs,
        directory / "chip_swimlane_records.json",
        directory / "memory_access_records.jsonl",
        *directory.glob("memory_access_records.jsonl.*"),
    ]
    layout = directory / "wse_gm_layout.json"
    if any(path.exists() and destination.exists() and destination.samefile(path) for path in [*sources, layout]):
        raise ValueError("report output would overwrite an input")
    capture, labels, trace = inputs
    annotations = json.loads(labels.read_text(encoding="utf-8")) if annotations or labels.exists() else None
    capture = json.loads(capture.read_text(encoding="utf-8"))
    if "devices" in capture:
        if any(path.exists() and layout.exists() and layout.samefile(path) for path in sources):
            raise ValueError("GM layout output would overwrite an input")
        summary = gm_report.summarize(capture, annotations)
        gm_report.write(summary, directory, destination)
        return destination
    report = build_report(capture, annotations, json.loads(trace.read_text(encoding="utf-8")))
    # Browser JSON numbers cannot retain every uint64_t synchronization value.
    for row in report["sync_accesses"]:
        for key in ("observed", "written"):
            if key in row:
                row[key] = str(row[key])
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    destination.write_text(template.replace("{{REPORT_DATA}}", payload), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        print(write_report(args.directory, args.annotations, args.output))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Cannot build WSE memory report: {exc}\n")


if __name__ == "__main__":
    main()
