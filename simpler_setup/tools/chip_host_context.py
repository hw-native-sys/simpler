# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Attach current-invocation Host orchestration to a paired single-chip timeline."""

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from ._runtime_dispatch import execution_sequence
from .containment import _HOST_IDENTITY_FIELDS
from .hbg.resource_view import host_orch_events
from .trace_clock import shift_timestamp_details

IDENTITY = ("os_pid", "host_invocation", *_HOST_IDENTITY_FIELDS)


def _selected_run(host, chip):
    hm, dm = host["metadata"], chip["metadata"]
    hs, ds = hm.get("split_view", {}), dm.get("split_view", {})
    if not hs.get("pair_id") or hs.get("pair_id") != ds.get("pair_id"):
        raise ValueError("Host and device pair identity does not match")
    alignment = ds.get("source_clock_alignment")
    if (
        not alignment
        or alignment.get("status") not in ["bounded", "exact"]
        or alignment != hs.get("source_clock_alignment")
    ):
        raise ValueError("Host and device source clock alignment does not match")
    if hs.get("source_timeline_origin_ns") != ds.get("source_timeline_origin_ns"):
        raise ValueError("source Host clock origin does not match")
    sequence = execution_sequence(dm)
    sequences = {
        args["execution_sequence"] for e in chip["traceEvents"] if "execution_sequence" in (args := e.get("args", {}))
    }
    if sequence is None or sequences != {sequence}:
        raise ValueError("current Host context requires one selected Device execution")
    placement_identity = alignment.get("host_identity")
    if not placement_identity or not all(k in placement_identity for k in IDENTITY):
        raise ValueError("selected device clock placement lacks full Host identity")
    runs = [
        r for r in hm.get("host_orch", {}).get("runs", []) if all(r.get(k) == placement_identity[k] for k in IDENTITY)
    ]
    if len(runs) != 1:
        raise ValueError("selected device clock placement has no unique full native Host identity")
    run = runs[0]
    invocation = dm["collection"].get("host_invocation")
    if invocation != {"pid": run["os_pid"], "inv": run["host_invocation"]}:
        raise ValueError("Host identity does not match the selected device clock placement")
    launches = [
        p
        for p in hm["host_orch"].get("point_timestamps", [])
        if p["name"] == "dispatch" and all(p["args"].get(k) == run[k] for k in IDENTITY)
    ]
    if len(launches) != 1 or launches[0]["ts_ns"] != run["start_ns"]:
        raise ValueError("selected Host launch identity or timestamp does not match")
    return run


def attach_host_orch(host, chip) -> dict[str, Any]:
    """Add one Host detail group using the saved shared origin and alignment.

    Only display coordinates change. Host intervals and device relative spacing
    remain exact; cross-domain placement keeps its original uncertainty.
    """
    if any(e.get("pid") not in [2, 3, 4, 6, 7] for e in chip["traceEvents"]):
        raise ValueError("input must be the standalone single-chip device view")
    run = _selected_run(host, chip)
    hm, dm = host["metadata"], chip["metadata"]
    selected_passes = [
        one
        for one in hm.get("host_orch", {}).get("passes", [])
        if one["pid"] == run["os_pid"] and one["inv"] == run["host_invocation"]
    ]
    if any(one.get("dropped", 0) for one in selected_passes):
        raise ValueError("selected Host detail is incomplete")
    source_events, _ = host_orch_events(selected_passes, hm["timeline_origin_ns"])
    detail = [
        copy.deepcopy(e)
        for e in source_events
        if e.get("pid") == hm.get("host_orch", {}).get("detail_pid", 1)
        and e.get("ph") != "M"
        and all(e.get("args", {}).get(k) == run[k] for k in ["os_pid", "host_invocation", "run_id"])
    ]
    if not detail:
        raise ValueError("Host detail unavailable for the selected native invocation")
    if any(any(k in e["args"] and e["args"][k] != run[k] for k in IDENTITY) for e in detail):
        raise ValueError("Host detail identity disagrees with selected launch")
    if any(e.get("ph") != "X" for e in detail):
        raise ValueError("Host context expects recorded work intervals")
    hm, dm = host["metadata"], chip["metadata"]
    # Match the offset relation as well as the absolute Host-domain origins.
    for metadata in [hm, dm]:
        split = metadata["split_view"]
        if metadata["timeline_origin_ns"] != split["source_timeline_origin_ns"] + round(
            split["source_time_offset_us"] * 1000
        ):
            raise ValueError("view clock origin does not match saved source mapping")
    delta = (hm["timeline_origin_ns"] - dm["timeline_origin_ns"]) / 1000
    for e in detail:
        e["ts"] += delta
        e["args"] = shift_timestamp_details(e["args"], -delta)
        e["args"].update(source_host_group=hm.get("host_orch", {}).get("detail_pid", 1), display_group=1)
        e["pid"] = 1
    events = copy.deepcopy(chip["traceEvents"])
    used = {e["tid"] for e in detail}
    labels = [
        copy.deepcopy(e)
        for e in source_events
        if e.get("pid") == hm.get("host_orch", {}).get("detail_pid", 1) and e.get("tid") in used and e.get("ph") == "M"
    ]
    for e in labels:
        e["pid"] = 1
    events += (
        labels
        + detail
        + [
            dict(ph="M", pid=1, name="process_name", args=dict(name=f"1 Host Orch / L3 run{run['run_id']}")),
            dict(ph="M", pid=1, name="process_sort_index", args=dict(sort_index=1)),
        ]
    )
    offset = round(min(e["ts"] for e in events if "ts" in e) * 1000) / 1000
    for e in events:
        if "ts" in e:
            e["ts"] -= offset
        if "args" in e:
            e["args"] = shift_timestamp_details(e["args"], offset)
    metadata = shift_timestamp_details(copy.deepcopy(dm), offset)
    metadata["timeline_origin_ns"] = dm["timeline_origin_ns"] + round(offset * 1000)
    metadata["split_view"]["source_time_offset_us"] += offset
    metadata["split_view"]["time_axis"] = "shared Host/device placement relative to current invocation context"
    metadata["layout"] = "l3_chip_swimlane_with_host_orch"
    metadata["host_orch_context"] = dict(
        native_identity={k: run[k] for k in IDENTITY},
        launch_timestamp_ns=run["start_ns"],
        launch_timestamp_us=(run["start_ns"] - metadata["timeline_origin_ns"]) / 1000,
        source_host_origin_ns=hm["timeline_origin_ns"],
        source_device_origin_ns=dm["timeline_origin_ns"],
        original_device_events_shift_us=-offset,
        host_detail_events=len(detail),
        clock_alignment=copy.deepcopy(dm["split_view"]["source_clock_alignment"]),
        source="paired current invocation Host Orch Detail; full Host timeline stays in HostTrace",
        limitation="source cross-domain placement uncertainty is retained; no new calibration",
    )
    return dict(chip, traceEvents=events, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    result = attach_host_orch(json.loads(args.host.read_text()), json.loads(args.device.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"))


if __name__ == "__main__":
    main()
