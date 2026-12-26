# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Barrier success requires same-dispatch kernels, all members and real releases."""

import json

import pytest

from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.capture_export import _join_local_chip_traces
from simpler_setup.tools.wse.group_trace import (
    _metadata,
    append_barrier_events,
    append_domain_barriers,
    generate_group_trace,
)
from simpler_setup.tools.wse.swimlane import generate_wse_trace


def recording(run=1, filename=None):
    identity = dict(
        owner_instance_id="0700000000000000",
        host_pid=1000,
        barrier_file=filename or f"wse_barriers.run{run}.jsonl",
        run_id=run,
        endpoint_dispatch_id=run,
        pipeline_generation=run,
        pipeline_slot=0,
        chip_rank=0,
        local_capture_index=max(0, run - 1),
        task_slot=0,
        group_index=0,
        group_size=1,
        device_id=3,
    )
    header = dict(record="header", version=2, clock="CLOCK_MONOTONIC", capture_id="capture", **identity)
    rows = []

    def event(kind, phase, rank, stamp):
        rows.append(
            dict(
                record="event",
                kind=kind,
                phase=phase,
                monotonic_ns=stamp + run * 100,
                task_id=0,
                block_idx=rank,
                core_id=(2, 6)[rank],
                pe_id=(1, 3)[rank],
                group_id=0,
                group_generation=1,
                group_root_device=3,
                group_device_count=1,
                epoch=1,
                rank=rank,
                member_count=2,
                **identity,
            )
        )

    for kind, phase, stamps in (
        ("startup", "arrive", (10, 18)),
        ("startup", "release", (20, 21)),
        ("kernel", "begin", (30, 32)),
        ("group", "arrive", (40, 45)),
        ("group", "release", (50, 51)),
        ("kernel", "end", (80, 82)),
    ):
        for rank, stamp in enumerate(stamps):
            event(kind, phase, rank, stamp)
    return header, rows


def write(directory, header, rows, *, footer=True):
    for seq, row in enumerate(rows):
        row["seq"] = seq
    records = [header, *rows]
    if footer:
        records.append(dict(record="footer", events=len(rows)))
    path = directory / header["barrier_file"]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_last_arrival_startup_and_kernel_share_physical_tracks(tmp_path):
    write(tmp_path, *recording())
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete"
    assert trace["metadata"]["startup_rounds"] == trace["metadata"]["barrier_rounds"] == 1
    events = trace["traceEvents"]
    tracks = {(e["pid"], e["tid"]) for e in events if e.get("cat") == "wse.kernel"}
    waits = [e for e in events if e.get("cat") == "wse.sync.barrier"]
    assert {(e["pid"], e["tid"]) for e in waits} == tracks
    last = [e for e in waits if e["args"]["last_arrival"]]
    assert len(last) == 2 and all((e["args"]["core_id"], e["args"]["pe_id"]) == (6, 3) for e in last)
    assert {e["args"]["phase"] for e in waits} == {"startup", "kernel"}
    assert all("Device" in e["args"]["name"] for e in events if e["name"] == "process_name")


@pytest.mark.parametrize("fault", ["missing-release", "wrong-run-kernel", "missing-footer"])
def test_faults_are_preserved_and_not_rendered_as_success(tmp_path, fault):
    header, rows = recording()
    if fault == "missing-release":
        rows = [r for r in rows if not (r["kind"] == "group" and r["phase"] == "release" and r["rank"] == 1)]
    elif fault == "wrong-run-kernel":
        for row in rows:
            if row["kind"] == "kernel":
                row["run_id"] = 99
    write(tmp_path, header, rows, footer=fault != "missing-footer")
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == ("mismatched" if fault == "wrong-run-kernel" else "incomplete")
    assert trace["metadata"]["diagnostics"]
    if fault != "missing-footer":
        assert not any(e.get("name") == "Group barrier release" for e in trace["traceEvents"])


def test_shared_prefix_retains_separate_dispatches(tmp_path):
    write(tmp_path, *recording(1))
    write(tmp_path, *recording(2))
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete"
    assert trace["metadata"]["dispatches"] == 2
    assert trace["metadata"]["kernel_intervals"] == 4
    assert trace["metadata"]["barrier_rounds"] == 2
    assert {e["args"]["run_id"] for e in trace["traceEvents"] if e.get("cat") == "wse.kernel"} == {1, 2}


def test_reused_direct_identity_keeps_barriers_in_their_own_file(tmp_path):
    for suffix in ("a", "b"):
        write(tmp_path, *recording(0, f"wse_barriers.{suffix}.jsonl"))
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete"
    assert trace["metadata"]["dispatches"] == 2
    assert trace["metadata"]["barrier_rounds"] == 2


@pytest.mark.parametrize(
    ("mixed", "missing_pe", "expected_intervals"),
    [(False, False, 0), (True, False, 12), (True, True, 11)],
    ids=["executor-only", "mixed", "missing-pe-zero"],
)
def test_only_physical_pe_calls_require_barrier_evidence(tmp_path, mixed, missing_pe, expected_intervals):
    header, template = recording()
    metadata = dict(
        wse_swimlane_version=3,
        device_clock_domain="host_monotonic_ns",
        core_count=7,
        pes_per_core=4,
        barrier_files=[header["barrier_file"]],
    )
    cores = (2,) if mixed else (2, 6, 2)
    placements = [(0, 1, 2, 3), (None,), (3, 1), (None,)] * 2 if mixed else [(None,)]
    records, tasks, rows = [], [], []
    for task, pes in enumerate(placements):
        mode = "SINGLE_THREAD" if pes == (None,) else "MULTI_THREAD"
        tasks.append(dict(task_id=task, block_num=len(cores), mode=mode, sync_start=False, waits=[]))
        for block, core in enumerate(cores):
            for rank, pe in enumerate(pes):
                call = dict(task_id=task, block_idx=block, core_id=core, pe_id=pe)
                prefix = "CORE_KERNEL" if pe is None else "KERNEL"
                for phase, delta in (("begin", 1), ("end", -1)):
                    stamp = 100 * (len(records) + 1)
                    kind = f"{prefix}_{phase.upper()}"
                    records.append(dict(kind=kind, seq=len(records), monotonic_ns=stamp, mode=mode, **call))
                    if pe is not None and not (missing_pe and task == 0 and pe == 0):
                        row = dict(template[0], kind="kernel", phase=phase, rank=rank, member_count=len(pes))
                        rows.append(dict(row, monotonic_ns=stamp + delta, **call))
    write(tmp_path, header, rows)
    trace = generate_wse_trace(dict(metadata=metadata, chip_swimlane_level=2, tasks=tasks, pe_records=records))
    append_barrier_events(trace, tmp_path, {"capture_id": header["capture_id"]})
    slices = [e for e in trace["traceEvents"] if e.get("cat") == "wse.kernel"]
    assert len(slices) == (16 if mixed else 3)
    assert sum(e["args"]["pe_id"] is None for e in slices) == (4 if mixed else 3)
    evidence = trace["metadata"]["barrier_evidence"]
    assert evidence["kernel_intervals"] == expected_intervals
    assert evidence["status"] == ("incomplete" if missing_pe else "complete"), evidence["diagnostics"]
    if missing_pe:
        assert evidence["diagnostics"] == [
            {"status": "incomplete", "message": "missing barrier evidence for 1 observed kernels"}
        ]


@pytest.mark.parametrize("selection", [{}, {"selected_tasks": [0]}, {"projected_tasks": [0]}])
def test_merged_pe_traces_select_recordings_by_file_with_identical_start_times(tmp_path, selection):
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for suffix in ("a", "b", "unrelated"):
        write(tmp_path, *recording(0, f"wse_barriers.{suffix}.jsonl"))

    def capture(suffix):
        name = f"wse_barriers.{suffix}.jsonl"
        metadata = {"timeline_origin_ns": 10, "pe_start_ns": 10, "barrier_files": [name], "chip_swimlane_level": 2}
        events = []
        for block, (core, pe) in enumerate(((2, 1), (6, 3))):
            args = {"name": f"Core {core} / PE {pe}"}
            events.append({"ph": "M", "name": "thread_name", "pid": 1, "tid": block, "args": args})
            kernel = {"task": 0, "block_idx": block, "core_id": core, "pe_id": pe, "barrier_file": name}
            events.append({"ph": "X", "cat": "wse.kernel", "ts": 0, "dur": 0.08, "args": kernel})
        return {"metadata": metadata, "traceEvents": events}

    trace = _join_local_chip_traces(paths, capture("a"), [capture("b")])
    assert {e["args"]["recording_file"] for e in trace["traceEvents"] if e["ph"] == "X"} == {p.name for p in paths}
    append_barrier_events(trace, tmp_path, {"capture_id": "capture", **selection})
    evidence = trace["metadata"]["barrier_evidence"]
    assert evidence["status"] == "complete"
    assert evidence["dispatches"] == 2 and evidence["kernel_intervals"] == 4


def test_missing_recording_does_not_fall_back_to_another_file(tmp_path):
    write(tmp_path, *recording(0, "wse_barriers.other.jsonl"))
    rows, headers, issues = read_records(tmp_path, barrier_files={"wse_barriers.missing.jsonl"})
    assert not rows and not headers
    assert [i["status"] for i in issues] == ["incomplete"]


def test_wrong_dispatch_sidecar_cannot_supply_kernels(tmp_path):
    header, rows = recording()
    write(tmp_path, header, rows)
    (tmp_path / "dispatch_identity.json").write_text(json.dumps({"run_id": 99}))
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "mismatched"
    assert trace["metadata"]["kernel_intervals"] == 0


def domain_recording(device):
    header, template = recording(1, f"wse_barriers.device{device}.jsonl")
    identity = {key: header[key] for key in template[0] if key in header and key != "record"}
    identity.update(
        device_id=device, host_pid=1000 + device, chip_rank=device, group_index=int(device == 3), group_size=3
    )
    header.update(identity)
    rows = []
    for local in range(2):
        rank = 2 * int(device == 3) + local
        base = {**template[0], **identity, "core_id": 2, "pe_id": 2 + local, "block_idx": 0, "task_id": device + 1}
        for phase, stamp in (("begin", 100), ("end", 300)):
            rows.append({**base, "kind": "kernel", "phase": phase, "monotonic_ns": stamp})
        for epoch in (1, 2):
            for phase, stamp in (("arrive", 100 + epoch * 50 + rank), ("release", 110 + epoch * 50 + rank)):
                rows.append(
                    {
                        **base,
                        "kind": "group",
                        "phase": phase,
                        "rank": rank,
                        "member_count": 4,
                        "monotonic_ns": stamp,
                        "epoch": epoch,
                        "group_root_device": 0,
                        "group_device_count": 2,
                    }
                )
    return header, rows


def test_domain_group_joins_different_dispatches_on_actual_pe_tracks(tmp_path):
    for device in (0, 3):
        write(tmp_path, *domain_recording(device))
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete"
    assert trace["metadata"]["barrier_rounds"] == 2
    waits = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.barrier"]
    assert len(waits) == 8
    assert {(e["args"]["device_id"], e["args"]["pe_id"]) for e in waits} == {(d, p) for d in (0, 3) for p in (2, 3)}
    assert all(e["args"]["device_id"] == 3 and e["args"]["pe_id"] == 3 for e in waits if e["args"]["last_arrival"])
    flows = [e for e in trace["traceEvents"] if e.get("name") == "Group barrier release"]
    assert len(flows) == 16
    assert any(e["ph"] == "f" and e["pid"] == 1 for e in flows)


@pytest.mark.parametrize("fault", ["missing-release", "wrong-run-kernel"])
def test_domain_group_does_not_accept_missing_or_foreign_evidence(tmp_path, fault):
    write(tmp_path, *domain_recording(0))
    header, rows = domain_recording(3)
    if fault == "missing-release":
        rows = [
            r
            for r in rows
            if not (r["kind"] == "group" and r["phase"] == "release" and r["epoch"] == 1 and r["rank"] == 3)
        ]
    else:
        for row in rows:
            if row["kind"] == "kernel":
                row["run_id"] = 99
    write(tmp_path, header, rows)
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == ("incomplete" if fault == "missing-release" else "mismatched")
    assert trace["metadata"]["diagnostics"]


@pytest.mark.parametrize("missing_binding", [False, True])
def test_merged_domain_waits_use_only_kernels_validated_by_each_device(tmp_path, missing_binding):
    evidence = []
    for device in (0, 3):
        header, rows = domain_recording(device)
        write(tmp_path, header, rows)
        issues = []
        kernels, rounds = associate(rows, issues, include_domain=False)
        assert not issues and not rounds
        if missing_binding and device == 3:
            kernels.clear()
        evidence.append({"device_id": device, **_metadata({header["barrier_file"]: header}, kernels, rounds, issues)})
    trace = generate_group_trace(tmp_path)
    trace["traceEvents"] = [e for e in trace["traceEvents"] if e.get("cat") not in {"wse.sync.barrier", "flow"}]
    trace["metadata"].update(memory_capture_id="capture", barrier_evidence=evidence)
    append_domain_barriers(trace, tmp_path)
    assert trace["metadata"]["domain_barrier_evidence"]["status"] == ("mismatched" if missing_binding else "complete")
    kernels = {(e["pid"], e["tid"]) for e in trace["traceEvents"] if e.get("cat") == "wse.kernel"}
    waits = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.barrier"]
    assert {(e["pid"], e["tid"]) for e in waits} <= kernels
    assert len(waits) == (4 if missing_binding else 8)
    assert all(e["args"]["status"] == ("incomplete or mismatched" if missing_binding else "complete") for e in waits)


def test_older_recording_requests_recapture_without_inferred_members(tmp_path):
    header, rows = recording()
    write(tmp_path, {**header, "version": 1}, rows)
    records, headers, issues = read_records(tmp_path)
    assert not records and not headers
    assert issues[0]["status"] == "mismatched"
    assert "recapture" in issues[0]["message"]


def test_shared_group_round_spans_two_tasks(tmp_path):
    header, rows = recording()
    for row in rows:
        row["task_id"] = row["rank"]
        row["block_idx"] = 0
        if row["kind"] == "startup":
            row["rank"] = 0
            row["member_count"] = 1
    write(tmp_path, header, rows)
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete", trace["metadata"]
    assert trace["metadata"]["barrier_rounds"] == 1
    assert trace["metadata"]["startup_rounds"] == 2
    waits = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.barrier" and e["args"]["kind"] == "group"]
    assert {e["args"]["task_id"] for e in waits} == {0, 1}


def test_shared_group_release_cannot_move_to_another_task(tmp_path):
    header, rows = recording()
    for row in rows:
        if row["kind"] == "group" and row["phase"] == "release" and row["rank"] == 1:
            row["task_id"] = 99
    write(tmp_path, header, rows)
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "mismatched"
    assert any("endpoint or Block changed" in issue["message"] for issue in trace["metadata"]["diagnostics"])
