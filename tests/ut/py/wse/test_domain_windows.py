# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DFX keeps remote physical SRAM ownership distinct from executing Core identity."""

import json

import pytest

from simpler_setup.tools.wse import memory_capture
from simpler_setup.tools.wse.memory_capture import _access_locality, _Windows


def test_domain_windows_keep_device_core_and_sync_word_identity():
    windows = _Windows()
    windows.add(dict(owner=7, base=1000, bytes=128, core_id=2))
    windows.add(dict(owner=7, base=2000, bytes=128, core_id=2, source_device_id=3))
    windows.add(dict(owner=7, base=3000, bytes=64, core_id=-2, app_bytes=32))
    windows.add(dict(owner=7, base=4000, bytes=32, core_id=-2, app_bytes=32, source_device_id=3))
    local, peer = windows.location(1008, 8), windows.location(2008, 8)
    assert "source_device_id" not in local
    assert peer == dict(memory="local", core_id=2, source_device_id=3, offset=8, bytes=8)
    assert _access_locality({**local, "actor": "pe", "issuer_core_id": 2}, 0) == "local"
    assert _access_locality({**peer, "actor": "pe", "issuer_core_id": 2}, 0) == "remote"
    assert windows.location(4008, 8) == dict(memory="sync", source_device_id=3, offset=8, bytes=8)
    with pytest.raises(ValueError, match="private calendar"):
        windows.location(3032, 8)
    with pytest.raises(ValueError, match="exceeds"):
        windows.location(4032, 8)
    windows.add(dict(owner=7, base=5000, bytes=128, core_id=7, source_device_id=3))
    assert 7 not in windows.cores
    with pytest.raises(ValueError, match="duplicate"):
        windows.add(dict(owner=7, base=6000, bytes=128, core_id=2, source_device_id=3))


def test_dma_requires_the_issuer_to_own_the_sram_source(tmp_path):
    windows = _Windows()
    windows.add(dict(owner=7, base=1000, bytes=128, core_id=2))
    windows.add(dict(owner=7, base=2000, bytes=128, core_id=6, source_device_id=3))
    row = dict(
        owner=7,
        rows=1,
        row_bytes=4,
        issuer_core_id=2,
        src=2000,
        src_stride_bytes=4,
        dst=1000,
        dst_stride_bytes=4,
        pe_id=1,
        request_id=2,
        monotonic_ns=5,
    )
    with pytest.raises(ValueError, match="DMA source"):
        list(windows.dma(row, "all", 0))
    windows.add(dict(owner=7, base=3000, bytes=128, core_id=6))
    with pytest.raises(ValueError, match="DMA source"):
        list(windows.dma({**row, "src": 3000}, "remote", 0))
    push = {**row, "src": 1000, "dst": 2000}
    local, remote = list(windows.dma(push, "all", 0))
    assert local["op"] == "read" and local["core_id"] == 2
    assert remote["op"] == "write" and remote["source_device_id"] == 3
    assert list(windows.dma(push, "remote", 0)) == [remote]
    with pytest.raises(ValueError, match="DMA source"):
        list(windows.dma({**push, "issuer_core_id": 0}, "all", 0))

    # A copy has a task ID but no kernel interval. Its drain count is independent of the footer.
    header = dict(kind="capture", version=2, capture_id="a" * 32, mode="all", tile_detail="semantic")
    window = dict(kind="window", owner=7, base=1000, bytes=128, core_id=2)
    copy = dict(row, kind="local_copy", task_id=3, block_idx=1, move=2, end_ns=6)
    copy.update(src=1000, dst=1004, rows=2, src_stride_bytes=8, dst_stride_bytes=8)
    drain = dict(
        kind="dispatch",
        pe_start_ns=4,
        end_ns=7,
        completed=1,
        communication_tasks=1,
        kernels=0,
        arrivals=0,
        copies=1,
        aliases=0,
        pushes=0,
        requests=0,
        bytes=0,
    )
    close = dict(kind="close", owner=7)
    footer = dict(kind="end", pe_records=0, host_records=0, tile_records=0, local_copy_records=1, dispatch_records=1)
    source = tmp_path / "capture"
    source.mkdir()
    (source / memory_capture.RAW).write_text("\n".join(map(json.dumps, [header, window, copy, drain, close, footer])))
    view = json.loads(memory_capture.convert(source, projected=frozenset({3})).read_bytes())
    read, write = view["accesses"]
    assert read["ranges"] == [[0, 4], [8, 4]] and write["ranges"] == [[4, 4], [12, 4]]
    assert all(r["actor"] == "pe" and r["measured_bytes"] == 8 for r in (read, write))
    footer["local_copy_records"] = 0
    with pytest.raises(ValueError, match="local copy coverage"):
        memory_capture.resolve_records(map(json.dumps, [header, window, drain, close, footer]), summary=True)


def _local_transfer_records():
    return [
        dict(kind="capture", version=2, capture_id="a" * 32, mode="all", tile_detail="semantic"),
        dict(kind="window", owner=7, base=1000, bytes=128, core_id=2),
        dict(
            kind="local_copy",
            owner=7,
            issuer_core_id=2,
            pe_id=1,
            task_id=0,
            block_idx=0,
            src=1000,
            dst=1016,
            rows=1,
            row_bytes=4,
            src_stride_bytes=4,
            dst_stride_bytes=4,
            monotonic_ns=5,
            end_ns=6,
        ),
        dict(
            kind="dispatch",
            pe_start_ns=4,
            end_ns=10,
            completed=1,
            kernels=0,
            copies=1,
            aliases=0,
            pushes=0,
            requests=0,
            bytes=0,
        ),
        dict(kind="close", owner=7),
        dict(kind="end", pe_records=0, host_records=0, tile_records=0, local_copy_records=1, dispatch_records=1),
    ]


def test_single_transfer_capture_round_trip(tmp_path):
    from simpler_setup.tools.wse import memory_events, whole_run  # noqa: PLC0415
    from simpler_setup.tools.wse.capture_export import _native_trace  # noqa: PLC0415

    rows = _local_transfer_records()
    (tmp_path / memory_capture.RAW).write_text("\n".join(map(json.dumps, rows)))
    capture = memory_capture.resolve_records(map(json.dumps, rows))
    (copy,) = capture["local_copies"]
    (dispatch,) = capture["managed_dispatches"]
    assert copy["move"] == 0 and [x["move"] for x in capture["accesses"]] == [0, 0]
    assert (dispatch["communication_tasks"], dispatch["arrivals"]) == (1, 0)
    (activity,) = whole_run.ensure_summary(tmp_path)["activity"]
    assert activity["move"] == 0

    # The same implicit fields can appear in a saved event document.
    for item in (copy, *capture["accesses"]):
        del item["move"]
    del dispatch["communication_tasks"], dispatch["arrivals"]
    trace = _native_trace(capture)
    trace["metadata"].update(chip_swimlane_level=2, pe_start_ns=4)
    result = memory_events.correlate_accesses(capture, trace)
    assert result["complete"] and [a["move"] for a in result["accesses"]] == [0, 0]


def test_single_transfer_dispatch_counts_each_push():
    header, window, _, dispatch, close, footer = _local_transfer_records()
    dispatch.update(copies=0, pushes=1, requests=1, bytes=4)
    peer = dict(window, base=2000, core_id=3)
    dma = dict(
        kind="dma",
        owner=7,
        issuer_core_id=2,
        pe_id=1,
        src=1000,
        dst=2000,
        rows=1,
        row_bytes=4,
        src_stride_bytes=4,
        dst_stride_bytes=4,
        request_id=1,
        monotonic_ns=5,
    )
    footer.update(local_copy_records=0, dma_records=1)
    records = [header, window, peer, dma, dispatch, close, footer]
    (receipt,) = memory_capture.resolve_records(map(json.dumps, records), summary=True)["managed_dispatches"]
    assert receipt["communication_tasks"] == receipt["arrivals"] == 1


@pytest.mark.parametrize(
    ("index", "fields", "error"),
    [
        (2, {"block_idx": 1}, "missing move"),
        (2, {"move": -1}, "invalid move"),
        (3, {"communication_tasks": 1}, "incomplete managed dispatch counts"),
        (3, {"arrivals": 0}, "incomplete managed dispatch counts"),
        (3, {"communication_tasks": True, "arrivals": 0}, "invalid communication_tasks"),
        (3, {"communication_tasks": 1, "arrivals": 2}, "invalid managed dispatch arrivals"),
    ],
)
def test_transfer_capture_rejects_inconsistent_metadata(index, fields, error):
    rows = _local_transfer_records()
    rows[index].update(fields)
    with pytest.raises(ValueError, match=error):
        memory_capture.resolve_records(map(json.dumps, rows))


def test_whole_run_keeps_distinct_moves_in_one_block(tmp_path):
    from simpler_setup.tools.wse import whole_run  # noqa: PLC0415

    rows = _local_transfer_records()
    rows[2].update(block_idx=1, move=0)
    rows[3].update(copies=2, communication_tasks=1, arrivals=2)
    rows[-1].update(local_copy_records=2)
    rows.insert(3, dict(rows[2], move=1, monotonic_ns=7, end_ns=8))
    (tmp_path / memory_capture.RAW).write_text("\n".join(map(json.dumps, rows)))
    summary = whole_run.ensure_summary(tmp_path)
    # An incomplete cache must be regenerated from the recorded copies.
    for row in summary["activity"]:
        row.pop("move", None)
    (tmp_path / memory_capture.SUMMARY).write_text(json.dumps(summary))
    summary = whole_run.ensure_summary(tmp_path)
    assert [(r["task"], r["block"], r["move"]) for r in summary["activity"]] == [(0, 1, 0), (0, 1, 1)]
    trace = whole_run.add_to_trace(whole_run.observation_trace(summary), summary)
    args = [e["args"] for e in trace["traceEvents"] if e.get("cat") == "wse.memory.aggregate"]
    assert [(r["block"], r["move"]) for r in args] == [(1, 0), (1, 0), (1, 1), (1, 1)]


def test_collective_dispatch_counts_moves_separately():
    dispatch = dict(
        pe_start_ns=1,
        end_ns=20,
        completed=3,
        communication_tasks=3,
        kernels=0,
        arrivals=2,
        copies=4,
        aliases=0,
        pushes=2,
        requests=2,
        bytes=128,
    )
    copies = [(1, 2), (3, 4), (11, 12), (14, 15)]
    requests = [(5, 0, 1, 1, 64), (10, 36, 1, 1, 64)]

    def check(record, local, remote):
        memory_capture._check_dispatches([record], [], list(local), list(remote), memory=True)

    check(dispatch, copies, requests)
    with pytest.raises(ValueError, match="managed dispatch"):
        check(dict(dispatch, completed=2), copies, requests)
    with pytest.raises(ValueError, match="local copy coverage"):
        check(dispatch, copies[:-1], requests)
    with pytest.raises(ValueError, match="DMA"):
        check(dispatch, copies, requests[:-1])
    with pytest.raises(ValueError, match="DMA"):
        check(dict(dispatch, bytes=127), copies, requests)


def test_mixed_summary_matches_both_managed_and_kernel_dma():
    # One scheduled transfer and one kernel transfer have the same issuer and payload.
    drain = dict(
        pe_start_ns=1,
        end_ns=20,
        completed=2,
        communication_tasks=1,
        arrivals=1,
        kernels=1,
        copies=0,
        aliases=0,
        pushes=1,
        requests=1,
        bytes=64,
    )
    managed, collective = (7, 6, 0, 1, 64), (12, 6, 0, 2, 64)

    def check(*raw):
        memory_capture._check_dispatches([drain], [3], [], list(raw), memory=True, summarize=True)
        memory_capture._check_dispatches([drain], [3], [], [managed, collective], memory=True)

    check(collective, managed)
    for remaining in (managed, collective):
        with pytest.raises(ValueError, match="DMA"):
            check(remaining)
    with pytest.raises(ValueError, match="DMA"):
        check(managed, (12, 6, 0, 3, 64))


def test_dma_report_requires_the_measured_remote_device_and_core():
    from simpler_setup.tools.wse.memory_events import _join_dma_completion  # noqa: PLC0415

    row = dict(issuer_core_id=2, pe_id=1, source_device_id=3)
    access = dict(
        request_id=9,
        op="write",
        stamp=1000,
        window="Device 3 / core-6",
        start=8,
        rows=1,
        row_bytes=4,
        stride_bytes=4,
        measured_bytes=4,
    )
    args = dict(
        pe_id=1,
        src_core=2,
        dst_core=6,
        dst_device_id=3,
        src_offset=0,
        dst_offset=8,
        rows=1,
        row_bytes=4,
        src_stride_bytes=4,
        dst_stride_bytes=4,
        bytes=4,
    )
    ends = {(2, 9): (900, 0)}
    _join_dma_completion(row, access, ends, {"traceEvents": [{"ts": 1, "args": args}]})
    assert (access["dst_device_id"], access["src_core"], access["dma_event_index"]) == (3, 2, 0)
    for field, value in (("dst_device_id", 4), ("dst_device_id", None), ("dst_core", 7)):
        with pytest.raises(ValueError, match="DMA"):
            _join_dma_completion(row, dict(access), ends, {"traceEvents": [{"ts": 1, "args": {**args, field: value}}]})


def test_memory_scopes_distinguish_core_executor_from_pe_zero():
    from simpler_setup.tools.wse.capture_export import _native_trace  # noqa: PLC0415
    from simpler_setup.tools.wse.memory_events import _scope_coverage, _swimlane_slices  # noqa: PLC0415

    scopes = [
        dict(task_id=i, block_idx=0, core_id=2, pe_id=pe, begin_ns=10 * i, end_ns=10 * i + 5)
        for i, pe in enumerate((None, 0))
    ]
    capture = dict(kernel_scopes=scopes, accesses=[], capture_id="mixed", windows=[dict(memory="local", core_id=2)])
    trace = _native_trace(capture)
    lanes = [e["args"]["name"] for e in trace["traceEvents"] if e["name"] == "thread_name"]
    assert [name for name in lanes if name.endswith("/ Executor")] == ["Core 2 / Executor"]
    origin, indexed, slices = _swimlane_slices(trace, scopes)
    assert slices[0]["tid"] != slices[1]["tid"]
    issues = []
    _scope_coverage(capture, origin, indexed, slices, issues)
    assert not issues


def test_remote_only_push_trace_resolves_the_destination():
    from simpler_setup.tools.wse.capture_export import _native_trace  # noqa: PLC0415
    from simpler_setup.tools.wse.memory_events import (  # noqa: PLC0415
        _dma_intervals,
        _join_dma_completion,
        _verify_dma_coverage,
    )

    row = dict(
        actor="dma",
        issuer_core_id=2,
        pe_id=0,
        request_id=1,
        memory="local",
        core_id=2,
        source_device_id=3,
        op="write",
        offset=16,
        rows=2,
        row_bytes=4,
        stride_bytes=8,
        measured_bytes=8,
        monotonic_ns=1000,
    )
    trace = _native_trace(dict(kernel_scopes=[], accesses=[row], capture_id="push", mode="remote", windows=[row]))
    ends = _dma_intervals(trace["traceEvents"], "remote")
    access = dict(row, path="remote", stamp=0, window="Device 3 / core-2", start=16)
    _join_dma_completion(row, access, ends, trace)
    assert access["dst_device_id"] == 3
    _verify_dma_coverage([access], ends, "remote")
    assert "dma_begin_ns" not in access
    trace["traceEvents"][access["dma_event_index"]]["args"]["dst_counter_offset"] = 0
    _join_dma_completion(row, access, ends, trace)
    assert access["dst_counter_offset"] == 0
    with pytest.raises(ValueError, match="DMA endpoint"):
        _join_dma_completion(dict(row, source_device_id=4), access, ends, trace)


def test_gm_grants_preserve_source_offsets_and_retire_only_the_matching_mapping():
    windows = _Windows()
    windows.add(dict(owner=7, base=1000, bytes=128, core_id=-1, gm_domain_id=1, backing_offset=16384))
    for token, base, origin in ((11, 2000, 4096), (12, 3000, 8192)):
        windows.add(
            dict(
                owner=7,
                base=base,
                bytes=128,
                core_id=-1,
                gm_domain_id=0,
                backing_offset=origin,
                mapping_id=token,
                source_byte_origin=origin,
                source_capacity=16384,
                read_only=1,
            )
        )
    first = windows.location(2008, 8)
    second = windows.location(3008, 8)
    assert (first["offset"], first["mapping_offset"], first["mapping_id"]) == (4104, 8, 11)
    assert (second["offset"], second["mapping_offset"], second["mapping_id"]) == (8200, 8, 12)
    with pytest.raises(ValueError, match="read-only"):
        windows.resolve(dict(owner=7, kind="host", op="write", addr=2008, bytes=8, monotonic_ns=1))
    windows.remove(dict(owner=7, mapping_id=11, monotonic_ns=2))
    with pytest.raises(ValueError, match="exceeds"):
        windows.location(2008, 8)
    assert windows.location(3008, 8) == second
    assert len(windows.history) == 3
    with pytest.raises(ValueError, match="unknown"):
        windows.remove(dict(owner=7, mapping_id=11, monotonic_ns=3))
    windows.add(
        dict(
            owner=7,
            base=2000,
            bytes=128,
            core_id=-1,
            gm_domain_id=0,
            backing_offset=12288,
            mapping_id=13,
            source_byte_origin=12288,
            source_capacity=16384,
            read_only=1,
        )
    )
    assert windows.location(2008, 8)["mapping_id"] == 13


def test_gm_report_counts_source_capacity_once_for_multiple_partial_grants():
    from simpler_setup.tools.wse.gm_report import summarize  # noqa: PLC0415

    shared = dict(backing_device=7, backing_inode=19, complete=True, capture_id="grant-capture", accesses=[])
    source = dict(
        **shared,
        device_id=0,
        gm_domain_id=0,
        windows=[
            dict(memory="global", gm_domain_id=0, backing_offset=0, bytes=16384),
        ],
    )
    reader = dict(
        **shared,
        device_id=4,
        gm_domain_id=1,
        windows=[
            dict(memory="global", gm_domain_id=1, backing_offset=16384, bytes=16384),
            dict(
                memory="global",
                gm_domain_id=0,
                backing_offset=4096,
                bytes=4096,
                source_byte_origin=4096,
                source_capacity=16384,
                mapping_id=11,
                read_only=1,
            ),
            dict(
                memory="global",
                gm_domain_id=0,
                backing_offset=8192,
                bytes=4096,
                source_byte_origin=8192,
                source_capacity=16384,
                mapping_id=12,
                read_only=1,
            ),
        ],
    )
    reader["accesses"] = [
        dict(
            memory="global",
            gm_domain_id=0,
            mapping_id=11,
            mapping_offset=8,
            offset=4104,
            bytes=8,
            measured_bytes=24,
            actor="pe",
            issuer_core_id=2,
            pe_id=3,
            op="read",
        )
    ]
    result = summarize(
        dict(mode="all", tile_detail="semantic", capture_id="grant-capture", devices=[source, reader]), None
    )
    first, second = result["domains"]
    assert first["capacity_bytes"] == second["capacity_bytes"] == 16384
    assert first["device_ids"] == [0] and first["mapped_device_ids"] == [0, 4]
    assert first["traffic"][0]["read_ranges"] == [[4104, 4112]]
    assert first["traffic"][0]["read_bytes"] == 24


def test_replay_uses_full_source_capacity_without_merging_grant_permissions():
    from simpler_setup.tools.wse.memory_events import _window_sizes  # noqa: PLC0415

    windows = [dict(memory="global", gm_domain_id=1, bytes=16384, backing_offset=16384)]
    for token, origin in ((11, 4096), (12, 8192)):
        windows.append(
            dict(
                memory="global",
                gm_domain_id=0,
                bytes=4096,
                backing_offset=origin,
                mapping_id=token,
                source_byte_origin=origin,
                source_capacity=16384,
                read_only=1,
            )
        )
    assert _window_sizes(windows) == {"GM 0": 16384, "GM 1": 16384}


def test_dma_protocol_accounts_for_counters_and_incomplete_intervals():
    from simpler_setup.tools.wse.sync_events import _dma_interference  # noqa: PLC0415

    write = dict(actor="dma", op="write", window="core-2", stamp=30, ranges=[(32, 64)])

    def check(**fields):
        return _dma_interference([{**write, **fields}], "core-2", 2, 8, 10, 40)

    assert "completion alone" in check()
    assert check(stamp=9) is None
    assert check(window="core-3") is None
    assert "counter increment" in check(dma_begin_ns=15, dst_counter_offset=0)
    assert check(dma_begin_ns=15, dst_counter_offset=8) is None
    assert check(dma_begin_ns=41, stamp=45, dst_counter_offset=4) is None
    assert "DMA write" in check(dma_begin_ns=15, ranges=[(6, 16)])


def test_dma_counter_write_after_publication_warns_even_without_begin():
    from simpler_setup.tools.wse.sync_events import _protocol_check  # noqa: PLC0415

    producer, consumer = (dict(core_id=i, pe_id=0) for i in (0, 1))
    data = dict(memory="local", offset=0, bytes=4)
    spec = dict(name="ready", offset=8, bytes=4, target=1, producer=producer, consumer=consumer, data=data)
    capture = dict(
        windows=[dict(memory="sync", bytes=16, app_bytes=16), dict(memory="local", bytes=128)],
        kernel_scopes=[producer, consumer],
        mode="all",
        tile_detail="operands",
    )
    word = dict(task_id=0, block_idx=0, pe_id=0, offset=8, bytes=4)
    synced = [
        dict(**word, issuer_core_id=0, op="write", order="release", written=1, monotonic_ns=20, end_ns=21),
        dict(**word, issuer_core_id=1, op="read", order="acquire", observed=1, monotonic_ns=31, end_ns=32),
    ]
    pe = dict(actor="pe", window="local", pe=0, task=0, block=0, start=0, end=4)
    accesses = [dict(**pe, core=0, op="write", stamp=10), dict(**pe, core=1, op="read", stamp=40)]

    def status(rows):
        return _protocol_check(spec, capture, synced, rows, 0, lambda row: row["memory"])[0]

    assert status(accesses) == "ok"
    # DMA starts before the producer writes 42, then adds 64 bytes to that word, yielding 106.
    dma = dict(actor="dma", op="write", window="local", stamp=30, ranges=[(64, 128)], dst_counter_offset=0)
    assert status([*accesses, dict(**dma, dma_begin_ns=5)]) == "warning"
    assert status([*accesses, dma]) == "warning"


def test_dma_counter_and_kernel_sync_at_equal_offsets_are_independent():
    from simpler_setup.tools.wse.sync_events import append_kernel_sync  # noqa: PLC0415

    events = [
        dict(ph="M", name="thread_name", pid=1, tid=2, args=dict(name="Core 2 / PE 0")),
        dict(
            ph="i",
            cat="wse.dma",
            pid=1,
            tid=3,
            ts=0.1,
            args=dict(phase="complete", dst_core=2, dst_counter_offset=256, notify_op="add_bytes"),
        ),
    ]
    trace = dict(traceEvents=events, metadata=dict(timeline_origin_ns=0, chip_swimlane_level=1))
    reads = [
        dict(
            task_id=1,
            block_idx=0,
            issuer_core_id=2,
            pe_id=0,
            pc=0,
            offset=256,
            bytes=4,
            op="read",
            order="acquire",
            observed=value,
            monotonic_ns=stamp,
            end_ns=stamp + 1,
        )
        for stamp, value in [(10, 0), (300, 1)]
    ]
    append_kernel_sync(trace, dict(sync_accesses=reads, sync_protocols=[]))
    assert [event["cat"] for event in events[2:]] == ["wse.sync.kernel", "wse.sync.kernel"]


def test_detailed_report_keeps_peer_sram_and_gm_in_one_capture(tmp_path):
    from simpler_setup.tools.wse import gm_report  # noqa: PLC0415

    shared = dict(capture_id="mixed", complete=True, backing_device=1, backing_inode=2)
    issuer = dict(actor="pe", issuer_core_id=2, pe_id=1, op="read", offset=8, bytes=8)
    device3 = dict(
        **shared,
        device_id=3,
        gm_domain_id=0,
        windows=[dict(memory="global", bytes=4096), dict(memory="local", source_device_id=0, core_id=6, bytes=256)],
        accesses=[dict(**issuer, memory="local", core_id=6, source_device_id=0, measured_bytes=24)],
    )
    device4 = dict(
        **shared,
        device_id=4,
        gm_domain_id=1,
        windows=[dict(memory="global", bytes=4096, backing_offset=4096)],
        accesses=[dict(**issuer, memory="global")],
    )
    capture = dict(mode="all", tile_detail="semantic", capture_id="mixed", devices=[device3, device4])
    summary = gm_report.summarize(capture, None)
    page = tmp_path / "wse_memory_report.html"
    gm_report.write(summary, tmp_path, page)
    assert summary["domains"][1]["traffic"][0]["read_bytes"] == 8
    assert not summary["domains"][0]["traffic"]
    assert "Device 0 / Core 6" in page.read_text()
    assert "GM 1" in page.read_text()
    assert summary["sram_traffic"] == [
        dict(
            device_id=3,
            source_device_id=0,
            source_core_id=6,
            actor="pe",
            core_id=2,
            pe_id=1,
            read_bytes=24,
            read_ranges=[[8, 16]],
            write_bytes=0,
            write_ranges=[],
        )
    ]


@pytest.mark.parametrize(
    "memory, target, offset, size, stamp, ambiguous",
    [
        ("sync", 3, 0, 4, 70, True),
        ("sync", 3, 2, 2, 70, True),
        ("sync", 0, 0, 4, 70, False),
        ("sync", 3, 4, 4, 70, False),
        ("sync", 3, 0, 4, 110, False),
        ("local", 3, 0, 4, 70, True),
        ("local", 3, 2, 2, 110, True),
        ("local", 0, 0, 4, 70, False),
        ("local", 3, 4, 4, 70, False),
        ("local", 3, 0, 4, 121, False),
        ("global", 0, 0, 4, 70, True),
    ],
)
def test_declared_protocol_checks_other_device_streams(tmp_path, memory, target, offset, size, stamp, ambiguous):
    from simpler_setup.tools.wse.device_export import export_devices  # noqa: PLC0415
    from simpler_setup.tools.wse.memory_capture import RAW  # noqa: PLC0415

    def actor(core, when):
        return dict(task_id=core, block_idx=0, issuer_core_id=core, pe_id=0, monotonic_ns=when, pc=1)

    def scope(core):
        return dict(task_id=core, block_idx=0, core_id=core, pe_id=0, begin_ns=1, end_ns=150)

    gm = memory == "global"
    data = dict(memory="global", offset=0, bytes=4) if gm else dict(memory="local", core_id=1, offset=0, bytes=4)
    protocol = dict(
        name="ready",
        offset=0,
        bytes=4,
        target=7,
        data=data,
        producer=dict(core_id=1, pe_id=0),
        consumer=dict(core_id=2, pe_id=0),
    )
    (tmp_path / "memory_annotations.json").write_text(json.dumps(dict(regions=[], sync_protocols=[protocol])))
    windows = [dict(memory="local", core_id=i, bytes=128) for i in range(3)]
    windows.append(dict(memory="sync", app_bytes=32, bytes=64))
    if gm:
        windows.append(dict(memory="global", bytes=128))
    shared = dict(
        version=2,
        clock="CLOCK_MONOTONIC",
        capture_id="exchange",
        mode="all",
        tile_detail="semantic",
        memory_capture=True,
        sync_capture=True,
        complete=True,
        gm_domain_id=0,
        backing_device=1,
        backing_inode=2,
    )
    store = dict(memory="sync", op="write", order="release", written=7)
    local = dict(
        **shared,
        device_id=3,
        windows=windows,
        kernel_scopes=[scope(1), scope(2)],
        record_counts=dict(pe=2, host=0),
        remote_bytes=dict(read=0 if gm else 4, write=0),
        accesses=[
            dict(
                **actor(1, 10),
                **data,
                actor="pe",
                op="write",
                locality="global" if gm else "local",
                instruction="scalar",
            ),
            dict(
                **actor(2, 120),
                **data,
                actor="pe",
                op="read",
                locality="global" if gm else "remote",
                instruction="scalar",
            ),
        ],
        sync_accesses=[
            dict(**actor(1, 20), **store, offset=0, bytes=4, end_ns=21),
            dict(**actor(2, 100), memory="sync", op="read", order="acquire", observed=7, offset=0, bytes=4, end_ns=101),
        ],
    )
    competing = dict(**actor(2, stamp), offset=offset, bytes=size, op="write", memory=memory)
    if memory == "sync":
        competing.update(order="release", written=7, end_ns=stamp + 1)
    else:
        competing.update(actor="pe", instruction="scalar", locality="global" if gm else "remote")
        if not gm:
            competing["core_id"] = 1
    if target != 0:
        competing["source_device_id"] = target
    other = dict(
        **shared,
        device_id=0,
        kernel_scopes=[scope(2)],
        accesses=[] if memory == "sync" else [competing],
        record_counts=dict(pe=int(memory != "sync"), host=0),
        windows=[
            *windows,
            dict(memory="sync", source_device_id=3, app_bytes=32, bytes=64),
            dict(memory="local", source_device_id=3, core_id=1, bytes=128),
        ],
        remote_bytes=dict(read=0, write=size if memory == "local" else 0),
        sync_accesses=[competing] if memory == "sync" else [],
    )
    for device in (0, 3):
        header = dict(capture_id="exchange", device_id=device, pid=100 + device)
        (tmp_path / f"{RAW}.{100 + device}").write_text(json.dumps(header))
    capture = dict(capture_id="exchange", mode="all", tile_detail="semantic", devices=[local, other])
    output = export_devices(tmp_path, capture, memory=True, sync=True, chip_level=0)
    trace = json.loads(output.read_text())
    assert sum(r.get("cat") == "wse.sync.kernel" for r in trace["traceEvents"]) == (3 if memory == "sync" else 2)
    flows = [r for r in trace["traceEvents"] if r["name"] == "ready" and r.get("cat") == "flow"]
    assert len(flows) == (0 if ambiguous else 2)
    result = next(p for p in trace["metadata"]["sync_protocols"] if p["device_id"] == 3)
    assert result["status"] == ("warning" if ambiguous else "ok")
