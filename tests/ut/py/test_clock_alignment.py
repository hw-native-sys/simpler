#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import builtins
import copy
import json
import os
import sys
from types import SimpleNamespace

import pytest
from _capture_builder import Capture

from simpler_setup.tools import sched_overhead_analysis
from simpler_setup.tools import swimlane_converter as sc
from simpler_setup.tools._runtime_dispatch import HBG_RUNTIME
from simpler_setup.tools.trace_views import split_trace_views


def _capture(frequency=1_000_000_000):
    def cycle(ns):
        return 1_000_000 + ns * frequency // 1_000_000_000

    return (
        Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=frequency)
        .host_orchestrated(origin_ns=1_000_000, clock_domain_id="test-host")
        .task(task_id=7, reg_task_id=1, start=cycle(500), end=cycle(600), dispatch=cycle(400), finish=cycle(650))
        .sched_phase(phase="dispatch", start=cycle(300), end=cycle(700))
        .host_orch_phase(task_id=7, start_ns=1_000_000, end_ns=1_000_100)
        .host_upload(phase="arena_h2d", start_ns=1_000_200, end_ns=1_000_300)
        .build()
    )


def _artifacts(tmp_path, *, frequency=1_000_000_000, logs=True, sidecar_pid=42):
    path = tmp_path / "chip_swimlane_records.json"
    path.write_text(json.dumps(_capture(frequency)))
    sidecar = {
        "schema_version": 1,
        "host_pid": sidecar_pid,
        "run_id": 1,
        "endpoint_dispatch_id": 3,
        "pipeline_slot": 0,
        "pipeline_generation": 1,
    }
    (tmp_path / "dispatch_identity.json").write_text(json.dumps(sidecar))
    log = tmp_path / "host_clock_alignment.42.log"
    if logs:
        head = "[mono_ns=3000000][T0x1][TIMING] emit_host_span: [STRACE] v=1 pid=42 tid=42 inv=1 hid=abc"
        log.write_text(
            "\n".join(
                [
                    f"{head} depth=0 name=chip.run ts=999000 dur=1010000 run_id=1 dispatch_id=3 slot_id=0 generation=1",
                    f"{head} depth=1 name=chip.run.runner_run ts=2000000 dur=5000",
                    f"{head} depth=2 name=chip.run.runner_run.device_wall ts=0 dur=2000 clk=dev",
                    f"{head} depth=3 name=chip.run.runner_run.device_wall.sched ts=700 dur=500 clk=dev",
                ]
            )
            + "\n"
        )
    return path, log


def _convert(monkeypatch, path, *extra):
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), *extra])
    assert sc.main() == 0


def _recorded_capture():
    raw = _capture()
    raw["metadata"]["collection"] = {
        "recorded_window": True,
        "counts_unknown": True,
        "device_total": None,
        "device_dropped": None,
        "fatal": None,
        "verdict": "published",
        "transport_retired_records": 0,
    }
    raw["aicore_tasks"] *= 2
    raw["scheduler_tasks"]["records"] *= 2
    stream = raw["scheduler_records"]["streams"][0]
    stream["scheduler_id"] = 7
    stream["worker_id"] = 11
    stream["capture"] = {"committed": 1, "dropped": None, "truncated": None}
    stream["metrics"] = [{"record_index": 0, "pop_hit": 19}]
    return raw


def test_recorded_window_preserves_duplicate_rows_and_real_scheduler_id(tmp_path):
    raw = _recorded_capture()
    data = sc._decode_perf_data(raw)
    output = tmp_path / "window.json"
    sc.generate_chrome_trace_json(
        data["tasks"], output, runtime_name=data["runtime"], timeline_metadata=data["timeline_metadata"]
    )
    trace = json.loads(output.read_text())
    events = [event for event in trace["traceEvents"] if event["ph"] == "X"]
    assert len(events) == 5
    cores = [event for event in events if event["args"]["population"] == "aicore_tasks"]
    assert [event["args"]["record_index"] for event in cores] == [0, 1]
    assert cores[0]["ts"] == cores[1]["ts"]
    assert cores[0]["args"]["task_id"] == cores[1]["args"]["task_id"]
    (scheduler,) = [event for event in events if event["args"]["population"] == "scheduler_records"]
    assert scheduler["tid"] == 7
    assert scheduler["args"]["stream_index"] == 0
    assert scheduler["args"]["scheduler_id"] == 7 and scheduler["args"]["worker_id"] == 11
    assert scheduler["args"]["pop_hit"] == 19
    assert trace["metadata"]["collection"] == raw["metadata"]["collection"]
    assert all(event["ph"] in ("M", "X") for event in trace["traceEvents"])


@pytest.mark.parametrize("missing", ["run_epoch", "loop_iter", "kind", "tasks_processed", "task_id"])
def test_recorded_scheduler_phase_requires_fixed_fields(missing):
    raw = _recorded_capture()
    del raw["scheduler_records"]["streams"][0]["records"][0][missing]
    with pytest.raises(ValueError, match="scheduler.*record"):
        sc._decode_perf_data(raw)


def test_recorded_trace_accepts_string_output(tmp_path):
    data = sc._decode_perf_data(_recorded_capture())
    output = tmp_path / "trace.json"
    sc.generate_chrome_trace_json(
        data["tasks"], str(output), runtime_name=data["runtime"], timeline_metadata=data["timeline_metadata"]
    )
    assert json.loads(output.read_text())["metadata"]["recorded_window"] is True


def test_recorded_overhead_analysis_reports_unsupported(tmp_path, capsys):
    path = tmp_path / "records.json"
    path.write_text(json.dumps(_recorded_capture()))
    assert sched_overhead_analysis.run_analysis(path) == 1
    error = capsys.readouterr().err
    assert "recorded windows" in error and "unsupported" in error
    assert "missing=" not in error and "recapture" not in error.lower()


def test_recorded_failed_device_replacement_preserves_previous_companion(tmp_path, monkeypatch):
    path = tmp_path / "records.json"
    raw = _recorded_capture()
    path.write_text(json.dumps(raw))
    output = tmp_path / "trace.json"
    _convert(monkeypatch, path, "-o", str(output))
    old_trace = output.read_bytes()
    old_companion = tmp_path / json.loads(old_trace)["metadata"]["host_preparation_file"]
    old_host = old_companion.read_bytes()
    raw["host_orchestrator_phases"][0][0]["task_id"] += 1
    path.write_text(json.dumps(raw))
    publish = sc._atomic_json

    def fail_device(target, value):
        if target == output:
            raise OSError("injected device publication failure")
        publish(target, value)

    monkeypatch.setattr(sc, "_atomic_json", fail_device)
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), "-o", str(output)])
    assert sc.main() == 1
    assert output.read_bytes() == old_trace
    assert old_companion.read_bytes() == old_host


def test_recorded_cli_keeps_host_preparation_separate_and_source_unchanged(tmp_path, monkeypatch):
    path, _ = _artifacts(tmp_path)
    raw = _recorded_capture()
    # A saved one-invocation mapping and sibling Host logs are not replay anchors.
    raw["metadata"]["clock_alignment"] = {"status": "bounded"}
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    output = tmp_path / "window.json"
    _convert(monkeypatch, path, "-o", str(output))
    trace = json.loads(output.read_text())
    host = json.loads((tmp_path / trace["metadata"]["host_preparation_file"]).read_text())
    assert trace["metadata"]["clock_domain"] == "device_syscnt_cycles"
    assert trace["metadata"]["clock_alignment"]["status"] == "unavailable"
    assert host["metadata"]["clock_domain"] == "host_monotonic_ns"
    assert host["metadata"]["preparation_only"] is True
    assert len([event for event in host["traceEvents"] if event["ph"] == "X"]) == 2
    assert path.read_bytes() == before


@pytest.mark.parametrize("scheduler", [False, True])
def test_recorded_window_native_cli_preserves_existing_output_and_creates_no_companion(
    tmp_path, monkeypatch, capsys, scheduler
):
    path, _ = _artifacts(tmp_path)
    raw = _recorded_capture()
    if not scheduler:
        raw.pop("scheduler_tasks")
        raw.pop("scheduler_records")
    path.write_text(json.dumps(raw))
    output = tmp_path / "window.pftrace"
    output.write_bytes(b"existing trace")
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), "-o", str(output)])
    assert sc.main() == 1
    assert "recorded windows require .json or .json.gz" in capsys.readouterr().err
    assert output.read_bytes() == b"existing trace"
    assert not list(tmp_path.glob("*.host-preparation.*"))


@pytest.mark.parametrize("options", [{"placement": object()}, {"timeline_origin_ns": 1}])
def test_recorded_window_refuses_single_invocation_placement(options):
    with pytest.raises(ValueError, match="recorded.*(placement|Host)"):
        sc._decode_perf_data(_recorded_capture(), **options)


@pytest.mark.parametrize("option", ["--host-log", "--overhead", "--deps-json"])
def test_recorded_cli_refuses_derived_analysis_without_mutating_input(tmp_path, monkeypatch, option):
    path, log = _artifacts(tmp_path)
    path.write_text(json.dumps(_recorded_capture()))
    before = path.read_bytes()
    output = tmp_path / "rejected.json"
    extra = [option] if option == "--overhead" else [option, str(log)]
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), "-o", str(output), *extra])
    assert sc.main() == 1
    assert not output.exists()
    assert path.read_bytes() == before


def test_recorded_window_empty_and_known_loss_remain_distinct(tmp_path):
    raw = _recorded_capture()
    for key in ("aicore_tasks", "aicpu_orchestrator_phases", "host_orchestrator_phases", "host_device_uploads"):
        raw[key] = []
    raw["scheduler_tasks"]["records"] = []
    raw["scheduler_records"]["streams"] = []
    raw["metadata"]["collection"]["transport_retired_records"] = 3
    raw["metadata"]["collection"]["verdict"] = "partial_safe"
    data = sc._decode_perf_data(raw)
    output = tmp_path / "empty.json"
    sc.generate_chrome_trace_json(
        data["tasks"], output, runtime_name=data["runtime"], timeline_metadata=data["timeline_metadata"]
    )
    trace = json.loads(output.read_text())
    assert trace["traceEvents"] == []
    assert trace["metadata"]["collection"]["device_dropped"] is None
    assert trace["metadata"]["collection"]["transport_retired_records"] == 3
    assert trace["metadata"]["collection"]["verdict"] == "partial_safe"


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink", "companion"])
def test_recorded_cli_cannot_overwrite_raw_input_through_output_alias(tmp_path, monkeypatch, alias):
    monkeypatch.setattr(sc.uuid, "uuid4", lambda: SimpleNamespace(hex="test-generation"))
    path = tmp_path / ("window.host-preparation.test-generation.json" if alias == "companion" else "records.json")
    path.write_text(json.dumps(_recorded_capture()))
    before = path.read_bytes()
    output = tmp_path / "window.json"
    if alias == "same":
        output = path
    elif alias == "symlink":
        output.symlink_to(path)
    elif alias == "hardlink":
        os.link(path, output)
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), "-o", str(output)])
    assert sc.main() == 1
    assert path.read_bytes() == before


def test_recorded_window_does_not_pair_unmatched_task_populations():
    raw = _recorded_capture()
    raw["scheduler_tasks"]["records"].pop()
    data = sc._decode_perf_data(raw)
    assert [row["population"] for row in data["tasks"]].count("aicore_tasks") == 2
    assert [row["population"] for row in data["tasks"]].count("scheduler_tasks") == 1


@pytest.mark.parametrize(
    "corruption",
    ["aicore-width", "scheduler-width", "reverse-time", "scheduler-id", "metric-index", "metric-overwrite", "clock"],
)
def test_recorded_window_rejects_malformed_observations(corruption):
    raw = _recorded_capture()
    if corruption == "aicore-width":
        raw["aicore_tasks"][0].pop()
    elif corruption == "scheduler-width":
        raw["scheduler_tasks"]["records"][0].pop()
    elif corruption == "reverse-time":
        raw["aicore_tasks"][0][4] = raw["aicore_tasks"][0][3] - 1
    elif corruption == "scheduler-id":
        del raw["scheduler_records"]["streams"][0]["scheduler_id"]
    elif corruption == "metric-index":
        raw["scheduler_records"]["streams"][0]["metrics"][0]["record_index"] = 9
    elif corruption == "metric-overwrite":
        raw["scheduler_records"]["streams"][0]["metrics"][0]["start_cycles"] = 1
    else:
        raw["metadata"]["clock_freq_hz"] = True
    with pytest.raises(ValueError):
        sc._decode_perf_data(raw)


def test_recorded_cli_reports_output_failure_and_keeps_raw(tmp_path, monkeypatch):
    path = tmp_path / "records.json"
    path.write_text(json.dumps(_recorded_capture()))
    before = path.read_bytes()

    def fail_write(*args):
        raise OSError("injected output write failure")

    monkeypatch.setattr(sc, "_atomic_json", fail_write)
    monkeypatch.setattr(sys, "argv", ["swimlane_converter", str(path), "-o", str(tmp_path / "trace.json")])
    assert sc.main() == 1
    assert path.read_bytes() == before


@pytest.mark.parametrize("frequency", [1_000_000_000, 50_000_000])
def test_single_capture_persists_alignment_and_reuses_it_without_logs(tmp_path, monkeypatch, frequency):
    path, log = _artifacts(tmp_path, frequency=frequency)
    (tmp_path / "dispatch_identity.json").unlink()
    before = path.read_bytes()
    original = json.loads(before)
    _convert(monkeypatch, path)
    enriched = json.loads(path.read_text())
    alignment = enriched["metadata"].pop("clock_alignment")
    assert alignment["status"] == "bounded"
    assert set(alignment) == {
        "status",
        "device_anchor_cycles",
        "host_anchor_ns",
        "host_anchor_min_ns",
        "host_anchor_max_ns",
    }
    assert alignment["host_anchor_ns"] == 2_000_750
    assert alignment["host_anchor_min_ns"] == 2_000_700
    assert alignment["host_anchor_max_ns"] == 2_003_800
    assert alignment["host_anchor_max_ns"] - alignment["host_anchor_min_ns"] == 3100
    assert enriched == original
    after = path.read_bytes()
    assert json.dumps(original["aicore_tasks"]).encode() in after
    assert len(after) - len(before) <= len(json.dumps(alignment).encode()) + 128
    data = sc.read_perf_data(path)
    assert data["timeline_metadata"]["layout"] == "containment_spliced"
    mapped = (
        alignment["host_anchor_ns"]
        + (original["scheduler_tasks"]["records"][0][2] - alignment["device_anchor_cycles"]) * 1_000_000_000 / frequency
    )
    assert data["tasks"][0]["dispatch_time_us"] == pytest.approx((mapped - 1_000_000) / 1000)
    saved = path.read_bytes()
    log.unlink()
    _convert(monkeypatch, path)
    assert path.read_bytes() == saved
    assert sc.read_perf_data(path)["tasks"] == data["tasks"]


@pytest.mark.parametrize(
    "condition", ["missing", "filtered", "wrong_pid", "wrong_dispatch", "wrong_host_time", "ambiguous"]
)
def test_single_capture_skips_alignment_without_matching_windows(tmp_path, monkeypatch, capsys, condition):
    path, log = _artifacts(tmp_path, logs=condition != "missing", sidecar_pid=99 if condition == "wrong_pid" else 42)
    if condition == "filtered":
        log.write_text("[WARN] profiling enabled\n")
    if condition == "wrong_dispatch":
        log.write_text(log.read_text().replace("dispatch_id=3", "dispatch_id=4"))
    if condition == "wrong_host_time":
        log.write_text(log.read_text().replace("ts=999000", "ts=2999000"))
    if condition == "ambiguous":
        log.write_text(log.read_text() + log.read_text().replace("inv=1", "inv=2"))
    original = copy.deepcopy(json.loads(path.read_text()))
    _convert(monkeypatch, path)
    data = sc.read_perf_data(path)
    assert not data["timeline_metadata"]["cross_domain_latency_available"]
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["status"] == "unavailable"
    result = json.loads(path.read_text())
    result["metadata"].pop("clock_alignment")
    assert result == original
    assert "clock alignment skipped" in capsys.readouterr().err
    assert data["scheduler_records"][0][0]["start_time_us"] >= 0.3


def test_invalid_saved_bounds_are_not_used(tmp_path, monkeypatch):
    path, _ = _artifacts(tmp_path)
    _convert(monkeypatch, path)
    document = json.loads(path.read_text())
    record = document["metadata"]["clock_alignment"]
    record["host_anchor_min_ns"] = record["host_anchor_ns"] + 1
    path.write_text(json.dumps(document))
    assert not sc.read_perf_data(path)["timeline_metadata"]["cross_domain_latency_available"]


@pytest.mark.parametrize(
    ("runtime", "level", "has_host"),
    [
        ("tensormap_and_ringbuffer", 4, False),
        ("host_build_graph", 3, False),
        ("host_build_graph", 4, False),
        ("host_build_graph", 1, True),
        ("host_build_graph", 2, True),
    ],
)
def test_capture_without_mixed_hbg_records_skips_alignment(tmp_path, monkeypatch, runtime, level, has_host):
    path, _ = _artifacts(tmp_path)
    raw = json.loads(path.read_text())
    raw["chip_swimlane_level"] = level
    raw["metadata"]["runtime"] = runtime
    if not has_host:
        for key in ("orchestrator_source", "host_orchestration_origin_ns", "host_capture"):
            raw["metadata"].pop(key)
        raw.pop("host_orchestrator_phases")
        raw.pop("host_device_uploads")
    path.write_text(json.dumps(raw))
    original = path.read_bytes()

    def unexpected_containment(*args, **kwargs):
        pytest.fail("capture without mixed HBG records must not calculate containment")

    monkeypatch.setattr(sc.containment, "host_windows", unexpected_containment)
    _convert(monkeypatch, path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("level", [3, 4])
def test_mixed_hbg_levels_generate_alignment(tmp_path, monkeypatch, level):
    path, _ = _artifacts(tmp_path)
    raw = json.loads(path.read_text())
    raw["chip_swimlane_level"] = level
    path.write_text(json.dumps(raw))
    _convert(monkeypatch, path)
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["status"] == "bounded"


@pytest.mark.parametrize("frequency", [1_000_000_000, 50_000_000])
def test_launch_marker_narrows_saved_alignment_and_matches_merged_output(tmp_path, monkeypatch, frequency):
    path, log = _artifacts(tmp_path, frequency=frequency)
    baseline = sc._prepare_capture_clock_alignment(path)[0]["metadata"]["clock_alignment"]
    head = log.read_text().splitlines()[0].split(" depth=")[0]
    log.write_text(log.read_text() + f"{head} depth=2 name=chip.run.runner_run.aicpu_launch ts=2002500 dur=0\n")
    external = tmp_path / "test_output.log"
    log.rename(external)
    _convert(monkeypatch, path, "--host-log", str(external))
    alignment = json.loads(path.read_text())["metadata"]["clock_alignment"]
    assert alignment["status"] == "bounded"
    merged = json.loads(path.with_name("merged_swimlane.json").read_text())
    assert merged["metadata"]["placement"]["place_lo_ns"] == 2_002_500
    assert alignment["host_anchor_ns"] == baseline["host_anchor_ns"] + 2_500
    assert alignment["host_anchor_max_ns"] == baseline["host_anchor_max_ns"]
    width = alignment["host_anchor_max_ns"] - alignment["host_anchor_min_ns"]
    baseline_width = baseline["host_anchor_max_ns"] - baseline["host_anchor_min_ns"]
    assert width == baseline_width - 2_500
    data = sc.read_perf_data(path)
    assert "placement" not in data["timeline_metadata"]
    assert data["timeline_metadata"]["clock_alignment"] == alignment
    mapped = alignment["host_anchor_ns"] + (
        (_capture(frequency)["scheduler_tasks"]["records"][0][2] - alignment["device_anchor_cycles"])
        * 1_000_000_000
        / frequency
    )
    assert data["tasks"][0]["dispatch_time_us"] == pytest.approx((mapped - 1_000_000) / 1000)
    before = path.read_bytes()
    external.unlink()
    _convert(monkeypatch, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("attributes", ["ts=2006000 dur=0", "ts=2002500 dur=0 clk=dev"])
def test_invalid_launch_marker_does_not_produce_alignment(tmp_path, monkeypatch, attributes):
    path, log = _artifacts(tmp_path)
    head = log.read_text().splitlines()[0].split(" depth=")[0]
    log.write_text(log.read_text() + f"{head} depth=2 name=chip.run.runner_run.aicpu_launch {attributes}\n")
    _convert(monkeypatch, path)
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["status"] == "unavailable"


def _invocation_lines(*, pid, inv, epoch, root_ts, runner_ts):
    """One Host invocation's alignment markers, as a run writes them.

    `run_epoch` rides the root span, which is where the runner puts it and
    where `strace_timing` already reads it from.
    """
    head = f"[mono_ns=3000000][T0x1][TIMING] emit_host_span: [STRACE] v=1 pid={pid} tid={pid} inv={inv} hid=abc"
    return [
        f"{head} depth=0 name=chip.run ts={root_ts} dur=1010000 "
        f"run_id=1 dispatch_id=3 slot_id=0 generation=1 run_epoch={epoch}",
        f"{head} depth=1 name=chip.run.runner_run ts={runner_ts} dur=5000",
        f"{head} depth=2 name=chip.run.runner_run.device_wall ts=0 dur=2000 clk=dev",
        f"{head} depth=3 name=chip.run.runner_run.device_wall.sched ts=700 dur=500 clk=dev",
    ]


def _background_capture(tmp_path, epoch):
    """A capture the collector kept past its own run, named by its run.

    Written where a background-collected artifact lives — a directory of its
    own, with no `dispatch_identity.json`, because that sidecar stays with the
    run that produced it.
    """
    raw = _capture()
    raw["metadata"]["collection"] = {
        "run_epoch": epoch,
        "session_id": 1,
        "processing_complete": True,
        "metadata_complete": True,
        "verdict": "published",
    }
    path = tmp_path / f"records_e{epoch}.json"
    path.write_text(json.dumps(raw))
    return path


# Two runs of one process overlap on the Host clock — a predecessor's root span
# is still open while its successor binds — so both contain a successor's host
# records and containment alone cannot say which invocation produced a capture.
# The run each capture names is what resolves it, and it resolves to that run's
# own window rather than to whichever one sorted first.
@pytest.mark.parametrize("uses_device_end", [False, True])
def test_background_capture_epoch_picks_its_own_overlapping_invocation(tmp_path, monkeypatch, uses_device_end):
    log = tmp_path / "host_clock_alignment.42.log"
    log.write_text(
        "\n".join(
            _invocation_lines(pid=42, inv=1, epoch=11, root_ts=999_000, runner_ts=2_000_000)
            + _invocation_lines(pid=42, inv=2, epoch=12, root_ts=999_500, runner_ts=2_500_000)
        )
        + "\n"
    )
    anchors = {}
    for epoch in (11, 12):
        path = _background_capture(tmp_path, epoch)
        if uses_device_end:
            raw = json.loads(path.read_text())
            collection = raw["metadata"]["collection"]
            collection["host_span_run_epoch"] = collection.pop("run_epoch")
            collection["execution_end"] = {"sequence": epoch - 10}
            for row in raw["aicore_tasks"]:
                row[6] = 0
            path.write_text(json.dumps(raw))
        _convert(monkeypatch, path)
        alignment = json.loads(path.read_text())["metadata"]["clock_alignment"]
        assert alignment["status"] == "bounded", f"epoch {epoch} did not resolve to one invocation"
        anchors[epoch] = alignment["host_anchor_ns"]
    # The two windows are one runner span apart, so each capture landing on its
    # own run is exactly that difference; landing on the same one would be zero.
    assert anchors[12] - anchors[11] == 500_000


# The counter is per process, so two processes' runs can carry the same number.
# That is the domain the pid and identity filters own: a bare epoch match must
# not merge across processes, and the capture stays unaligned instead.
def test_background_capture_epoch_does_not_match_across_processes(tmp_path, monkeypatch, capsys):
    log = tmp_path / "host_clock_alignment.42.log"
    log.write_text(
        "\n".join(
            _invocation_lines(pid=42, inv=1, epoch=12, root_ts=999_000, runner_ts=2_000_000)
            + _invocation_lines(pid=43, inv=1, epoch=12, root_ts=999_500, runner_ts=2_500_000)
        )
        + "\n"
    )
    path = _background_capture(tmp_path, 12)
    _convert(monkeypatch, path)
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["status"] == "unavailable"
    assert "clock alignment skipped" in capsys.readouterr().err


# The window that fits in time is a different run. Where the logs identify runs
# at all, the capture's own run has to be among them: a sole surviving candidate
# is still a candidate, and mapping onto it would publish one run's device
# timeline against another run's Host clock.
def test_background_capture_refuses_a_sole_window_from_another_run(tmp_path, monkeypatch, capsys):
    log = tmp_path / "host_clock_alignment.42.log"
    log.write_text("\n".join(_invocation_lines(pid=42, inv=1, epoch=11, root_ts=999_000, runner_ts=2_000_000)) + "\n")
    path = _background_capture(tmp_path, 12)
    original = copy.deepcopy(json.loads(path.read_text()))
    _convert(monkeypatch, path)
    alignment = json.loads(path.read_text())["metadata"]["clock_alignment"]
    assert alignment["status"] == "unavailable", "a capture was mapped onto another run's invocation"
    assert "run_epoch" in alignment["reason"]
    assert "clock alignment skipped" in capsys.readouterr().err
    result = json.loads(path.read_text())
    result["metadata"].pop("clock_alignment")
    assert result == original
    assert not sc.read_perf_data(path)["timeline_metadata"]["cross_domain_latency_available"]


# A capture whose own process contributed no log must not be attributed to
# another process's run just because that run's number happens to be the only
# one supplied. Nothing in a capture names its process, so a candidate set the
# pid and identity filters did not collapse is refused.
def test_background_capture_refuses_a_candidate_domain_spanning_processes(tmp_path, monkeypatch, capsys):
    log = tmp_path / "host_clock_alignment.42.log"
    log.write_text(
        "\n".join(
            _invocation_lines(pid=42, inv=1, epoch=11, root_ts=999_000, runner_ts=2_000_000)
            + _invocation_lines(pid=43, inv=1, epoch=12, root_ts=999_500, runner_ts=2_500_000)
        )
        + "\n"
    )
    path = _background_capture(tmp_path, 12)
    _convert(monkeypatch, path)
    alignment = json.loads(path.read_text())["metadata"]["clock_alignment"]
    assert alignment["status"] == "unavailable", "a capture was attributed to another process's run"
    assert "process" in alignment["reason"]
    assert "clock alignment skipped" in capsys.readouterr().err


# Logs written before the root span carried a run: absence of identity is not
# contradiction, so such a capture keeps the containment behaviour it had.
def test_background_capture_accepts_logs_without_run_identity(tmp_path, monkeypatch):
    path, log = _artifacts(tmp_path)
    (tmp_path / "dispatch_identity.json").unlink()
    raw = json.loads(path.read_text())
    raw["metadata"]["collection"] = {
        "run_epoch": 12,
        "session_id": 1,
        "processing_complete": True,
        "metadata_complete": True,
        "verdict": "published",
    }
    path.write_text(json.dumps(raw))
    assert "run_epoch" not in log.read_text()
    _convert(monkeypatch, path)
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["status"] == "bounded"


def test_native_alignment_matches_parent_dispatch_separately_from_device_epoch(tmp_path):
    path, log = _artifacts(tmp_path)
    raw = json.loads(path.read_text())
    raw["aicore_tasks"][0][6] = 19
    path.write_text(json.dumps(raw))
    log.write_text(log.read_text().replace("generation=1", "generation=1 run_epoch=19"))
    enriched, placement = sc._prepare_capture_clock_alignment(path)
    assert placement is not None
    identity = enriched["metadata"]["clock_alignment"]["host_identity"]
    assert identity["run_id"] == 1 and identity["run_epoch"] == 19
    assert identity["os_pid"] == 42 and identity["host_invocation"] == 1


@pytest.mark.parametrize("unreadable", ["clock_log", "phase_records"])
def test_optional_host_context_io_failure_preserves_conversion_with_saved_alignment(
    tmp_path, monkeypatch, capsys, unreadable
):
    path, log = _artifacts(tmp_path)
    _convert(monkeypatch, path)
    saved = path.read_bytes()
    records = tmp_path / "host_phase_records.jsonl"
    records.write_text(json.dumps(dict(pid=42, inv=1, records=[])) + "\n")
    blocked_path = log if unreadable == "clock_log" else records
    owner = type(path) if unreadable == "clock_log" else builtins
    original_open = owner.open
    blocked = []

    def deny_optional_read(self, *args, **kwargs):
        if isinstance(self, (str, os.PathLike)) and os.fspath(self) == os.fspath(blocked_path):
            blocked.append(self)
            raise PermissionError("injected optional Host context read failure")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(owner, "open", deny_optional_read)
    output = tmp_path / "optional-host.json"
    _convert(monkeypatch, path, "-o", str(output))
    assert blocked == [blocked_path]
    assert output.exists() and json.loads(output.read_text())["traceEvents"]
    assert path.read_bytes() == saved
    assert "optional Host context" in capsys.readouterr().err


def test_recorded_window_cannot_be_split_as_the_single_chip_process_layout(tmp_path):
    data = sc._decode_perf_data(_recorded_capture())
    output = tmp_path / "recorded.json"
    sc.generate_chrome_trace_json(
        data["tasks"], output, runtime_name=data["runtime"], timeline_metadata=data["timeline_metadata"]
    )
    with pytest.raises(ValueError, match="unsupported layout"):
        split_trace_views(json.loads(output.read_text()))


@pytest.mark.parametrize("malformed", ["utf8", "missing_identity"])
def test_malformed_optional_host_records_warn_and_keep_saved_alignment(tmp_path, monkeypatch, capsys, malformed):
    path, _log = _artifacts(tmp_path)
    _convert(monkeypatch, path)
    before = path.read_bytes()
    records = tmp_path / "host_phase_records.jsonl"
    records.write_bytes(b"\xff\n" if malformed == "utf8" else b'{"records":[]}\n')
    output = tmp_path / "ordinary.json"
    _convert(monkeypatch, path, "-o", str(output))
    assert output.exists() and path.read_bytes() == before
    warning = capsys.readouterr().err
    assert "optional Host context" in warning and str(tmp_path) in warning
