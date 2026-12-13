# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run identity survives the whole export → parse path.

The load-bearing case here drives the **real C++ exporter** and feeds its bytes
to the **real Python parser**. Asserting the parser against hand-written JSON
would pass even if the exporter emitted a different shape, which is the exact
drift this pair of layers is prone to. A file identifies its Device execution
once, and task rows carry only timing and worker-local identity.

The cpput binary is built by the "Build and run C++ unit tests (sim)" CI step. The
"Verify swimlane exporter roundtrip (sim)" step runs this file after that build. In the
earlier whole-suite pyut run the binary does not exist yet and the roundtrip
skips; the synthetic and error cases below do not need it and always run.
"""

from __future__ import annotations

import json
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

import pytest
from _capture_builder import Capture

from simpler_setup.tools import core_swimlane
from simpler_setup.tools._runtime_dispatch import CALENDAR_MODEL, HBG_RUNTIME, TMR_RUNTIME
from simpler_setup.tools.swimlane_converter import (
    generate_chrome_trace_json,
    read_perf_data,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EXPORT_SUBDIR = "chip_swimlane_export_identity"
# The collector is built once per (arch, runtime) pair: a platform source ships
# inside each runtime's image, where the exporter names the runtime it was built
# for, and it compiles against each arch's platform headers, which are not the
# same file. The roundtrip runs under every pair: the exporter writes
# metadata.runtime and the parser decodes task ids by it, so a layout that only
# one of them agrees on shows up here and nowhere else in this file.
_COLLECTOR_BUILDS = tuple((arch, runtime) for arch in ("a2a3", "a5") for runtime in (TMR_RUNTIME, HBG_RUNTIME))
# Which binary belongs to which pair is the C++ tree's to say. It assembles
# target names from the case file and the combination, so spelling one here
# would be a second implementation of that rule with nothing tying it to the
# first — and its failure mode is a file this side cannot find, which reads as
# "not built" and skips. The manifest is written by
# simpler_ut_write_pyut_manifest() from $<TARGET_FILE:...>, so a renamed target
# or a relocated binary changes the recorded path and nothing here.
_PYUT_MANIFEST = _REPO_ROOT / "tests" / "ut" / "cpp" / "build" / "pyut_binaries.json"
_COLLECTOR_HANDLE = "chip_swimlane_collector"


def _collectors(handle=_COLLECTOR_HANDLE) -> dict[tuple[str, str], Path]:
    """The exported collector binary for each pair, as the C++ tree recorded it."""
    if not _PYUT_MANIFEST.exists():
        pytest.skip(
            f"{_PYUT_MANIFEST} is absent; the roundtrip runs in the C++ unit test "
            "CI step, after cmake -B tests/ut/cpp/build -S tests/ut/cpp"
        )
    exported = {
        (entry["arch"], entry["runtime"]): Path(entry["path"])
        for entry in json.loads(_PYUT_MANIFEST.read_text())
        if entry["handle"] == handle
    }
    # The manifest states what configure intended to build, so a pair missing
    # from it is a declaration that lost an axis — not an unbuilt tree, which
    # the existence check below is for.
    assert set(exported) == set(_COLLECTOR_BUILDS), (
        f"the C++ tree exports {sorted(exported)} for handle {handle!r}, "
        f"but the roundtrip covers {sorted(_COLLECTOR_BUILDS)}. Its declaration in "
        "tests/ut/cpp/common/platform/CMakeLists.txt has lost a combination."
    )
    return exported


def _run_exporter(tmp_path: Path, arch: str, runtime: str, handle: str, case: str) -> None:
    exported = _collectors(handle)
    if not any(path.exists() for path in exported.values()):
        pytest.skip(f"{_PYUT_MANIFEST.parent} is configured but not built; run cmake --build tests/ut/cpp/build")
    binary = exported[(arch, runtime)]
    # Some sibling exists, so the tree is built and this one's absence is that
    # target having failed or been excluded, which is not a skip.
    assert binary.exists(), f"the tree is built but {binary} is absent"
    completed = subprocess.run(
        [str(binary), f"--gtest_filter=*{case}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, f"exporter case failed:\n{completed.stdout}\n{completed.stderr}"


def _export_two_runs(tmp_path: Path, arch: str, runtime: str) -> list[Path]:
    _run_exporter(tmp_path, arch, runtime, _COLLECTOR_HANDLE, "ExportsTwoRunsDistinctly")
    paths = sorted(
        (tmp_path / _EXPORT_SUBDIR).glob("recording_*/execution_*/chip_swimlane_records.json"),
        key=lambda path: int(path.parent.name.removeprefix("execution_")),
    )
    assert [path.parent.name for path in paths] == ["execution_7", "execution_8"]
    return paths


@pytest.mark.parametrize(("arch", "runtime"), _COLLECTOR_BUILDS)
def test_singleton_strides_in_args_dump_and_tmr_replay(tmp_path, arch, runtime):
    _run_exporter(tmp_path, arch, runtime, "args_dump_retained_runs", "ExportsSingletonStridesForReplay")
    manifest = tmp_path / "singleton-replay" / "recording_0" / "execution_1" / "args_dump" / "args_dump.json"
    data = json.loads(manifest.read_text())
    assert data["execution_sequence"] == 1
    assert data["bin_file"] == "args.bin"
    _, count, args, _ = core_swimlane.reconstruct_task_args(manifest, [5])
    assert count == 2
    payload = (manifest.parent / data["bin_file"]).read_bytes()
    for record in data["args"]:
        slot = record["arg_index"]
        stride = slot + 1
        assert record["shape"] == [64, 1] and record["strides"] == [stride, 64]
        assert record["is_contiguous"] is (slot == 0)
        assert args[slot]["strides"] == record["strides"]
        assert args[slot]["is_contiguous"] is record["is_contiguous"]
        start = record["bin_offset"]
        assert record["bin_size"] == 64 * 4
        assert struct.unpack_from("<64i", payload, start) == tuple(range(0, 64 * stride, stride))

    if runtime == TMR_RUNTIME:
        host = core_swimlane.emit_replay_host(count, args)
        for slot in range(count):
            assert f"const uint32_t strd[] = {{{slot + 1}, 64}};" in host
            assert f"t{slot}Bytes, 0ULL, shp, strd, 2, {core_swimlane.DTYPE_RAW['INT32']}, {int(slot == 0)});" in host


@pytest.mark.parametrize(("arch", "runtime"), _COLLECTOR_BUILDS)
def test_two_runs_reusing_task_ids_stay_attributed(tmp_path, arch, runtime):
    """Two runs, same core, same reg_task_ids, different times — each keeps its own."""
    first, second = _export_two_runs(tmp_path, arch, runtime)
    identities = []
    for sequence, path in enumerate((first, second), start=7):
        records = read_perf_data(path)
        assert records["runtime"] == runtime
        tasks = records["tasks"]
        assert len(tasks) == 3
        assert {task["execution_sequence"] for task in tasks} == {sequence}
        assert {task["core_id"] for task in tasks} == {0}
        identities.append(sorted((task["task_id"], task["reg_task_id"]) for task in tasks))
        for task in tasks:
            assert task["duration_us"] == pytest.approx(task["end_time_us"] - task["start_time_us"])
    assert identities[0] == identities[1]
    first_raw, second_raw = (json.loads(path.read_text()) for path in (first, second))
    assert max(row[4] for row in first_raw["aicore_tasks"]) < min(row[3] for row in second_raw["aicore_tasks"])


@pytest.mark.parametrize(("arch", "runtime"), _COLLECTOR_BUILDS)
def test_export_names_the_execution_once(tmp_path, arch, runtime):
    calendar = arch == "a5" and runtime == HBG_RUNTIME
    columns = 8 if calendar else 6
    for sequence, path in enumerate(_export_two_runs(tmp_path, arch, runtime), start=7):
        data = json.loads(path.read_text())
        assert data["metadata"]["runtime"] == runtime
        assert data["metadata"]["collection"]["execution_end"]["sequence"] == sequence
        assert data["metadata"].get("scheduler_model") == (CALENDAR_MODEL if calendar else None)
        assert len(data["aicore_tasks"]) == 3
        for row in data["aicore_tasks"]:
            assert len(row) == columns
            if calendar:
                assert row[6:] == [0, 1]
        assert all(len(row) == 4 for row in data["scheduler_tasks"]["records"])


def test_duplicate_identity_within_one_execution_is_an_error(tmp_path):
    payload = (
        Capture(runtime=TMR_RUNTIME, execution_sequence=7)
        .aicore_task(task_id=0x101, start=1010, end=1015, receive_to_start=2, reg_task_id=1)
        .aicore_task(task_id=0x999, start=1030, end=1035, receive_to_start=2, reg_task_id=1)
        .scheduler_task(reg_task_id=1, dispatch=1006, finish=1017)
        .build()
    )
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate aicore_tasks join key"):
        read_perf_data(path)


def test_same_ids_in_different_executions_are_not_a_duplicate(tmp_path):
    tasks = []
    for sequence, start in ((7, 1010), (8, 9010)):
        payload = (
            Capture(runtime=TMR_RUNTIME, execution_sequence=sequence)
            .task(task_id=0x101, start=start, end=start + 5, reg_task_id=1)
            .build()
        )
        path = tmp_path / f"records_{sequence}.json"
        path.write_text(json.dumps(payload))
        tasks.extend(read_perf_data(path)["tasks"])
    assert [task["execution_sequence"] for task in tasks] == [7, 8]


def _trace_tasks_for_two_runs():
    """Two runs of the same two-task chain: same ids, same core, run 8 far later."""
    tasks = []
    for sequence, base in ((7, 10.0), (8, 100.0)):
        for index, task_id in enumerate((0x101, 0x102)):
            start = base + index * 2.0
            tasks.append(
                {
                    "task_id": task_id,
                    "func_id": 0,
                    "core_id": 0,
                    "core_type": "aiv",
                    "start_time_us": start,
                    "end_time_us": start + 1.0,
                    "duration_us": 1.0,
                    "dispatch_time_us": start - 0.5,
                    "finish_time_us": start + 1.2,
                    "receive_time_us": start - 0.2,
                    "local_setup_us": 0.2,
                    "execution_sequence": sequence,
                }
            )
    return tasks


def _dependency_flow_pairs(trace_path):
    """(start, finish) endpoint pairs for every dependency arrow in the trace."""
    events = json.loads(Path(trace_path).read_text())["traceEvents"]
    by_id = defaultdict(dict)
    for event in events:
        if event.get("cat") == "flow" and event.get("name") in ("dependency", "hb_violation"):
            by_id[event["id"]][event["ph"]] = event
    return [(pair["s"], pair["f"]) for pair in by_id.values() if "s" in pair and "f" in pair]


def test_two_runs_do_not_produce_cross_run_dependency_arrows(tmp_path):
    """The final trace keeps run boundaries, not just the parsed task list.

    deps.json is the run-independent static graph, so both runs of A -> B carry
    the same edge. Rendering from a task map merged across runs pairs run 1's
    producer with run 2's consumer: an arrow that moves forward in wall-clock
    time but describes a dependency that never existed.

    Export → parse cannot catch this; only the rendered trace can.
    """
    tasks = _trace_tasks_for_two_runs()
    out = tmp_path / "trace.json"
    generate_chrome_trace_json(tasks, str(out), deps_edges={0x101: [0x102]}, runtime_name=TMR_RUNTIME)

    pairs = _dependency_flow_pairs(out)
    assert pairs, "no dependency arrows were emitted, so this proves nothing"

    run7_end = max(t["end_time_us"] for t in tasks if t["execution_sequence"] == 7)
    run8_start = min(t["start_time_us"] for t in tasks if t["execution_sequence"] == 8)

    # No arrow may span the two runs.
    for start_event, finish_event in pairs:
        low = min(start_event["ts"], finish_event["ts"])
        high = max(start_event["ts"], finish_event["ts"])
        assert not (low <= run7_end and high >= run8_start), (
            f"dependency arrow spans both runs: ({low}, {high}); run 7 ends {run7_end}, run 8 starts {run8_start}"
        )

    # And each run must keep its own arrow in each view. This is the assertion
    # that actually discriminates: rendering from a map merged across runs makes
    # one task's two executions look like two SPMD subtasks of a single task, so
    # the anchor collapses to the earliest slice and the later run's arrow is
    # dropped rather than misdrawn. Counting per view per run catches that;
    # checking only that no arrow spans runs does not.
    per_view_per_run = defaultdict(set)
    for start_event, finish_event in pairs:
        view = start_event["pid"]
        run = 7 if max(start_event["ts"], finish_event["ts"]) <= run7_end else 8
        per_view_per_run[view].add(run)
    assert per_view_per_run, "no view emitted a dependency arrow"
    for view, runs in sorted(per_view_per_run.items()):
        assert runs == {7, 8}, f"view pid={view} rendered arrows for runs {sorted(runs)}, expected both"
    assert len(pairs) == 2 * len(per_view_per_run), (
        f"expected exactly one arrow per run per view, got {len(pairs)} across {len(per_view_per_run)} view(s)"
    )


def test_two_runs_do_not_report_a_happens_before_violation(tmp_path):
    """A cross-run pairing surfaces as a bogus hb_violation; there must be none."""
    out = tmp_path / "trace.json"
    generate_chrome_trace_json(
        _trace_tasks_for_two_runs(), str(out), deps_edges={0x101: [0x102]}, runtime_name=TMR_RUNTIME
    )

    events = json.loads(out.read_text())["traceEvents"]
    violations = [e for e in events if e.get("name") == "hb_violation"]
    assert not violations, f"cross-run pairing produced {len(violations)} bogus happens-before violation(s)"


@pytest.mark.parametrize(("arch", "runtime"), _COLLECTOR_BUILDS)
def test_recorded_window_real_producer_export_keeps_duplicate_rows(tmp_path, monkeypatch, arch, runtime):
    from simpler_setup.tools import swimlane_converter as sc  # noqa: PLC0415

    exported = _collectors("chip_swimlane_retained_runs")
    if not any(path.exists() for path in exported.values()):
        pytest.skip("the exporter roundtrip follows the C++ build")
    binary = exported[(arch, runtime)]
    assert binary.exists(), f"the C++ tree is built but {binary} is absent"
    completed = subprocess.run(
        [str(binary), "--gtest_filter=*RecordedWindowKeepsRepeatedProducerRowsAndOnePreparation"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    path = tmp_path / "chip_swimlane_recorded_window" / arch / runtime / "records.json"
    before = path.read_bytes()
    raw = json.loads(before)
    assert raw["metadata"]["runtime"] == runtime
    collection = raw["metadata"]["collection"]
    assert collection["recorded_window"] is True and collection["counts_unknown"] is True
    assert all(collection[key] is None for key in ("device_total", "device_dropped", "fatal", "reconciliation"))
    for population in ("aicore_tasks", "scheduler_tasks"):
        assert collection["host_receipts"][population]["received_records"] == 5
        assert collection["host_receipts"][population]["retained_records"] == 5
    assert len(raw["aicore_tasks"]) == len(raw["scheduler_tasks"]["records"]) == 5
    assert [row[2] for row in raw["aicore_tasks"]] == [1, 2, 1, 2, 3]
    assert raw["scheduler_records"]["streams"][0]["capture"] == {
        "committed": 2,
        "dropped": None,
        "truncated": None,
    }
    output = tmp_path / "window.perfetto.json"
    monkeypatch.setattr(sc.sys, "argv", ["swimlane_converter", str(path), "--output", str(output)])
    assert sc.main() == 0
    device = json.loads(output.read_text())
    host = json.loads(output.with_name(device["metadata"]["host_preparation_file"]).read_text())
    assert device["metadata"]["clock_domain"] == "device_syscnt_cycles"
    assert device["metadata"]["collection"] == collection
    intervals = [event for event in device["traceEvents"] if event["ph"] == "X"]
    assert len(intervals) == 12
    for population, count in (("aicore_tasks", 5), ("scheduler_tasks", 5), ("scheduler_records", 2)):
        observed = [event for event in intervals if event["args"]["population"] == population]
        assert len(observed) == count
        assert [event["args"]["record_index"] for event in observed] == list(range(count))
    assert all(event["ph"] in ("M", "X") for event in device["traceEvents"])
    assert host["metadata"]["clock_domain"] == "host_monotonic_ns" and host["metadata"]["preparation_only"] is True
    assert len([event for event in host["traceEvents"] if event["ph"] == "X"]) == 1
    assert path.read_bytes() == before
