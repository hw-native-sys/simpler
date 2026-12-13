# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 chip context reuses the selected invocation without fitting a clock offset."""

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from simpler_setup.tools import swimlane_converter as sc
from simpler_setup.tools.chip_host_context import attach_host_orch
from simpler_setup.tools.hbg.phases import MARKER_PHASES
from simpler_setup.tools.hbg.resource_view import capture_context
from simpler_setup.tools.trace_views import split_trace_views


def pair() -> tuple[dict[str, Any], dict[str, Any]]:
    split: dict[str, Any] = dict(
        pair_id="same",
        source_timeline_origin_ns=1000000,
        source_clock_alignment=dict(status="bounded", host_anchor_min_ns=1150000, host_anchor_max_ns=1160000),
    )
    host: dict[str, Any] = dict(
        traceEvents=[
            dict(ph="M", pid=1, tid=11, name="thread_name", args=dict(name="L2 Orch Main / PID 9 / TID 11")),
            dict(
                ph="X",
                pid=1,
                tid=11,
                ts=20,
                dur=10,
                name="run7 Host Orch",
                args=dict(os_pid=9, os_tid=11, host_invocation=70, run_id=7, run_epoch=7),
            ),
            dict(
                ph="X",
                pid=1,
                tid=11,
                ts=60,
                dur=10,
                name="run8 Host Orch",
                args=dict(os_pid=9, os_tid=11, host_invocation=80, run_id=8, run_epoch=8),
            ),
        ],
        metadata=dict(
            timeline_origin_ns=1100000,
            split_view=dict(split, source_time_offset_us=100),
            host_orch=dict(
                runs=[
                    dict(
                        os_pid=9,
                        host_invocation=70,
                        run_id=7,
                        dispatch_id=77,
                        run_epoch=7,
                        slot_id=0,
                        generation=1,
                        start_ns=1150000,
                        end_ns=1300000,
                    )
                ],
                point_timestamps=[
                    dict(
                        name="dispatch",
                        ts_ns=1150000,
                        args=dict(
                            os_pid=9, host_invocation=70, run_id=7, dispatch_id=77, run_epoch=7, slot_id=0, generation=1
                        ),
                    )
                ],
            ),
        ),
    )
    run = host["metadata"]["host_orch"]["runs"][0]
    identity = {k: run[k] for k in ["os_pid", "host_invocation", "run_id", "dispatch_id", "slot_id", "generation"]}
    split["source_clock_alignment"]["host_identity"] = identity
    host["metadata"]["host_orch"]["passes"] = [
        dict(
            pid=e["args"]["os_pid"],
            inv=e["args"]["host_invocation"],
            identity=dict(identity, **e["args"]),
            records=[
                dict(
                    phase=e["name"],
                    start_ns=1100000 + int(e["ts"] * 1000),
                    end_ns=1100000 + int((e["ts"] + e["dur"]) * 1000),
                    tid=11,
                    detail=0,
                )
            ],
        )
        for e in host["traceEvents"]
        if e.get("ph") == "X"
    ]
    chip: dict[str, Any] = dict(
        traceEvents=[
            dict(
                ph="X",
                pid=2,
                tid=30040,
                ts=0,
                dur=15,
                name="Graph Init",
                args=dict(execution_sequence=31, first_start_us=20),
            ),
            dict(ph="X", pid=4, tid=10001, ts=20, dur=60, name="kernel", args=dict(execution_sequence=31)),
        ],
        metadata=dict(
            timeline_origin_ns=1160000,
            split_view=dict(split, source_time_offset_us=160),
            collection=dict(execution_end=dict(sequence=31), host_invocation=dict(pid=9, inv=70)),
            graph_scheduler=dict(
                instances=[dict(execution_sequence=31, first_start_us=20, preparation_to_execution_us=2)]
            ),
        ),
    )
    return host, chip


def test_current_orch_selected_and_device_relative_timing_rebased_consistently():
    host, chip = pair()
    original = copy.deepcopy((host, chip))
    out = attach_host_orch(host, chip)
    detail = [e for e in out["traceEvents"] if e.get("pid") == 1 and e.get("ph") == "X"]
    assert len(detail) == 1 and detail[0]["args"]["run_id"] == 7 and detail[0]["ts"] == 0 and detail[0]["dur"] == 10
    device = [e for e in out["traceEvents"] if e.get("pid") in [2, 3, 4]]
    assert [(e["ts"], e["dur"]) for e in device] == [(40, 15), (60, 60)]
    assert device[0]["args"]["first_start_us"] == 60
    assert out["metadata"]["graph_scheduler"]["instances"][0]["first_start_us"] == 60
    assert out["metadata"]["graph_scheduler"]["instances"][0]["preparation_to_execution_us"] == 2
    assert out["metadata"]["timeline_origin_ns"] == 1120000
    assert out["metadata"]["host_orch_context"]["launch_timestamp_us"] == 30
    assert out["metadata"]["split_view"]["source_time_offset_us"] == 120
    assert not any(e.get("pid") == 1 and e.get("ph") in ["i", "s", "t", "f"] for e in out["traceEvents"])
    assert (host, chip) == original


def test_pair_alignment_identity_and_missing_detail_fail_closed():
    host, chip = pair()
    wrong = copy.deepcopy(chip)
    wrong["metadata"]["collection"]["host_invocation"]["inv"] = 71
    with pytest.raises(ValueError, match="clock placement"):
        attach_host_orch(host, wrong)
    wrong = copy.deepcopy(chip)
    wrong["traceEvents"][0]["args"]["execution_sequence"] = 7
    with pytest.raises(ValueError, match="one selected"):
        attach_host_orch(host, wrong)
    wrong = copy.deepcopy(host)
    wrong["metadata"]["split_view"]["pair_id"] = "other"
    with pytest.raises(ValueError, match="pair"):
        attach_host_orch(wrong, chip)
    wrong = copy.deepcopy(host)
    wrong["metadata"]["split_view"]["source_clock_alignment"]["host_anchor_min_ns"] = 1140000
    with pytest.raises(ValueError, match="alignment"):
        attach_host_orch(wrong, chip)
    wrong = copy.deepcopy(host)
    wrong["metadata"]["host_orch"]["point_timestamps"][0]["args"]["generation"] = 99
    with pytest.raises(ValueError, match="launch"):
        attach_host_orch(wrong, chip)
    wrong = copy.deepcopy(host)
    wrong["metadata"]["host_orch"]["passes"][0]["identity"]["generation"] = 8
    with pytest.raises(ValueError, match="identity"):
        attach_host_orch(wrong, chip)
    wrong = copy.deepcopy(host)
    wrong["metadata"]["host_orch"]["passes"] = []
    with pytest.raises(ValueError, match="detail"):
        attach_host_orch(wrong, chip)


def test_native_capture_records_split_and_attach_without_host_layout(tmp_path):
    record = dict(phase="graph_submit", start_ns=1120000, end_ns=1130000, tid=11, detail=0)
    (tmp_path / "host_phase_records.jsonl").write_text(json.dumps(dict(pid=9, inv=70, records=[record])) + "\n")
    prefix = "[STRACE] v=1 pid=9 tid=11 inv=70 hid=0 depth=0 name="
    (tmp_path / "host_clock_alignment.9.log").write_text(
        prefix
        + "chip.run ts=1100000 dur=200000 run_id=7 dispatch_id=77 run_epoch=7 slot_id=0 generation=1\n"
        + prefix
        + "chip.run.runner_run.aicpu_launch ts=1150000 dur=0\n"
    )
    context = capture_context(tmp_path)
    assert context is not None
    trace: dict[str, Any] = dict(
        traceEvents=[dict(ph="X", pid=4, tid=10001, ts=200, dur=10, name="kernel", args=dict(execution_sequence=31))],
        metadata=dict(
            timeline_origin_ns=1000000,
            clock_alignment=dict(status="bounded", slack_ns=10000),
            collection=dict(execution_end=dict(sequence=31), host_invocation=dict(pid=9, inv=70)),
        ),
    )
    identity = {k: v for k, v in context["native_invocations"]["runs"][0].items() if k != "start_ns"}
    trace["metadata"]["clock_alignment"]["host_identity"] = identity
    trace["metadata"]["runtime"] = "host_build_graph"
    trace["metadata"]["host_orch"] = dict(context["native_invocations"], passes=context["passes"])
    host, chip = split_trace_views(trace)
    (launch,) = [e for e in host["traceEvents"] if e.get("cat") == "host_slot"]
    assert host["metadata"]["timeline_origin_ns"] + round(launch["ts"] * 1000) == 1150000
    assert launch["args"]["slot_id"] == 0 and launch["args"]["generation"] == 1
    result = attach_host_orch(host, chip)
    intervals = [e for e in result["traceEvents"] if e.get("pid") == 1 and e.get("ph") == "X"]
    assert len(intervals) == 1
    assert intervals[0]["name"] == "graph_submit"
    assert intervals[0]["ts"] == 0 and intervals[0]["dur"] == 10
    assert result["metadata"]["host_orch_context"]["native_identity"]["host_invocation"] == 70


def test_graph_marker_vocabulary_matches_cpp_wire_names():
    source = (Path(__file__).resolve().parents[3] / "src/common/host_build_graph/sched_phase_kind.h").read_text()
    kinds = dict(re.findall(r"\b(Graph\w+)\s*=\s*(\d+)", source))
    names = dict(re.findall(r'case SchedPhaseKind::(Graph\w+):\s*return "(graph_\w+)";', source))
    assert set(kinds) == set(names)
    assert len(set(kinds.values())) == len(kinds)
    assert set(names.values()) == MARKER_PHASES | {"graph_prepare"}


def test_same_epoch_from_another_host_cannot_replace_alignment_invocation():
    host, chip = pair()
    for run in host["metadata"]["host_orch"]["runs"]:
        run["os_pid"] = 99
    for point in host["metadata"]["host_orch"]["point_timestamps"]:
        point["args"]["os_pid"] = 99
    with pytest.raises(ValueError, match="clock placement"):
        attach_host_orch(host, chip)


def test_context_inputs_preserve_ordinary_host_tracks_and_flows():
    task = dict(
        task_id=3,
        execution_sequence=1,
        func_id=1,
        core_id=0,
        core_type="aic",
        start_time_us=30,
        end_time_us=40,
        duration_us=10,
        dispatch_time_us=25,
        finish_time_us=45,
    )
    phase = dict(phase="orch_submit", task_id=3, start_time_us=10, end_time_us=20)
    kwargs: dict[str, Any] = dict(
        tasks=[task],
        output_path=None,
        runtime_name="host_build_graph",
        orchestrator_phases=[[phase]],
        orchestrator_source="host",
    )
    ordinary = sc.generate_chrome_trace_json(**kwargs)
    context = dict(
        passes=[
            dict(
                pid=9, inv=70, records=[dict(phase="graph_submit", start_ns=1120000, end_ns=1130000, tid=11, detail=0)]
            )
        ]
    )
    enriched = sc.generate_chrome_trace_json(**kwargs, host_context=context)
    assert ordinary["traceEvents"] == enriched["traceEvents"]
    assert "host_orch" in enriched["metadata"]


def test_saved_full_identity_selects_one_host_despite_foreign_epoch_collision():
    host, chip = pair()
    other = dict(host["metadata"]["host_orch"]["runs"][0], os_pid=99, host_invocation=999)
    host["metadata"]["host_orch"]["runs"].append(other)
    result = attach_host_orch(host, chip)
    assert result["metadata"]["host_orch_context"]["native_identity"]["os_pid"] == 9
    host["metadata"]["host_orch"]["runs"].append(copy.deepcopy(host["metadata"]["host_orch"]["runs"][0]))
    with pytest.raises(ValueError, match="unique"):
        attach_host_orch(host, chip)
