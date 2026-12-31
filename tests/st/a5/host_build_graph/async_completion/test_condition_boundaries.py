#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import warnings

import pytest

from simpler_setup.tools.hbg.task_id import TaskId

from .helpers import (
    CONDITION_LIMIT,
    Case,
    CounterRunner,
    Scenario,
    error_log_cursor,
    failed_calendar_capture,
    failure_evidence,
    l3_case,
)

pytestmark = [
    pytest.mark.manual,  # Extended async acceptance contracts; run with --manual include.
    pytest.mark.platforms(["a5sim", "a5"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("count", [0, 1, CONDITION_LIMIT - 1, CONDITION_LIMIT])
@l3_case
def test_condition_count_boundaries(run_case, count):
    run_case(Case(conditions=count, delay_ms=10 if count > 1 else 0))


@pytest.mark.parametrize("initial,expected", [(0, 0), (0, 1), (1, 1), (2, 1), (2**31 - 2, 2**31 - 1)])
@l3_case
def test_ge_threshold(run_case, initial, expected):
    run_case(Case(initial_signal=initial, expected=expected))


@l3_case
def test_last_condition_controls_completion(run_case):
    run_case(Case(scenario=Scenario.TWO_CONDITIONS, conditions=2, delay_ms=20))


def _check_graph_overflow(raw, instances):
    # Overflow can stop the first barrier before any lane receives it.
    assert any("graph_shell_id" in row for row in raw["aicpu_lifecycle_records"])
    events = raw["calendar_task_events"]
    assert not events["dropped"] and not events["unmatched_deferred_updates"]
    # counter.cpp emits a shell then a post-EXIT consumer per instance.
    # Each shell contains a waiter, publisher, then the inner consumer.
    consumers = set()
    for shell in range(0, 2 * instances, 2):
        consumers.add(TaskId.make_sub_task(shell, 2).raw)
        consumers.add(TaskId.make_global(shell + 1).raw)
    # Failed Host outputs are unspecified. Inspect both device streams independently.
    for task in raw["aicore_tasks"]:
        assert task[1] not in consumers, f"Graph consumer ran during overflow: {task}"
    for event in events["records"]:
        if event["kind"] in ("kernel_end", "completion_issue", "local_retired"):
            assert event["task_id"] not in consumers, f"Graph consumer ran during overflow: {event}"


@pytest.mark.parametrize(
    "scenario,instances,level",
    [(Scenario.BASIC, 1, 4), (Scenario.GRAPH, 2, 4), (Scenario.BASIC, 1, 0)],
    ids=["ordinary", "graph_2", "after_success_no_diagnostics"],
)
@l3_case
def test_capacity_overflow_is_not_success(st_platform, st_device_ids, tmp_path, capfd, scenario, instances, level):
    case = Case(scenario=scenario, instances=instances, conditions=CONDITION_LIMIT + 1)
    # With no diagnostics or training, the overflow can reuse the support probe's successful record.
    with CounterRunner(
        st_platform, st_device_ids, tmp_path, case, profiling_level=level, disable_pgo=level == 0
    ) as runner:
        runner.require_support()
        capfd.readouterr()
        cursor = error_log_cursor()
        with pytest.raises(RuntimeError) as failure:
            runner.submit().wait(timeout=30)
        captured = capfd.readouterr()
        evidence = failure_evidence(failure.value, captured, cursor)
        (tmp_path / "overflow.log").write_text(evidence)
        assert "ASYNC_WAIT_OVERFLOW" in evidence, evidence
        runner.close_after_expected_error(capfd)
        if scenario == Scenario.GRAPH:
            raw = failed_calendar_capture(runner.capture, st_platform, evidence, -102, "ASYNC_WAIT_OVERFLOW")
            if raw is None:
                message = (
                    "A5 overflow and stream abort confirmed without a capture. Graph consumer execution unverified."
                )
                (tmp_path / "overflow.log").write_text(f"{evidence}\n{message}\n")
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                _check_graph_overflow(raw, instances)


@l3_case
def test_skipped_async_kernel_does_not_hold_successor(run_case):
    run_case(Case(conditions=0, skip=True))
