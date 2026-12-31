# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Level-specific checks for TMR chip swimlane captures."""

import json

import pytest
from _capture_builder import Capture
from _task_ids import tmr_task

from simpler_setup import _swimlane_validate
from simpler_setup.tools._runtime_dispatch import TMR_RUNTIME

pytestmark = pytest.mark.ut_arches("a2a3", "a5")


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setattr(_swimlane_validate, "_outputs_dir", lambda: tmp_path)
    out = tmp_path / "case_test" / "recording_0" / "execution_1"
    out.mkdir(parents=True)

    def write(level):
        data = Capture(runtime=TMR_RUNTIME, level=level).task(task_id=tmr_task(0, 1), start=10, end=20)
        if level >= 3:
            data.metadata(core_to_thread=[-1])
            data.sched_phase(phase="complete", start=22, end=25, tasks_processed=5)
            data.sched_phase(phase="release", start=26, end=28, tasks_processed=0)
        raw = data.build()
        raw["metadata"]["collection"]["execution_end"].update(
            start_cycle=1, end_cycle=30, published_buffers=1, status=0, dropped_records=0
        )
        (out / "chip_swimlane_records.json").write_text(json.dumps(raw))
        return out

    return write


def test_level_two_without_deps_still_converts_tasks(capture):
    out = capture(2)
    _swimlane_validate.validate_perf_artifact(
        "case",
        since=0,
        expected_level=2,
        expect_deps=False,
        expected_complete_finishes=6,
        required_sched_phases=("release",),
    )
    assert (out / "_smoke_swimlane.json").is_file()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"require_core_owners": True}, "active core 0 has no scheduler"),
        ({"required_sched_phases": ("release",)}, "phase 'release' carried no work"),
        ({"expected_complete_finishes": 6}, "got 5 Complete FINs, expected 6"),
    ],
)
def test_scheduler_checks_do_not_depend_on_dep_gen(capture, options, error):
    capture(3)
    with pytest.raises(AssertionError, match=error):
        _swimlane_validate.validate_perf_artifact("case", since=0, expected_level=3, expect_deps=False, **options)


def test_requested_dependencies_are_mandatory(capture):
    capture(2)
    with pytest.raises(AssertionError, match="deps.json absent"):
        _swimlane_validate.validate_perf_artifact("case", since=0, expected_level=2, expect_deps=True)
