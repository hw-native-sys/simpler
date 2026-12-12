import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.fixture(scope="module")
def recovery():
    previous_path = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        return runpy.run_path(str(HARNESS / "history_selftest.py"))
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


@pytest.fixture
def backings():
    descriptors = [os.open(__file__, os.O_RDONLY), os.open(__file__, os.O_RDONLY)]
    try:
        yield SimpleNamespace(size=8192, descriptors=dict(zip(("a", "b"), descriptors)))
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_failure_recovery_rejections_are_executed(recovery, backings):
    recovery["self_tests"](backings)


@pytest.mark.parametrize("failure", (1, 2, 3))
def test_failed_generation_does_not_occupy_recovery_slot(recovery, backings, failure):
    frames = recovery["failure_recovery_frames"](backings, failure)
    model = recovery["replay"](frames, recovery["TemporalHistoryModel"]())
    assert model.rolled_back == {1: {"slot": "failed", "owner": "owner-failed", "failure": failure,
                                       "state": "rolled_back"}}
    assert not model.owners and not model.cleanup_errors


def test_failed_cleanup_report_cannot_disappear(recovery, backings):
    frames = recovery["failure_recovery_frames"](backings, 3)
    frames[1]["result"]["cleanup"]["peek"] = ""
    with pytest.raises(RuntimeError, match="history-owner-cleanup"):
        recovery["replay"](frames, recovery["TemporalHistoryModel"]())


def test_wrong_fault_exception_is_not_a_reached_frontier(recovery, backings):
    frames = recovery["failure_recovery_frames"](backings, 3)
    frames[0]["result"]["exception"]["type"] = "ValueError"
    with pytest.raises(RuntimeError, match="history-reached-fault"):
        recovery["replay"](frames, recovery["TemporalHistoryModel"]())
