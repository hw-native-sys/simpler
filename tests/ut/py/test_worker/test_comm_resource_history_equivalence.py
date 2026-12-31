import os
import runpy
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.fixture(scope="module")
def history():
    previous_path = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        return runpy.run_path(str(HARNESS / "resource_history.py"))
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


def reused_frames(history, backings, recycle_physical=False):
    globals_scope = history["AcquisitionModel"].complete.__globals__
    previous_path = list(sys.path)
    sys.path.insert(0, str(HARNESS))
    try:
        lifecycle = runpy.run_path(str(HARNESS / "abi_selftest.py"))["lifecycle_frames"]
        original = lifecycle(backings)
        replacement = deepcopy(original)
    finally:
        sys.path[:] = previous_path
    token = backings.descriptors["b"]
    physical = original[0]["result"]["identity"][2] + (0 if recycle_physical else 4096)
    for frame in replacement:
        if frame["command"] == "import":
            frame["result"]["handle"] = 100
            frame["request"]["token"] = "b"
        frame["result"]["identity"] = [100, 0x1000, physical]
        for event in frame["events"]:
            if event["physical"]:
                event["physical"] = physical
            if event["op"] == 1:
                event["token"] = token
        for sample in frame["samples"]:
            sample["token"] = token
    first_identity = original[0]["result"]["identity"]
    stale_close = deepcopy(original[4])
    stale_destroy = deepcopy(original[5])
    for frame in (stale_close, stale_destroy):
        frame["maps"] = replacement[0]["maps"]
    frames = [original[0], original[3], replacement[0], replacement[1], stale_close,
              stale_destroy, replacement[3], replacement[5]]
    for epoch, frame in enumerate(frames, 1):
        slot = "retained" if frame in (original[0], original[3], stale_close, stale_destroy) else "survivor"
        frame["epoch"] = frame["request"]["seq"] = frame["result"]["seq"] = epoch
        frame["request"]["slot"] = slot
        frame["request"]["owner"] = "owner-" + slot
        frame["result"]["snapshot"] = {"resources": [1, 1, 1], "errors": 0, "hits": 0}
        frame["result"]["inventory"] = {}
        for event in frame["events"]:
            event["epoch"] = epoch
    assert first_identity[0] != frames[2]["result"]["identity"][0]
    assert globals_scope["AcquisitionModel"] is history["AcquisitionModel"]
    return frames


@pytest.mark.parametrize("recycle_physical", (False, True))
def test_synthetic_legitimate_address_and_physical_reuse(history, backings, recycle_physical):
    frames = reused_frames(history, backings, recycle_physical)
    model = history["replay"](frames, history["AcquisitionModel"](backings))
    temporal = history["replay"](frames, history["TemporalHistoryModel"]())
    assert not model.slots and not model.reservations and not model.physical and not temporal.owners
    assert [entry["state"] for entry in model.generations.values()] == ["destroyed", "destroyed"]
    with pytest.raises(RuntimeError, match="native-return-completeness"):
        history["replay"](frames, history["LegacyAcquisitionModel"](backings))


def test_synthetic_generation_confusion_replays_are_asserted(history, backings):
    records = []
    history["negative_replays"](backings, reused_frames(history, backings),
                                lambda kind, **payload: records.append((kind, payload)))
    assert records[0][0] == "history-synthetic-rejections"
    assert records[0][1]["evidence_class"] == "observation-mutations-not-native-mutants"
    assert len(records[0][1]["reduced_seed"]) == 4


def test_bounded_grammar_retains_required_stale_close(history):
    assert list(history["programs"]()) == [("close",), ("close", "destroy"),
                                           ("close", "close"), ("close", "close", "destroy")]


def test_equivalence_must_reject_deleted_survivor_cleanup(history):
    with pytest.raises(RuntimeError, match="history-equivalence"):
        history["equivalent"]([{"events": [4, 5, 6]}], [{"events": []}])


def test_unreached_reuse_is_not_success(history, backings):
    frames = reused_frames(history, backings)
    frames[2]["result"]["identity"][1] += 8192
    with pytest.raises(RuntimeError, match="history-reuse-unreached"):
        history["reuse_prerequisite"](frames)
