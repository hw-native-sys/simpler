import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import struct

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.fixture(scope="module")
def abi():
    previous_path = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        return runpy.run_path(str(HARNESS / "abi_selftest.py"))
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


def test_actual_output_join_positive_lifetime_and_failure_frontiers(abi, backings):
    abi["positive_controls"](backings)


@pytest.mark.parametrize("defect", ("address", "size", "token", "command", "epoch", "missing", "duplicate",
                         "reordered", "checkpoint_missing", "checkpoint_duplicate", "map_address",
                         "wrong_failed_unmap", "failed_output"))
def test_join_rejects_unattributed_or_incomplete_observations(abi, backings, defect):
    frame, expected = abi["mutated_frame"](backings, defect)
    with pytest.raises(RuntimeError, match=expected):
        abi["AcquisitionModel"](backings).complete(frame)


def test_sequence_bearing_packets_and_complete_asserted_controls(abi, backings):
    abi["self_tests"](backings)


@pytest.mark.parametrize("defect,code", (("identity", "native-driver-identity"), ("copy", "native-copy-provenance"),
                         ("residual", "residual-reservation"), ("release", "native-release-provenance")))
def test_lifetime_copy_and_cleanup_remain_bound_to_native_acquisition(abi, backings, defect, code):
    frames = abi["lifecycle_frames"](backings)
    if defect == "identity":
        frames[0]["result"]["identity"] = [99, 0x5000, 0x700000]
    elif defect == "copy":
        frames[1]["events"][0]["address"] += 0x4000
    elif defect == "residual":
        frames[3]["samples"][0]["maps"] = frames[0]["samples"][0]["maps"]
    elif defect == "release":
        frames[3]["events"][1]["address"] += 0x4000
    model = abi["AcquisitionModel"](backings)
    with pytest.raises(RuntimeError, match=code):
        for frame in frames:
            model.complete(frame)


def test_native_pipe_eof_remains_an_unacknowledged_command(abi, backings):
    native_witness = abi["AcquisitionModel"].complete.__globals__["NativeWitness"]
    witness = native_witness(backings, lambda *args, **kwargs: None)
    witness.command = "checkpoint"
    descriptor, writer = os.pipe()
    os.set_blocking(descriptor, False)
    os.close(writer)
    try:
        with pytest.raises(RuntimeError, match="peer-ack-missing.*native.*eof"):
            witness.drain(descriptor, os.getpid())
        assert not witness.frames and not witness.events
    finally:
        os.close(descriptor)


def test_truncated_native_packet_is_not_credited_at_command_ack(abi, backings):
    native_witness = abi["AcquisitionModel"].complete.__globals__["NativeWitness"]
    witness = native_witness(backings, lambda *args, **kwargs: None)
    witness.command = "checkpoint"
    witness.buffer = struct.pack("=Q", 0x564D4D544150)
    with pytest.raises(RuntimeError, match="native-packet-size"):
        witness.complete(os.getpid(), {}, None, True)
    assert not witness.frames
