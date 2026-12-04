import json
import os
import runpy
import selectors
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.fixture(scope="module")
def mapping():
    previous = sys.dont_write_bytecode
    previous_path = list(sys.path)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        return runpy.run_path(str(HARNESS / "vma.py"))
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous


def test_interval_positive_controls_and_asserted_rejections(mapping):
    mapping["self_tests"]()


@pytest.mark.parametrize("observation", (None, "", "malformed", "2000-1000 rw-s 0 00:01 123"))
def test_missing_malformed_and_reversed_maps_are_rejected(mapping, observation):
    with pytest.raises(RuntimeError):
        mapping["parse_maps"](observation)


def test_missing_native_checkpoint_is_rejected(mapping):
    previous = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        witness = runpy.run_path(str(HARNESS / "mapping_witness.py"))["MappingWitness"]
        instance = object.__new__(witness)
        with pytest.raises(RuntimeError, match="vma-checkpoint-missing"):
            instance.validate_sample(None)
        instance.before = {"successes": []}
        instance.samples = []
        with pytest.raises(RuntimeError, match="vma-checkpoint-missing"):
            instance.complete(os.getpid(), {"snapshot": {"successes": ["reserve"]}}, True)
        instance.command = "checkpoint"
        events_read, events_write = os.pipe()
        continue_read, continue_write = os.pipe()
        os.close(events_write)
        try:
            with pytest.raises(RuntimeError, match="peer-ack-missing"):
                instance.phase(os.getpid(), events_read, continue_write)
        finally:
            os.close(events_read)
            os.close(continue_read)
            os.close(continue_write)
    finally:
        sys.path[:] = previous
        sys.dont_write_bytecode = previous_bytecode


@pytest.mark.parametrize("alteration,code", ((None, None), ("missing", "reservation-coverage"),
                         ("writable", "reservation-coverage"), ("snapshot", "vma-checkpoint-missing")))
def test_failed_map_still_requires_observed_reservation(mapping, monkeypatch, alteration, code):
    previous = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        witness = runpy.run_path(str(HARNESS / "mapping_witness.py"))["MappingWitness"]
        instance = object.__new__(witness)
        backing = (0, 1, 123)
        sibling = (0, 1, 124)
        pending = (0x1000, 0x2000, backing)
        live_sibling = (0x5000, 0x2000, sibling)
        reserve_maps = "1000-3000 ---p 00000000 00:00 0\n5000-7000 rw-s 00000000 00:01 124\n"
        closed_maps = "5000-7000 rw-s 00000000 00:01 124\n"
        reserve = {"phase": 1, "address": pending[0], "size": pending[1], "token": 7,
                   "maps": reserve_maps, "expected": [pending, live_sibling], "released": [],
                   "command": "import", "pid": os.getpid()}
        release = {"phase": 2, "maps": closed_maps, "expected": [live_sibling],
                   "released": [(pending[0], pending[1])], "command": "import", "pid": os.getpid()}
        if alteration == "missing":
            reserve["maps"] = closed_maps
        elif alteration == "writable":
            reserve["maps"] = reserve_maps.replace("---p", "rw-p")
        elif alteration == "snapshot":
            del reserve["maps"]
        instance.backing_ids = {7: backing, 8: sibling}
        instance.before = {"successes": ["import", "reserve", "map"]}
        instance.samples = [reserve, release]
        instance.command = "import"
        instance.live = {live_sibling[0]: live_sibling}
        instance.released = [(pending[0], pending[1])]
        instance.history = []
        instance.record = lambda *args, **kwargs: None
        monkeypatch.setitem(witness.complete.__globals__, "read_maps", lambda pid: closed_maps)
        result = {"snapshot": {"successes": ["import", "reserve", "map", "import", "reserve", "release", "free"]}}
        if code is None:
            instance.complete(os.getpid(), result, True)
        else:
            with pytest.raises(RuntimeError, match=code):
                instance.complete(os.getpid(), result, True)
    finally:
        sys.path[:] = previous
        sys.dont_write_bytecode = previous_bytecode


@pytest.mark.parametrize("command,acknowledged", (("exit", True), ("exit", False), ("checkpoint", True)))
def test_exit_ack_is_not_hidden_by_checkpoint_eof(mapping, monkeypatch, command, acknowledged):
    previous_path = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    descriptors = []
    try:
        driver = runpy.run_path(str(HARNESS / "driver.py"))
        original_selector = selectors.DefaultSelector

        class CheckpointFirstSelector(original_selector):
            def select(self, timeout=None):
                return sorted(super().select(timeout), key=lambda event: event[0].data != "checkpoint")

        monkeypatch.setattr(selectors, "DefaultSelector", CheckpointFirstSelector)
        stdout_read, stdout_write = os.pipe()
        events_read, events_write = os.pipe()
        continue_read, continue_write = os.pipe()
        descriptors = [stdout_read, stdout_write, events_read, events_write, continue_read, continue_write]
        record = {"seq": 1, "cmd": command, "ok": True, "snapshot": {}, "inventory": {}}
        if acknowledged:
            os.write(stdout_write, (json.dumps(record) + "\n").encode())
        os.close(stdout_write)
        descriptors.remove(stdout_write)
        os.close(events_write)
        descriptors.remove(events_write)
        peer = object.__new__(driver["Peer"])
        peer.process = SimpleNamespace(stdout=os.fdopen(stdout_read, "rb", buffering=0),
                                       pid=os.getpid(), poll=lambda: 0)
        descriptors.remove(stdout_read)
        peer.backings = SimpleNamespace(descriptors={})
        peer.checkpoint_pipes = [events_read, continue_write]
        peer.mapping = object.__new__(driver["MappingWitness"])
        peer.mapping.command = command
        peer.buffer = b""
        peer.transcript = []
        try:
            if command == "exit" and acknowledged:
                assert peer.receive(1, command) == record
            else:
                with pytest.raises(RuntimeError, match="peer-ack-missing"):
                    peer.receive(1, command)
        finally:
            peer.process.stdout.close()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode
