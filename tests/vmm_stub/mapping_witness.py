from __future__ import annotations

import os
import struct

from protocol import require
from vma import read_maps, validate_maps, validate_reservation


class MappingWitness:
    def __init__(self, backings, recorder):
        self.backings = backings
        self.record = recorder
        self.live = {}
        self.released = []
        self.samples = []
        self.history = []
        self.command = "ready"
        self.before = None
        self.backing_ids = {descriptor: (os.major(os.fstat(descriptor).st_dev),
                            os.minor(os.fstat(descriptor).st_dev), os.fstat(descriptor).st_ino)
                            for descriptor in backings.descriptors.values()}

    def begin(self, command, snapshot):
        self.command = command
        self.before = snapshot
        self.samples = []
        if command == "import":
            self.released = []

    def phase(self, pid, descriptor, acknowledgement):
        packet = os.read(descriptor, 32)
        require(bool(packet), "peer-ack-missing", self.command)
        require(len(packet) == 32, "vma-checkpoint-missing")
        try:
            phase, address, size, token = struct.unpack("=QQQQ", packet)
            require(phase in (1, 2, 3, 4), "vma-checkpoint-malformed")
            if phase in (1, 2):
                require(address > 0 and size == self.backings.size and token in self.backing_ids,
                        "vma-checkpoint-malformed")
            if phase == 1:
                require(address not in self.live, "vma-checkpoint-duplicate")
                self.live[address] = (address, size, self.backing_ids[token])
            elif phase == 2:
                require(address in self.live and self.live[address][1] == size,
                        "vma-checkpoint-unmatched-release")
                del self.live[address]
                self.released.append((address, size))
            sample = {"phase": phase, "address": address, "size": size, "token": token,
                      "command": self.command, "pid": pid, "maps": read_maps(pid),
                      "expected": list(self.live.values()), "released": list(self.released)}
            self.samples.append(sample)
            self.history.append(sample)
            self.record("vma-native-checkpoint", **sample)
        finally:
            os.write(acknowledgement, b"1")

    def validate_sample(self, sample):
        require(isinstance(sample, dict) and all(key in sample for key in
                ("maps", "expected", "released", "phase", "command", "pid")), "vma-checkpoint-missing")
        expected = sample["expected"]
        if sample["phase"] == 1:
            require(all(key in sample for key in ("address", "size", "token")), "vma-checkpoint-missing")
            address, size, token = sample["address"], sample["size"], sample["token"]
            require(token in self.backing_ids and size > 0 and
                    (address, size, self.backing_ids[token]) in expected, "vma-checkpoint-malformed")
            validate_reservation(sample["maps"], address, size)
            expected = [extent for extent in expected if extent[0] != address]
        return validate_maps(sample["maps"], expected, sample["released"],
                             set(self.backing_ids.values()))

    def complete(self, pid, result, enforce):
        if self.before is not None:
            previous = self.before["successes"]
            successes = result["snapshot"]["successes"]
            require(successes[:len(previous)] == previous, "vma-phase-trace")
            delta = successes[len(previous):]
            require(sum(sample["phase"] == 1 for sample in self.samples) == delta.count("reserve")
                    and sum(sample["phase"] == 2 for sample in self.samples) == delta.count("release"),
                    "vma-checkpoint-missing")
        if self.command in ("close", "destroy"):
            require(sum(sample["phase"] == (3 if self.command == "close" else 4)
                        for sample in self.samples) == 1, "vma-checkpoint-missing")
        sample = {"phase": "ack", "command": self.command, "pid": pid, "maps": read_maps(pid),
                  "expected": list(self.live.values()), "released": list(self.released)}
        self.history.append(sample)
        self.record("vma-ack-checkpoint", **sample)
        if enforce:
            for checkpoint in self.samples:
                self.validate_sample(checkpoint)
            self.validate_sample(sample)
