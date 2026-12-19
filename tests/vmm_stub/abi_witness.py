from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path

from protocol import HERE, OPERATIONS, digest, function, require, stub_path
from vma import read_maps, validate_maps, validate_reservation

SYMBOLS = ("aclrtMemImportFromShareableHandle", "aclrtReserveMemAddress", "aclrtMapMem",
           "aclrtUnmapMem", "aclrtReleaseMemAddress", "aclrtFreePhysical", "aclrtMemcpy")
PACKET = struct.Struct("=13Q")
FIELDS = ("magic", "version", "pid", "seq", "epoch", "op", "rc", "address", "size",
          "physical", "token", "offset", "flags")


def tap_path():
    return (HERE / ".build/libvmm_abi_tap.so").resolve()


def tap_provenance(variant):
    return {"tap": str(tap_path()), "tap_sha256": digest(tap_path().read_bytes()),
            "delegate": str(stub_path(variant).resolve()),
            "delegate_sha256": digest(stub_path(variant).read_bytes()), "symbols": list(SYMBOLS)}


def check_tap(variant):
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    library = ctypes.CDLL(None)
    dladdr = function(ctypes.CDLL("libdl.so.2"), "dladdr", [ctypes.c_void_p, ctypes.POINTER(DlInfo)], ctypes.c_int)
    delegate = function(library, "vmm_tap_delegate", [ctypes.c_char_p], ctypes.c_void_p)
    expected = tap_provenance(variant)
    mapped = Path("/proc/self/maps").read_text().splitlines()
    for key in ("tap", "delegate"):
        require(any(line.split()[-1] == expected[key] for line in mapped if line.split()), "tap-mapped-provenance", key)
    for name in SYMBOLS:
        for address, key in ((ctypes.cast(getattr(library, name), ctypes.c_void_p), "tap"),
                             (delegate(name.encode()), "delegate")):
            info = DlInfo()
            require(dladdr(address, ctypes.byref(info)) and info.filename
                    and str(Path(os.fsdecode(info.filename)).resolve()) == expected[key], "tap-symbol-provenance", name)
    return expected


def decode(packet, pid, sequence, epoch):
    require(len(packet) == PACKET.size, "native-packet-size")
    event = dict(zip(FIELDS, PACKET.unpack(packet)))
    require(event["magic"] == 0x564D4D544150 and event["version"] == 1
            and event["pid"] == pid and event["seq"] == sequence and event["epoch"] == epoch
            and 1 <= event["op"] <= 7, "native-packet-order", event)
    event["rc"] = ctypes.c_int64(event["rc"]).value
    return event


class AcquisitionModel:
    def __init__(self, backings):
        self.size = backings.size
        self.tokens = dict(backings.descriptors)
        self.identities = {descriptor: (os.major(os.fstat(descriptor).st_dev), os.minor(os.fstat(descriptor).st_dev),
                           os.fstat(descriptor).st_ino) for descriptor in self.tokens.values()}
        self.physical = {}
        self.reservations = {}
        self.slots = {}
        self.slot_generations = {}
        self.generations = {}
        self.physical_generations = {}
        self.epoch = 0

    def complete(self, frame):
        epoch, command = frame["epoch"], frame["command"]
        require(type(epoch) is int and epoch == self.epoch + 1, "native-command-epoch")
        self.epoch = epoch
        request, result, events = frame["request"], frame["result"], frame["events"]
        require(request.get("seq") == epoch and request.get("cmd") == command
                and result.get("seq") == epoch and result.get("cmd") == command, "native-command-epoch")
        require(all(event["epoch"] == epoch for event in events), "native-command-epoch")
        slot = request.get("slot", "main")
        checkpoints = [sample for sample in frame["samples"] if sample["phase"] in (1, 2)]
        require(all(sample.get("command") == command for sample in checkpoints), "native-command-epoch")
        expected = []
        failure = None
        if command == "import":
            exception = result.get("exception")
            if exception is None:
                expected = [1, 2, 3]
            else:
                for operation, symbol in enumerate(SYMBOLS[:3], 1):
                    if exception == {"type": "RuntimeError", "message": symbol + " failed with code 790001"}:
                        failure = operation
                require(failure is not None and result.get("handle") is None, "native-acquisition-failure")
                expected = {1: [1], 2: [1, 2, 6], 3: [1, 2, 3, 4, 5, 6]}[failure]
        elif command in ("close", "destroy"):
            require(slot in self.slots, "native-slot")
            if self.generations[self.slot_generations[slot]]["state"] == "live":
                expected = [4, 5, 6]
        elif command in ("read", "write"):
            expected = [7] if command == "read" else [7, 7]
        elif command in ("read_slice", "write_slice"):
            expected = [7]
        require([event["op"] for event in events] == expected, "native-return-completeness",
                {"expected": expected, "events": events})
        acquired = None
        pending = None
        released = []
        if command == "import":
            require(slot not in self.slots, "native-generation-slot")
            self.generations[epoch] = {"slot": slot, "owner": request.get("owner"),
                                       "token": request.get("token", "a"), "state": "acquiring"}
        for index, event in enumerate(events):
            operation, rc = event["op"], event["rc"]
            expected_rc = 790001 if operation == failure else (1 if failure == 3 and operation == 4 else 0)
            require(rc == expected_rc, "native-return-code", event)
            address, size, physical = event["address"], event["size"], event["physical"]
            if operation == 1:
                token = self.tokens[request.get("token", "a")]
                require(event["token"] == token and event["flags"] == 3, "native-token-provenance")
                if rc == 0:
                    require(physical > 0 and physical not in self.physical, "native-physical-provenance")
                    self.physical[physical] = token
                    self.physical_generations[physical] = epoch
                    acquired = physical
                else:
                    require(physical == 0, "native-failed-output")
            elif operation == 2:
                require(size == self.size and event["offset"] == event["flags"] == physical == 0,
                        "native-reservation-provenance")
                if rc == 0:
                    require(acquired in self.physical and address > 0 and address not in self.reservations,
                            "native-reservation-provenance")
                    self.reservations[address] = {"size": size, "physical": acquired, "mapped": False,
                                                   "generation": epoch}
                    pending = address
                    self.join(checkpoints, 1, event, self.physical[acquired])
                else:
                    require(address == 0, "native-failed-output")
            elif operation == 3:
                require(address == pending and address in self.reservations and size == self.size
                        and physical == acquired and event["offset"] == event["flags"] == 0,
                        "native-map-provenance", event)
                if rc == 0:
                    self.reservations[address]["mapped"] = True
            elif operation == 4:
                target = pending if command == "import" else self.slots[slot][1]
                require(address == target and address in self.reservations, "native-unmap-provenance")
                reservation = self.reservations[address]
                generation = epoch if command == "import" else self.slot_generations[slot]
                require(reservation["generation"] == generation
                        and self.physical_generations[reservation["physical"]] == generation,
                        "native-generation-owner")
                require(reservation["mapped"] == (rc == 0), "native-unmap-result")
                if rc == 0:
                    reservation["mapped"] = False
            elif operation == 5:
                target = pending if command == "import" else self.slots[slot][1]
                require(address == target and address in self.reservations
                        and not self.reservations[address]["mapped"], "native-release-provenance")
                reservation = self.reservations.pop(address)
                self.join(checkpoints, 2, dict(event, size=reservation["size"]),
                          self.physical[reservation["physical"]])
                released.append((address, reservation["size"]))
            elif operation == 6:
                target = acquired if command == "import" else self.slots[slot][2]
                require(physical == target and physical in self.physical
                        and all(value["physical"] != physical for value in self.reservations.values()),
                        "native-free-provenance")
                generation = epoch if command == "import" else self.slot_generations[slot]
                require(self.physical_generations.pop(physical) == generation, "native-generation-owner")
                del self.physical[physical]
            elif operation == 7:
                require(slot in self.slots, "native-copy-provenance")
                identity = self.slots[slot]
                if command in ("read_slice", "write_slice"):
                    offset, count = request.get("offset"), request.get("count")
                    require(type(offset) is int and type(count) is int and 0 <= offset < self.size
                            and 0 < count <= self.size - offset, "native-copy-provenance")
                    wanted_kind = 1 if command == "write_slice" else 2
                    require(address == identity[1] + offset and size == count
                            and event["offset"] == count and event["flags"] == wanted_kind,
                            "native-copy-provenance")
                else:
                    wanted_kind = 1 if command == "write" and index == 0 else 2
                    require(address == identity[1] and size == self.size
                            and event["offset"] >= size and event["flags"] == wanted_kind,
                            "native-copy-provenance")
                require(identity[1] in self.reservations and self.reservations[identity[1]]["mapped"],
                        "native-copy-provenance")
                require(self.generations[self.slot_generations[slot]]["state"] == "live"
                        and self.reservations[identity[1]]["generation"] == self.slot_generations[slot],
                        "native-generation-owner")
        require(not checkpoints, "native-checkpoint-completeness")
        if command == "import" and failure is None:
            identity = result.get("identity")
            require(isinstance(identity, list) and len(identity) == 3
                    and all(type(value) is int and value > 0 for value in identity)
                    and identity == [result.get("handle"), pending, acquired], "native-driver-identity")
            require(all(value.get("identity", [None])[0] != identity[0]
                        for value in self.generations.values()), "native-generation-handle")
            self.slots[slot] = identity
            self.slot_generations[slot] = epoch
            self.generations[epoch].update(identity=list(identity), state="live")
        elif command == "import":
            self.generations[epoch]["state"] = "rolled_back"
        elif command in ("read", "write", "read_slice", "write_slice", "close", "destroy"):
            require(result.get("identity") == self.slots[slot], "native-driver-identity")
            if command in ("close", "destroy"):
                self.generations[self.slot_generations[slot]]["state"] = "closed" if command == "close" else "destroyed"
            if command == "destroy":
                del self.slots[slot]
                del self.slot_generations[slot]
        expected_maps = [(address, reservation["size"], self.identities[self.physical[reservation["physical"]]])
                         for address, reservation in self.reservations.items() if reservation["mapped"]]
        require(all(reservation["mapped"] for reservation in self.reservations.values()), "native-acquisition-incomplete")
        validate_maps(frame["maps"], expected_maps, released, set(self.identities.values()))
        require(set(self.physical) == {reservation["physical"] for reservation in self.reservations.values()},
                "native-acquisition-incomplete")
        return True

    def join(self, checkpoints, phase, event, token):
        require(bool(checkpoints), "native-checkpoint-completeness")
        sample = checkpoints.pop(0)
        require(sample["phase"] == phase and sample["command"] in ("import", "close", "destroy"),
                "native-checkpoint-order")
        require(sample["address"] == event["address"] and sample["size"] == event["size"]
                and sample["token"] == token, "native-reservation-provenance",
                {"checkpoint": {key: sample[key] for key in ("address", "size", "token")}, "native": event})
        if phase == 1:
            validate_reservation(sample["maps"], event["address"], event["size"])
        else:
            validate_maps(sample["maps"], sample["expected"], [(event["address"], event["size"])],
                          set(self.identities.values()))


class NativeWitness:
    def __init__(self, backings, recorder):
        self.backings = backings
        self.record = recorder
        self.model = AcquisitionModel(backings)
        self.frames = []
        self.sequence = 0
        self.buffer = b""
        self.events = []
        self.epoch = 0
        self.command = "ready"
        self.request = {}

    def begin(self, request):
        require(not self.events and not self.buffer, "native-command-boundary")
        self.epoch, self.command, self.request = request["seq"], request["cmd"], dict(request)

    def drain(self, descriptor, pid):
        while True:
            try:
                chunk = os.read(descriptor, 65536)
            except BlockingIOError:
                break
            require(bool(chunk), "peer-ack-missing", {"command": self.command, "channel": "native", "reason": "eof"})
            self.buffer += chunk
            require(len(self.buffer) <= PACKET.size * 128, "native-channel-bound")
            while len(self.buffer) >= PACKET.size:
                packet, self.buffer = self.buffer[:PACKET.size], self.buffer[PACKET.size:]
                event = decode(packet, pid, self.sequence + 1, self.epoch)
                self.sequence += 1
                self.events.append(event)
                require(len(self.events) <= 128, "native-channel-bound")
                self.record("abi-native-return", **event)

    def complete(self, pid, result, mapping, enforce):
        require(not self.buffer, "native-packet-size")
        if self.command == "ready":
            require(not self.events, "native-command-boundary")
            return
        frame = {"epoch": self.epoch, "command": self.command, "request": self.request,
                 "result": result, "events": self.events, "samples": list(mapping.samples), "maps": read_maps(pid)}
        self.frames.append(frame)
        self.events = []
        self.record("abi-command", **frame)
        if enforce:
            self.model.complete(frame)

    def validate_history(self):
        model = AcquisitionModel(self.backings)
        for frame in self.frames:
            model.complete(frame)
        require(not model.reservations and not model.physical and not model.slots, "native-final-resources")
        return True
