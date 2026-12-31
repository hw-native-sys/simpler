from __future__ import annotations

import ctypes
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from abi_witness import FIELDS, PACKET, SYMBOLS, tap_path
from protocol import HERE, digest, function, reject, require, stub_path, transition
from vma import read_maps, validate_maps

RANGE_ERROR = {"type": "IndexError", "message": "mapped-region byte access is out of range"}
SENTRY = "VMM_COPY_ENTRY_SENTRY_64b7560b1"


def sentry_path():
    return (HERE / ".build/libvmm_copy_sentry.so").resolve()


def expected_provenance():
    paths = {"sentry": sentry_path(), "tap": tap_path().resolve(), "delegate": stub_path("normal").resolve()}
    return {name: {"path": str(path), "sha256": digest(path.read_bytes())} for name, path in paths.items()}


def sentry_provenance():
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    expected = expected_provenance()
    library = ctypes.CDLL(None)
    dladdr = function(ctypes.CDLL("libdl.so.2"), "dladdr", [ctypes.c_void_p, ctypes.POINTER(DlInfo)], ctypes.c_int)
    delegated_copy = function(library, "vmm_copy_sentry_delegate", [], ctypes.c_void_p)()
    delegate = function(library, "vmm_tap_delegate", [ctypes.c_char_p], ctypes.c_void_p)
    addresses = [(ctypes.cast(library.aclrtMemcpy, ctypes.c_void_p), "sentry"), (delegated_copy, "tap")]
    addresses += [(ctypes.cast(getattr(library, name), ctypes.c_void_p), "tap")
                  for name in SYMBOLS if name != "aclrtMemcpy"]
    addresses += [(delegate(name.encode()), "delegate") for name in SYMBOLS]
    for address, origin in addresses:
        information = DlInfo()
        require(dladdr(address, ctypes.byref(information)) and information.filename
                and str(Path(os.fsdecode(information.filename)).resolve()) == expected[origin]["path"],
                "rejection-provenance", origin)
    return expected


def requests(size, basis):
    program = [("empty", 0, 0), ("beyond_end", size + 1, 1), ("excess_count", size - 1, 2)]
    if basis == "interleaved":
        program += [("at_end", size, 1), ("max_offset", 2**64 - 1, 1),
                    ("max_count", 1, 2**64 - 1)]
    require(basis in ("minimal", "interleaved"), "rejection-basis")
    return program


def decode(raw, pid):
    require(len(raw) % PACKET.size == 0, "rejection-trace-malformed")
    result = []
    for offset in range(0, len(raw), PACKET.size):
        event = dict(zip(FIELDS, PACKET.unpack(raw[offset:offset + PACKET.size])))
        require(event["magic"] == 0x564D4D544150 and event["version"] == 1 and event["pid"] == pid
                and event["seq"] == len(result) + 1 and 1 <= event["op"] <= 7
                and event["epoch"] > 0 and event["rc"] == 0, "rejection-trace-order", event)
        result.append(event)
    return result


def validate_rejection(frame, before, direction, offset, count):
    invocation = frame.get("invocation", {})
    require(invocation.get("completed") is True and invocation.get("callable") == "_host_vmm_copy_" + direction
            and invocation.get("native") == frame.get("native")
            and invocation.get("native", "").endswith(".so")
            and invocation.get("handle") == frame["identities"]["target"][0]
            and invocation.get("generation") == frame["identities"]["target"]
            and type(invocation.get("offset")) is int and invocation["offset"] == offset
            and type(invocation.get("count")) is int and invocation["count"] == count
            and type(invocation.get("pointer")) is int and invocation["pointer"] > 0
            and invocation.get("host_size") == 128 and invocation.get("host_offset") == 17,
            "rejection-native-call-missing")
    require(invocation.get("exception") == RANGE_ERROR, "rejection-native-range-exception", invocation.get("exception"))
    require(frame.get("armed") == before.get("armed") == 1 and type(frame.get("entries")) is int
            and frame["entries"] == before["entries"] and frame.get("events") == [], "rejection-copy-dispatched")
    require(invocation.get("host_after") == invocation.get("host_before") == before["request"]["host"],
            "rejection-host-frame")
    require(frame["snapshot"] == before["snapshot"] and frame["identities"] == before["identities"]
            and frame["fds"] == before["fds"] and frame["backing"] == before["backing"],
            "rejection-noninterference")
    require(set(frame["state"]) == {"target", "sibling"}
            and all(type(state.get("leases")) is int and state["leases"] == 0
                    and state.get("closing") is False and state.get("cleanup") == ""
                    for state in frame["state"].values()), "rejection-lease-unwind")


class RejectionPeer:
    def __init__(self, backings):
        self.backings = backings
        self.original = dict(os.environ)
        self.process = None
        self.stderr = self.trace = None
        self.buffer = b""
        self.transcript = []
        self.sequence = self.event_count = 0
        self.latest = None
        self.live = set()
        self.native = None

    def __enter__(self):
        from driver import environment_for, parent_clean
        parent_clean(self.original)
        try:
            self.trace, self.stderr = tempfile.TemporaryFile(), tempfile.TemporaryFile()
            environment = environment_for("normal", tapped=True)
            environment["LD_PRELOAD"] = str(sentry_path()) + ":" + environment["LD_PRELOAD"]
            arguments = [self.backings.descriptors, self.backings.size, self.trace.fileno()]
            self.process = subprocess.Popen([sys.executable, str(HERE / "rejection_child.py"), json.dumps(arguments)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                            env=environment, pass_fds=(*self.backings.descriptors.values(),
                                                                      self.trace.fileno()), bufsize=0)
            self.latest = self.receive("ready")
            self.native = self.latest["native"]
            require(self.latest["provenance"] == expected_provenance(), "rejection-provenance")
            require(self.latest["snapshot"]["resources"] == [0, 0, 0]
                    and self.latest["armed"] == 0 and self.latest["entries"] == 2, "rejection-warmup")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def receive(self, command):
        from driver import kernel_inventory
        deadline = time.monotonic() + 18
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                remaining = deadline - time.monotonic()
                require(remaining > 0 and selector.select(remaining), "rejection-ack-missing", command)
                chunk = os.read(self.process.stdout.fileno(), 65536)
                require(chunk and len(chunk) + len(self.buffer) < 1024 * 1024, "rejection-ack-missing", command)
                self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        result = json.loads(line)
        require(result.get("cmd") == command and type(result.get("seq")) is int
                and result["seq"] == self.sequence and result.get("pid") == self.process.pid, "rejection-ack-order")
        events = decode(os.pread(self.trace.fileno(), os.fstat(self.trace.fileno()).st_size, 0), self.process.pid)
        result["events"] = events[self.event_count:]
        self.event_count = len(events)
        require(all(event["epoch"] == self.sequence for event in result["events"]), "rejection-event-epoch")
        if command == "exit":
            result["native"] = self.native
            self.transcript.append(deepcopy(result))
            return result
        identities = {self.backings.identity(token) for token in self.backings.descriptors}
        result["fds"] = kernel_inventory(self.process.pid, identities)
        result["maps"] = read_maps(self.process.pid)
        result["backing"] = {token: os.pread(descriptor, self.backings.size + 1, 0).hex()
                             for token, descriptor in self.backings.descriptors.items()}
        result["native"] = self.native or result.get("native")
        self.transcript.append(deepcopy(result))
        return result

    def check_live(self):
        frame = self.latest
        expected, backings = [], set()
        for slot, token in (("target", "a"), ("sibling", "b")):
            device, inode = self.backings.identity(token)
            backing = (os.major(device), os.minor(device), inode)
            backings.add(backing)
            if slot in self.live:
                expected.append((frame["identities"][slot][1], self.backings.size, backing))
        validate_maps(frame["maps"], expected, [], backings)
        require(frame["snapshot"]["resources"] == [len(self.live)] * 3
                and set(frame["state"]) == self.live, "rejection-resource-state")
        require(all(type(state["leases"]) is int and state["leases"] == 0 and state["closing"] is False
                    and state["cleanup"] == "" for state in frame["state"].values()), "rejection-lease-unwind")

    def send(self, command, **extra):
        self.sequence += 1
        request = dict(seq=self.sequence, cmd=command, **extra)
        self.transcript.append({"request": request})
        self.process.stdin.write((json.dumps(request) + "\n").encode())
        self.process.stdin.flush()
        return request

    def ask(self, command, **extra):
        before = self.latest
        request = self.send(command, **extra)
        self.latest = self.receive(command)
        self.latest["request"] = request
        if command == "import":
            slot, token = extra["slot"], extra["token"]
            self.live.add(slot)
            handle, address, physical = self.latest["identities"][slot]
            require(all(type(value) is int and value > 0 for value in (handle, address, physical)), "rejection-identity")
            events = self.latest["events"]
            require([event["op"] for event in events] == [1, 2, 3]
                    and events[0]["token"] == self.backings.descriptors[token]
                    and events[0]["physical"] == events[2]["physical"] == physical
                    and events[1]["address"] == events[2]["address"] == address
                    and events[1]["size"] == events[2]["size"] == self.backings.size, "rejection-acquisition")
            transition(before["snapshot"], self.latest["snapshot"], ["import", "reserve", "map"],
                       resources=[len(self.live)] * 3)
        elif command == "close":
            slot = extra["slot"]
            self.live.remove(slot)
            handle, address, physical = self.latest["identities"][slot]
            events = self.latest["events"]
            require([event["op"] for event in events] == [4, 5, 6]
                    and events[0]["address"] == events[1]["address"] == address
                    and events[2]["physical"] == physical and self.latest["cleanup"] == "", "rejection-teardown")
            transition(before["snapshot"], self.latest["snapshot"], ["unmap", "release", "free"],
                       resources=[len(self.live)] * 3)
        else:
            require(self.latest["snapshot"] == before["snapshot"], "rejection-resource-transition")
        if command != "exit":
            self.check_live()
        return self.latest

    def call(self, slot, direction, offset, count, host):
        before = deepcopy(self.latest)
        before["request"] = {"host": host.hex()}
        frame = self.ask("call", slot=slot, direction=direction, offset=offset, count=count, host=host.hex())
        return before, frame

    def __exit__(self, *ignored):
        from driver import parent_clean, record
        try:
            if self.process is not None:
                try:
                    if self.process.poll() is None:
                        try:
                            self.ask("arm", value=0)
                            for slot in sorted(self.live):
                                self.ask("close", slot=slot)
                            self.ask("exit")
                            self.process.stdin.close()
                            require(self.process.wait(timeout=12) == 0 and not self.buffer
                                    and not self.process.stdout.read(), "rejection-child-exit")
                        finally:
                            if self.process.poll() is None:
                                self.process.terminate()
                                try:
                                    self.process.wait(timeout=8)
                                except subprocess.TimeoutExpired:
                                    self.process.kill()
                                    self.process.wait(timeout=8)
                    record("rejection-transcript", pid=self.process.pid, returncode=self.process.returncode,
                           transcript=self.transcript,
                           stderr=os.pread(self.stderr.fileno(), os.fstat(self.stderr.fileno()).st_size, 0).decode(errors="replace"))
                finally:
                    self.process.stdin.close()
                    self.process.stdout.close()
        finally:
            if self.trace is not None:
                self.trace.close()
            if self.stderr is not None:
                self.stderr.close()
            parent_clean(self.original)


def host_bytes(salt=0):
    return bytes((index * 37 + salt) % 256 for index in range(128))


def recovery(peer, expected, salt):
    from driver import record
    peer.ask("arm", value=0)
    for slot, token in (("target", "a"), ("sibling", "b")):
        offset, count = peer.backings.size - 31, 31
        host = host_bytes(salt + (11 if slot == "sibling" else 0))
        for direction in ("to", "from"):
            before, frame = peer.call(slot, direction, offset, count, host)
            invocation, events = frame["invocation"], frame["events"]
            require(invocation["completed"] is True and invocation["exception"] is None, "rejection-recovery-exception")
            require(frame["entries"] == before["entries"] + 1 and len(events) == 1
                    and events[0]["op"] == 7 and events[0]["address"] == frame["identities"][slot][1] + offset
                    and events[0]["size"] == events[0]["offset"] == count
                    and events[0]["flags"] == (1 if direction == "to" else 2), "rejection-recovery-dispatch")
            wanted_host = bytearray(host)
            if direction == "to":
                expected[token][offset:offset + count] = host[17:17 + count]
            else:
                wanted_host[17:17 + count] = expected[token][offset:offset + count]
            require(bytes.fromhex(invocation["host_after"]) == wanted_host, "rejection-recovery-host")
            require(all(bytes.fromhex(frame["backing"][name]) == payload for name, payload in expected.items()),
                    "rejection-recovery-backing")
    record("rejection-same-owner-recovery", identities=peer.latest["identities"], state=peer.latest["state"],
           frame=peer.latest)
    peer.ask("arm", value=1)


def trial(basis="interleaved", legal_as_rejected=False):
    from driver import Backings, record
    observations = []
    with Backings() as backings, RejectionPeer(backings) as peer:
        baseline = deepcopy(peer.latest)
        expected = {token: bytearray(payload) for token, payload in backings.payloads.items()}
        peer.ask("import", slot="target", token="a")
        peer.ask("import", slot="sibling", token="b")
        require(all(left != right for left, right in zip(peer.latest["identities"]["target"],
                                                        peer.latest["identities"]["sibling"])), "rejection-identity")
        acquired = deepcopy(peer.latest)
        for token in ("a", "b"):
            identity = backings.identity(token)
            owned = lambda frame: {name for name, value in frame["fds"].items()
                                   if (value["dev"], value["ino"]) == identity}
            require(owned(baseline) < owned(acquired) and len(owned(acquired) - owned(baseline)) == 1,
                    "rejection-fd-acquisition")
        peer.ask("arm", value=0 if legal_as_rejected else 1)
        for direction in ("to", "from"):
            for index, (label, offset, count) in enumerate(requests(backings.size, basis)):
                if legal_as_rejected:
                    offset, count = backings.size - 31, 31
                before, frame = peer.call("target", direction, offset, count, host_bytes(index))
                validate_rejection(frame, before, direction, offset, count)
                observations.append(dict(frame=deepcopy(frame), before=before, direction=direction,
                                         offset=offset, count=count, predicate=label, basis=basis))
                record("rejection-native-complete", **observations[-1])
                if basis == "interleaved":
                    recovery(peer, expected, index + (71 if direction == "from" else 13))
            if basis == "minimal":
                recovery(peer, expected, 53)
        peer.ask("arm", value=0)
        for slot in (("target", "sibling") if basis == "minimal" else ("sibling", "target")):
            peer.ask("close", slot=slot)
        require(peer.latest["fds"] == {name: dict(value, sha256=digest(expected[token]))
                for name, value in baseline["fds"].items()
                for token in expected if (value["dev"], value["ino"]) == backings.identity(token)},
                "rejection-fd-cleanup")
        identities = {(os.major(backings.identity(token)[0]), os.minor(backings.identity(token)[0]),
                       backings.identity(token)[1]) for token in ("a", "b")}
        validate_maps(peer.latest["maps"], [], [(identity[1], backings.size)
                      for identity in acquired["identities"].values()], identities)
        require(all(bytes.fromhex(peer.latest["backing"][name]) == payload for name, payload in expected.items()),
                "rejection-final-backing")
        record("rejection-cleanup-complete", basis=basis, final=peer.latest)
    return observations


def sentry_control(direction):
    from driver import Backings, record
    with Backings() as backings, RejectionPeer(backings) as peer:
        peer.ask("import", slot="target", token="a")
        peer.ask("import", slot="sibling", token="b")
        peer.ask("arm", value=1)
        before = deepcopy(peer.latest)
        peer.send("call", slot="target", direction=direction, offset=backings.size - 31, count=31,
                  host=host_bytes().hex())
        require(peer.process.wait(timeout=12) == -signal.SIGABRT, "rejection-sentry-signal")
        stderr = os.pread(peer.stderr.fileno(), os.fstat(peer.stderr.fileno()).st_size, 0).decode(errors="replace")
        expected = (SENTRY + " pid=" + str(peer.process.pid) + " entries=" + str(before["entries"] + 1)
                    + " kind=" + ("1" if direction == "to" else "2") + " capacity=31 count=31")
        require(stderr.splitlines() == [expected] and not peer.buffer and not peer.process.stdout.read(),
                "rejection-sentry-cause", stderr)
        require(all(os.pread(backings.descriptors[token], backings.size, 0) == backings.payloads[token]
                    for token in backings.descriptors), "rejection-sentry-pretransfer")
        record("rejection-sentry-control", direction=direction, pid=peer.process.pid, stderr=stderr,
               returncode=peer.process.returncode, ready=peer.transcript[0], before=before)


def self_tests(observation):
    frame, before = observation["frame"], observation["before"]
    direction, offset, count = (observation[name] for name in ("direction", "offset", "count"))
    validate_rejection(frame, before, direction, offset, count)
    defects = (("completed", False, "rejection-native-call-missing"),
               ("exception", None, "rejection-native-range-exception"),
               ("exception", {"type": "ValueError", "message": RANGE_ERROR["message"]}, "rejection-native-range-exception"),
               ("callable", "wrong", "rejection-native-call-missing"),
               ("host_after", "00", "rejection-host-frame"))
    for field, value, code in defects:
        altered = deepcopy(frame)
        altered["invocation"][field] = value
        reject(lambda: validate_rejection(altered, before, direction, offset, count), code)
    for field, value, code in (("events", [{"op": 7}], "rejection-copy-dispatched"),
                                ("entries", frame["entries"] + 1, "rejection-copy-dispatched"),
                                ("armed", 0, "rejection-copy-dispatched"),
                                ("fds", {}, "rejection-noninterference"),
                                ("backing", {}, "rejection-noninterference")):
        altered = deepcopy(frame)
        altered[field] = value
        reject(lambda: validate_rejection(altered, before, direction, offset, count), code)
    altered = deepcopy(frame)
    altered["state"]["target"]["leases"] = 1
    reject(lambda: validate_rejection(altered, before, direction, offset, count), "rejection-lease-unwind")
    altered = deepcopy(frame)
    altered.pop("invocation")
    reject(lambda: validate_rejection(altered, before, direction, offset, count), "rejection-native-call-missing")


def run():
    from driver import record
    for direction in ("to", "from"):
        sentry_control(direction)
    for basis in ("minimal", "interleaved"):
        observations = trial(basis)
        self_tests(observations[0])
    reject(lambda: trial("minimal", legal_as_rejected=True), "rejection-native-range-exception")
    record("rejection-matrix-complete", bases=["minimal", "interleaved"], directions=["to", "from"],
           native_rejection=True, same_owner_recovery=True, sentry_controls=True, assertion_tests=True)
