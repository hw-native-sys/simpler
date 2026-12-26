from __future__ import annotations

import contextlib
import ctypes
import json
import os
import selectors
import struct
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

from protocol import HERE, digest, function, reject, require, stub_path
from vma import read_maps, validate_maps

PACKET = struct.Struct("=16Q")
FIELDS = ("magic", "version", "pid", "seq", "epoch", "operation", "thread", "op", "rc",
          "address", "size", "physical", "token", "host", "kind", "capacity")
SYMBOLS = ("aclrtMemImportFromShareableHandle", "aclrtReserveMemAddress", "aclrtMapMem",
           "aclrtUnmapMem", "aclrtReleaseMemAddress", "aclrtFreePhysical", "aclrtMemcpy")


def gate_path():
    return (HERE / ".build/libvmm_temporal_gate.so").resolve()


def expected_provenance():
    return {"gate": str(gate_path()), "gate_sha256": digest(gate_path().read_bytes()),
            "delegate": str(stub_path("normal").resolve()),
            "delegate_sha256": digest(stub_path("normal").read_bytes()), "symbols": list(SYMBOLS)}


def gate_provenance():
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    expected = expected_provenance()
    library = ctypes.CDLL(None)
    dladdr = function(ctypes.CDLL("libdl.so.2"), "dladdr", [ctypes.c_void_p, ctypes.POINTER(DlInfo)], ctypes.c_int)
    delegate = function(library, "vmm_temporal_delegate", [ctypes.c_char_p], ctypes.c_void_p)
    for name in SYMBOLS:
        for address, key in ((ctypes.cast(getattr(library, name), ctypes.c_void_p), "gate"),
                             (delegate(name.encode()), "delegate")):
            information = DlInfo()
            require(dladdr(address, ctypes.byref(information)) and information.filename
                    and str(Path(os.fsdecode(information.filename)).resolve()) == expected[key],
                    "temporal-provenance", name)
    return expected


def decode(data, pid):
    require(len(data) % PACKET.size == 0, "temporal-trace-malformed")
    events = []
    for offset in range(0, len(data), PACKET.size):
        event = dict(zip(FIELDS, PACKET.unpack(data[offset:offset + PACKET.size])))
        require(event["magic"] == 0x564D4D54494D45 and event["version"] == event["epoch"] == 1
                and event["pid"] == pid and event["seq"] == len(events) + 1 and event["thread"] > 0
                and 1 <= event["op"] <= 10, "temporal-trace-order", event)
        event["rc"] = ctypes.c_int64(event["rc"]).value
        events.append(event)
    return events


def owned_fds(inventory, identity):
    return {name for name, value in inventory.items() if (value["dev"], value["ino"]) == tuple(identity)}


def validate_retention(observation):
    ready, parked = observation["ready"], observation.get("parked")
    require(parked is not None and type(parked.get("state")) is int and parked["state"] == 1,
            "temporal-entry-missing")
    require(parked.get("closing") is True and type(parked.get("leases")) is int
            and parked["leases"] == 1, "temporal-closing-missing")
    require(set(parked.get("results", {})) == {"copy", "close"}
            and all(result.get("error") is None for result in parked["results"].values()), "temporal-thread-error")
    require(all(result.get("done") is False for result in parked["results"].values()),
            "temporal-premature-completion")
    require(parked.get("identities") == ready["identities"], "temporal-identity")
    require(parked.get("admission") == {"type": "RuntimeError",
            "message": "mapped-region handle is closed or unknown"}, "temporal-admission")
    require(parked["snapshot"]["resources"] == [2, 2, 2]
            and parked["snapshot"]["attempts"] == ready["snapshot"]["attempts"]
            and parked["snapshot"]["successes"] == ready["snapshot"]["successes"]
            and parked["snapshot"]["errors"] == ready["snapshot"]["errors"], "temporal-early-teardown")
    require(not any(event["op"] in (4, 5, 6, 9, 10) for event in observation["parked_events"]),
            "temporal-early-teardown")
    require([event["op"] for event in observation["parked_events"] if event["operation"] == 100] == [8],
            "temporal-entry-missing")
    require([event["op"] for event in observation["parked_events"] if event["operation"] == 300] == [7, 7],
            "temporal-sibling-progress")
    for token in ("a", "b"):
        identity = observation["backing_identities"][token]
        before = owned_fds(observation["baseline_fds"], identity)
        acquired = owned_fds(observation["ready_fds"], identity)
        parked_fds = owned_fds(observation["parked_fds"], identity)
        require(before < acquired and len(acquired - before) == 1 and acquired == parked_fds,
                "temporal-fd-retention")
    validate_live_maps(observation, observation["parked_maps"])
    target_seed = bytes.fromhex(observation["seed_a"])
    sibling_seed = bytes.fromhex(observation["seed_b"])
    payload = bytes.fromhex(ready["payload"])
    offset, count = ready["offset"], ready["count"]
    expected_backing = bytearray(target_seed)
    expected_host = bytearray(bytes.fromhex(ready["host_before"]))
    if observation["phase"] == "post":
        if observation["direction"] == "to":
            expected_backing[offset:offset + count] = payload
        else:
            expected_host[23:23 + count] = target_seed[offset:offset + count]
    require(bytes.fromhex(observation["parked_backing"]) == expected_backing,
            "temporal-parked-backing")
    require(bytes.fromhex(parked["host_parked"]) == expected_host, "temporal-parked-host")
    expected_sibling = bytes(value ^ 0xA3 for value in sibling_seed)
    require(bytes.fromhex(parked["sibling"]) == bytes.fromhex(observation["parked_sibling"])
            == expected_sibling, "temporal-sibling-progress")


def validate_live_maps(observation, maps):
    expected, identities = [], set()
    for token, slot in (("a", "target"), ("b", "sibling")):
        device, inode = observation["backing_identities"][token]
        identity = (os.major(device), os.minor(device), inode)
        identities.add(identity)
        expected.append((observation["ready"]["identities"][slot][1], observation["size"], identity))
    validate_maps(maps, expected, [], identities)


def validate_completion(observation, gated=True):
    ready, complete, events = observation["ready"], observation["complete"], observation["events"]
    require(complete.get("joined") is True and set(complete.get("results", {})) == {"copy", "close"}
            and all(result.get("done") is True and result.get("error") is None
                    for result in complete["results"].values()), "temporal-thread-error")
    require(complete["cleanup"] == {"target": "", "sibling": ""}
            and complete["snapshot"]["resources"] == [0, 0, 0]
            and complete["snapshot"]["errors"] == observation["baseline"]["snapshot"]["errors"]
            and complete["identities"] == ready["identities"], "temporal-cleanup")
    require(all(event["rc"] == 0 for event in events), "temporal-native-result")
    for slot, token, tag, close_tag in (("target", "a", 10, 200), ("sibling", "b", 20, 400)):
        handle, address, physical = ready["identities"][slot]
        require(all(type(value) is int and value > 0 for value in (handle, address, physical)), "temporal-identity")
        acquired = [event for event in events if event["operation"] == tag]
        require([event["op"] for event in acquired] == [1, 2, 3], "temporal-acquisition")
        require(acquired[0]["token"] == observation["tokens"][token]
                and acquired[0]["physical"] == acquired[2]["physical"] == physical
                and acquired[1]["address"] == acquired[2]["address"] == address
                and acquired[1]["size"] == acquired[2]["size"] == observation["size"], "temporal-identity")
        closed = [event for event in events if event["operation"] == close_tag]
        require([event["op"] for event in closed] == [10, 4, 5, 6]
                and all(event["address"] == address for event in closed[:3])
                and closed[3]["physical"] == physical, "temporal-teardown")
        baseline_fds = owned_fds(observation["baseline_fds"], observation["backing_identities"][token])
        require(owned_fds(observation["complete_fds"], observation["backing_identities"][token]) == baseline_fds,
                "temporal-fd-cleanup")
    require(all(left != right for left, right in zip(ready["identities"]["target"], ready["identities"]["sibling"])),
            "temporal-identity")
    require(not any(event["operation"] in (201, 202) for event in events), "temporal-repeat-cleanup")
    require(set(event["operation"] for event in events) == ({10, 20, 100, 200, 300, 400} if gated
            else {10, 20, 100, 200, 400}), "temporal-operation")
    target = [event for event in events if event["operation"] == 100]
    require([event["op"] for event in target] == ([8, 9, 7] if gated else [7]), "temporal-release-missing")
    require(len({event["thread"] for event in target}) == 1, "temporal-thread-identity")
    for event in target:
        require(event["address"] == ready["identities"]["target"][1] + ready["offset"]
                and event["size"] == event["capacity"] == ready["count"]
                and event["host"] == ready["host_pointer"]
                and event["kind"] == (1 if observation["direction"] == "to" else 2), "temporal-copy-identity")
    unmap = next(event for event in events if event["operation"] == 200)
    require(target[-1]["seq"] < unmap["seq"], "temporal-early-teardown")
    if gated:
        require(observation.get("gate_ack") == "E" and observation.get("release_ack") == "R"
                and complete["state"] == 2, "temporal-release-missing")
        require(target[0]["seq"] < target[1]["seq"] < target[2]["seq"], "temporal-release-missing")
        require(target[0]["thread"] != unmap["thread"], "temporal-thread-identity")
        siblings = [event for event in events if event["operation"] == 300]
        require([event["op"] for event in siblings] == [7, 7]
                and [event["kind"] for event in siblings] == [1, 2]
                and all(target[0]["seq"] < event["seq"] < target[1]["seq"]
                        and event["address"] == ready["identities"]["sibling"][1]
                        and event["size"] == observation["size"] for event in siblings), "temporal-sibling-progress")
    seed = bytes.fromhex(observation["seed_a"])
    expected_backing, expected_host = bytearray(seed), bytearray(bytes.fromhex(ready["host_before"]))
    offset, count = ready["offset"], ready["count"]
    if observation["direction"] == "to":
        expected_backing[offset:offset + count] = bytes.fromhex(ready["payload"])
    else:
        expected_host[23:23 + count] = seed[offset:offset + count]
    require(bytes.fromhex(observation["final_backing"]) == expected_backing, "temporal-final-bytes")
    require(bytes.fromhex(complete["host_after"]) == expected_host, "temporal-host-frame")
    identities = {(os.major(device), os.minor(device), inode)
                  for device, inode in observation["backing_identities"].values()}
    validate_maps(observation["complete_maps"], [],
                  [(identity[1], observation["size"]) for identity in ready["identities"].values()], identities)


def validate_temporal(observation):
    validate_retention(observation)
    validate_completion(observation)


def trial(phase="pre", direction="to"):
    from driver import Backings, environment_for, kernel_inventory, parent_clean, record

    require(phase in ("pre", "post", "disabled", "bypass") and direction in ("to", "from"), "temporal-request")
    original = dict(os.environ)
    parent_clean(original)
    observation = dict(phase=phase, direction=direction)
    transcript = []
    with Backings() as backings, contextlib.ExitStack() as cleanup:
        cleanup.callback(parent_clean, original)
        trace = cleanup.enter_context(tempfile.TemporaryFile())
        stderr = cleanup.enter_context(tempfile.TemporaryFile())
        acknowledgement_read, acknowledgement_write = os.pipe()
        cleanup.callback(os.close, acknowledgement_read)
        cleanup.callback(os.close, acknowledgement_write)
        release_read, release_write = os.pipe()
        cleanup.callback(os.close, release_read)
        cleanup.callback(os.close, release_write)
        environment = environment_for("normal")
        environment["LD_PRELOAD"] = str(gate_path()) + ":" + environment["LD_PRELOAD"]
        arguments = [backings.descriptors, backings.size, direction, phase, trace.fileno(),
                     acknowledgement_write, release_read]
        process = subprocess.Popen([sys.executable, str(HERE / "temporal_child.py"), json.dumps(arguments)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=environment,
                                   pass_fds=(*backings.descriptors.values(), trace.fileno(), acknowledgement_write,
                                             release_read), bufsize=0)

        def teardown():
            try:
                if process.poll() is None:
                    try:
                        os.write(release_write, b"R")
                    except OSError:
                        pass
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=8)
            finally:
                process.stdin.close()
                process.stdout.close()
                record("temporal-transcript", phase=phase, direction=direction, pid=process.pid,
                       returncode=process.returncode, transcript=transcript, observation=observation,
                       stderr=os.pread(stderr.fileno(), os.fstat(stderr.fileno()).st_size, 0).decode(errors="replace"))

        cleanup.callback(teardown)
        buffer = b""

        def receive(expected):
            nonlocal buffer
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while b"\n" not in buffer:
                    require(selector.select(18), "temporal-phase-missing", expected)
                    chunk = os.read(process.stdout.fileno(), 65536)
                    require(chunk and len(buffer) + len(chunk) < 1024 * 1024, "temporal-phase-missing", expected)
                    buffer += chunk
            line, buffer = buffer.split(b"\n", 1)
            try:
                result = json.loads(line)
            except (ValueError, UnicodeError):
                require(False, "temporal-phase-malformed")
            transcript.append(result)
            require(result.get("phase") == expected and result.get("pid") == process.pid,
                    "temporal-phase-order", result)
            return result

        def send(message):
            process.stdin.write((message + "\n").encode())
            process.stdin.flush()

        def gate_ack(expected):
            with selectors.DefaultSelector() as selector:
                selector.register(acknowledgement_read, selectors.EVENT_READ)
                require(selector.select(18), "temporal-release-missing" if expected == "R" else "temporal-entry-missing")
                actual = os.read(acknowledgement_read, 1).decode()
                require(actual == expected, "temporal-gate-ack")
                return actual

        def events():
            return decode(os.pread(trace.fileno(), os.fstat(trace.fileno()).st_size, 0), process.pid)

        def inventory():
            return kernel_inventory(process.pid, {backings.identity(token) for token in backings.descriptors})

        observation.update(size=backings.size, tokens=dict(backings.descriptors),
                           backing_identities={token: backings.identity(token) for token in ("a", "b")},
                           seed_a=backings.payloads["a"].hex(), seed_b=backings.payloads["b"].hex())
        observation["baseline"] = receive("baseline")
        require(observation["baseline"]["provenance"] == expected_provenance(), "temporal-provenance")
        observation["baseline_fds"] = inventory()
        send("import")
        observation["ready"] = receive("ready")
        observation["ready_fds"], observation["ready_maps"] = inventory(), read_maps(process.pid)
        validate_live_maps(observation, observation["ready_maps"])
        send("start")
        if phase in ("pre", "post"):
            observation["gate_ack"] = gate_ack("E")
            observation["parked"] = receive("parked")
            observation["parked_events"] = events()
            observation["parked_fds"], observation["parked_maps"] = inventory(), read_maps(process.pid)
            observation["parked_backing"] = os.pread(backings.descriptors["a"], backings.size, 0).hex()
            observation["parked_sibling"] = os.pread(backings.descriptors["b"], backings.size, 0).hex()
            validate_retention(observation)
            os.write(release_write, b"R")
            observation["release_ack"] = gate_ack("R")
            send("released")
        observation["complete"] = receive("complete")
        observation["events"] = events()
        observation["complete_fds"], observation["complete_maps"] = inventory(), read_maps(process.pid)
        observation["final_backing"] = os.pread(backings.descriptors["a"], backings.size, 0).hex()
        backings.external("sentinel", backings.payloads["sentinel"])
        validate_completion(observation, gated=phase in ("pre", "post"))
        send("exit")
        process.stdin.close()
        require(process.wait(timeout=12) == 0 and not buffer and not process.stdout.read(), "temporal-child-exit")
        record("temporal-native-complete", phase=phase, direction=direction, observation=observation)
    if phase == "bypass":
        validate_temporal(observation)
    return observation


def clean_trials():
    for direction in ("to", "from"):
        trial("disabled", direction)
        for phase in ("pre", "post"):
            trial(phase, direction)


def negative_trials():
    for direction in ("to", "from"):
        reject(lambda: trial("bypass", direction), "temporal-entry-missing")


def self_tests(observation):
    validate_temporal(observation)
    tests = []
    missing_entry = deepcopy(observation)
    missing_entry.pop("parked")
    tests.append((missing_entry, "temporal-entry-missing"))
    for field, value, code in (("closing", False, "temporal-closing-missing"),
                               ("leases", 0, "temporal-closing-missing")):
        altered = deepcopy(observation)
        altered["parked"][field] = value
        tests.append((altered, code))
    altered = deepcopy(observation)
    altered["parked"]["results"]["close"]["done"] = True
    tests.append((altered, "temporal-premature-completion"))
    altered = deepcopy(observation)
    altered["parked"]["identities"]["target"][1] += 4096
    tests.append((altered, "temporal-identity"))
    altered = deepcopy(observation)
    altered["parked"]["results"]["copy"]["error"] = {"message": "lost error"}
    tests.append((altered, "temporal-thread-error"))
    altered = deepcopy(observation)
    altered["parked"]["snapshot"]["resources"] = [1, 1, 1]
    tests.append((altered, "temporal-early-teardown"))
    altered = deepcopy(observation)
    altered["release_ack"] = None
    tests.append((altered, "temporal-release-missing"))
    altered = deepcopy(observation)
    altered["complete"]["results"]["copy"]["error"] = {"message": "worker failed"}
    tests.append((altered, "temporal-thread-error"))
    altered = deepcopy(observation)
    altered["parked"]["leases"] = True
    tests.append((altered, "temporal-closing-missing"))
    altered = deepcopy(observation)
    altered["parked_events"] = [event for event in altered["parked_events"] if event["op"] != 8]
    tests.append((altered, "temporal-entry-missing"))
    altered = deepcopy(observation)
    altered["parked_events"].append(next(event for event in altered["events"] if event["op"] == 10))
    tests.append((altered, "temporal-early-teardown"))
    altered = deepcopy(observation)
    altered["parked_fds"] = deepcopy(altered["baseline_fds"])
    tests.append((altered, "temporal-fd-retention"))
    altered = deepcopy(observation)
    altered["parked_maps"] = altered["parked_maps"].replace("rw-s", "rw-p")
    tests.append((altered, "mapping-coverage"))
    altered = deepcopy(observation)
    altered["parked"]["admission"] = None
    tests.append((altered, "temporal-admission"))
    altered = deepcopy(observation)
    altered["complete"]["joined"] = False
    tests.append((altered, "temporal-thread-error"))
    altered = deepcopy(observation)
    next(event for event in altered["events"] if event["op"] == 7 and event["operation"] == 100)["host"] += 1
    tests.append((altered, "temporal-copy-identity"))
    altered = deepcopy(observation)
    altered["complete"]["host_after"] = "00" + altered["complete"]["host_after"][2:]
    tests.append((altered, "temporal-host-frame"))
    for altered, code in tests:
        reject(lambda: validate_temporal(altered), code)
    raw = b"".join(PACKET.pack(*(event[field] for field in FIELDS)) for event in observation["events"])
    decode(raw, observation["baseline"]["pid"])
    reject(lambda: decode(raw[:-1], observation["baseline"]["pid"]), "temporal-trace-malformed")
    reject(lambda: decode(raw + raw[:PACKET.size], observation["baseline"]["pid"]), "temporal-trace-order")
