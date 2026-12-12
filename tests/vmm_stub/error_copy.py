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
import time
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

from protocol import HERE, OPERATIONS, digest, function, reject, require, stub_path, transition
from temporal_copy import owned_fds, validate_live_maps
from vma import read_maps, validate_maps

PACKET = struct.Struct("=20Q")
FIELDS = ("magic", "version", "pid", "seq", "epoch", "operation", "thread", "op", "rc",
          "address", "size", "physical", "token", "host", "kind", "capacity", "delegated",
          "delegate_result", "configured", "generation")
SYMBOLS = ("aclrtMemImportFromShareableHandle", "aclrtReserveMemAddress", "aclrtMapMem",
           "aclrtUnmapMem", "aclrtReleaseMemAddress", "aclrtFreePhysical", "aclrtMemcpy")


class TrialIntent(NamedTuple):
    direction: str
    park: bool
    cut_transfer: bool
    final_transfer: bool
    fault_events: int
    exposed_status: int
    require_fault: bool
    require_exception: bool
    recovery_delegate: bool


def trial_intent(direction, effect, schedule, control, omit_read=False):
    require(direction in ("to", "from") and effect in ("before", "after")
            and schedule in ("open", "closing") and control in ("fault", "clean", "mask", "miss")
            and not (control == "miss" and schedule == "closing")
            and not (omit_read and (control != "fault" or schedule != "open")), "copy-error-request")
    return TrialIntent(direction, schedule == "closing", effect == "after",
                       control in ("clean", "miss") or effect == "after",
                       int(control in ("fault", "mask")), 731 if control == "fault" else 0,
                       control != "clean", control != "clean", not omit_read)


def gate_path():
    return (HERE / ".build/libvmm_error_gate.so").resolve()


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
    delegate = function(library, "vmm_error_delegate", [ctypes.c_char_p], ctypes.c_void_p)
    for name in SYMBOLS:
        for address, origin in ((ctypes.cast(getattr(library, name), ctypes.c_void_p), "gate"),
                                (delegate(name.encode()), "delegate")):
            information = DlInfo()
            require(dladdr(address, ctypes.byref(information)) and information.filename
                    and str(Path(os.fsdecode(information.filename)).resolve()) == expected[origin],
                    "copy-error-provenance", name)
    return expected


def decode(data, pid):
    require(len(data) % PACKET.size == 0, "copy-error-trace-malformed")
    events = []
    for offset in range(0, len(data), PACKET.size):
        event = dict(zip(FIELDS, PACKET.unpack(data[offset:offset + PACKET.size])))
        require(event["magic"] == 0x564D4D455252 and event["version"] == event["epoch"] == 1
                and event["pid"] == pid and event["seq"] == len(events) + 1 and event["thread"] > 0
                and 1 <= event["op"] <= 12, "copy-error-trace-order", event)
        for field in ("rc", "delegate_result"):
            event[field] = ctypes.c_int64(event[field]).value
        events.append(event)
    return events


def expected_error(direction):
    return {"type": "RuntimeError", "message": "aclrtMemcpy "
            + ("H2D" if direction == "to" else "D2H") + " failed with code 731"}


def expected_effect(observation, intent, parked=False):
    ready = observation["ready"]
    seed = bytes.fromhex(observation["seed_a"])
    require(ready["offset"] == observation["size"] // 2 - 7 and ready["count"] == 31,
            "copy-error-input-reference")
    payload = bytes(value ^ 0x59 for value in seed[ready["offset"]:ready["offset"] + ready["count"]])
    guard = bytes([0xB7]) * 23
    expected_host = guard + (payload if intent.direction == "to" else bytes([0x6D]) * 31) + guard
    require(bytes.fromhex(ready["payload"]) == payload
            and bytes.fromhex(ready["host_before"]) == expected_host, "copy-error-input-reference")
    backing, host = bytearray(seed), bytearray(expected_host)
    if intent.cut_transfer if parked else intent.final_transfer:
        offset, count = ready["offset"], ready["count"]
        if intent.direction == "to":
            backing[offset:offset + count] = payload
        else:
            host[23:23 + count] = backing[offset:offset + count]
    return backing, host


def check_state(frame, closing=False):
    require(set(frame.get("state", {})) == {"target", "sibling"}, "copy-error-owner-state")
    for slot, state in frame["state"].items():
        require(type(state.get("leases")) is int and state["leases"] == int(closing and slot == "target")
                and state.get("closing") is (closing and slot == "target") and state.get("cleanup") == "",
                "copy-error-lease-unwind")


def check_live(observation, prefix):
    ready, frame = observation["ready"], observation[prefix]
    require(frame["identities"] == ready["identities"] and frame["snapshot"] == ready["snapshot"],
            "copy-error-live-resources")
    for token in ("a", "b"):
        identity = observation["backing_identities"][token]
        baseline = owned_fds(observation["baseline_fds"], identity)
        acquired = owned_fds(observation["ready_fds"], identity)
        require(baseline < acquired and len(acquired - baseline) == 1
                and acquired == owned_fds(observation[prefix + "_fds"], identity), "copy-error-fd-retention")
    validate_live_maps(observation, observation[prefix + "_maps"])


def check_effect(observation, intent, prefix):
    backing, host = expected_effect(observation, intent, parked=prefix == "parked")
    frame = observation[prefix]
    host_field = "host_parked" if prefix == "parked" else "host_after"
    require(bytes.fromhex(observation[prefix + "_backing"]) == backing, "copy-error-backing-effect")
    require(bytes.fromhex(frame[host_field]) == host, "copy-error-host-effect")
    sibling = bytes.fromhex(observation["seed_b"])
    if intent.park:
        sibling = bytes(value ^ 0xA3 for value in sibling)
    require(bytes.fromhex(observation[prefix + "_sibling"]) == sibling, "copy-error-sibling-isolation")


def check_identity(event, ready, direction):
    require(event["address"] == ready["identities"]["target"][1] + ready["offset"]
            and event["size"] == event["capacity"] == ready["count"]
            and event["host"] == ready["host_pointer"]
            and event["kind"] == (1 if direction == "to" else 2)
            and event["generation"] == ready["identities"]["target"][0], "copy-error-operation-identity")


def validate_fault(observation):
    target = [event for event in observation["events"] if event["operation"] == 100]
    require(observation["complete"]["hits"] == 1 and [event["op"] for event in target].count(11) == 1,
            "copy-error-fault-unreached")


def validate_exception(observation, intent):
    error = observation["complete"]["results"]["copy"].get("error")
    require(error == (expected_error(intent.direction) if intent.require_exception else None),
            "copy-error-expected-exception")


def validate_retention(observation, intent):
    ready, parked = observation["ready"], observation.get("parked")
    require(parked is not None and parked.get("gate_state") == 1, "copy-error-entry-missing")
    check_state(parked, closing=True)
    check_live(observation, "parked")
    require(parked.get("hits") == intent.fault_events and set(parked["results"]) == {"copy", "close"}
            and all(result.get("done") is False and result.get("error") is None
                    for result in parked["results"].values()), "copy-error-premature-completion")
    require(parked.get("admission") == {"type": "RuntimeError", "message":
            "mapped-region handle is closed or unknown"}, "copy-error-admission")
    events = observation["parked_events"]
    require(not any(event["op"] in (4, 5, 6, 9, 10) for event in events), "copy-error-early-teardown")
    target = [event for event in events if event["operation"] == 100]
    require([event["op"] for event in target] == [12] + [11] * intent.fault_events + [8],
            "copy-error-entry-missing")
    for event in target:
        check_identity(event, ready, intent.direction)
    siblings = [event for event in events if event["operation"] == 300]
    require([event["op"] for event in siblings] == [12, 7, 12, 7]
            and [event["kind"] for event in siblings] == [1, 1, 2, 2]
            and all(event["seq"] > target[-1]["seq"]
                    and event["generation"] == ready["identities"]["sibling"][0]
                    and event["address"] == ready["identities"]["sibling"][1]
                    and event["size"] == event["capacity"] == observation["size"]
                    and event["rc"] == 0 for event in siblings), "copy-error-sibling-progress")
    require(bytes.fromhex(parked["sibling"]) == bytes.fromhex(observation["parked_sibling"]),
            "copy-error-sibling-progress")
    check_effect(observation, intent, "parked")


def validate_recovery(observation, intent):
    ready, completed, recovered = (observation[name] for name in ("ready", "error_complete", "recovered"))
    check_state(completed)
    check_state(recovered)
    check_live(observation, "error_complete")
    check_live(observation, "recovered")
    require(completed["results"]["copy"]["done"] is True
            and completed["results"]["copy"]["error"] == observation["complete"]["results"]["copy"]["error"]
            and recovered["results"] == completed["results"]
            and completed["hits"] == recovered["hits"] == observation["complete"]["hits"],
            "copy-error-recovery-result")
    check_effect(observation, intent, "error_complete")
    expected, ignored_host = expected_effect(observation, intent)
    backing = {"target": expected, "sibling": bytearray(bytes.fromhex(observation["seed_b"]))}
    recovery_events = [event for event in observation["events"] if event["operation"] == 300]
    require([event["op"] for event in recovery_events] == [12, 7] * 4
            and len(recovered["recovery"]) == 2, "copy-error-recovery-dispatch")
    expected_hosts = []
    for index, frame in enumerate(recovered["recovery"]):
        slot = ("target", "sibling")[index]
        require(frame["slot"] == slot and frame["offset"] == observation["size"] - 47
                and frame["count"] == 29, "copy-error-recovery-dispatch")
        payload = bytes((position * 19 + (41 if slot == "target" else 83)) % 256 for position in range(29))
        guard = bytes([0xB7]) * 23
        expected_hosts.append(guard + payload + guard)
        require(bytes.fromhex(frame["source_before"]) == expected_hosts[-1]
                and bytes.fromhex(frame["destination_before"]) == guard
                + bytes(value ^ 0xFF for value in payload) + guard
                and frame["source_pointer"] != frame["destination_pointer"], "copy-error-recovery-input")
        backing[slot][frame["offset"]:frame["offset"] + 29] = payload
        events = recovery_events[index * 4:index * 4 + 4]
        require([event["kind"] for event in events] == [1, 1, 2, 2]
                and all(event["address"] == ready["identities"][slot][1] + frame["offset"]
                        and event["host"] == frame["source_pointer" if event["kind"] == 1 else "destination_pointer"]
                        and event["size"] == event["capacity"] == 29
                        and event["generation"] == ready["identities"][slot][0]
                        and event["rc"] == 0 and event["configured"] == 0 for event in events),
                "copy-error-recovery-dispatch")
        require(events[1]["delegated"] == 1 and events[1]["delegate_result"] == 0
                and events[3]["delegated"] == int(intent.recovery_delegate or slot == "sibling")
                and events[3]["delegate_result"] == 0, "copy-error-recovery-delegate")
    pointers = [frame[field] for frame in recovered["recovery"] for field in ("source_pointer", "destination_pointer")]
    require(len(set(pointers)) == 4, "copy-error-recovery-input")
    for prefix in ("recovered", "complete"):
        require(bytes.fromhex(observation[prefix + "_backing"]) == backing["target"]
                and bytes.fromhex(observation[prefix + "_sibling"]) == backing["sibling"],
                "copy-error-recovery-backing")
    for frame, host in zip(recovered["recovery"], expected_hosts):
        require(bytes.fromhex(frame["source_after"]) == host, "copy-error-recovery-source")
        require(bytes.fromhex(frame["destination_after"]) == host, "copy-error-recovery-host")


def validate_completion(observation, intent):
    ready, complete, events = (observation[name] for name in ("ready", "complete", "events"))
    require(complete.get("joined") is True and set(complete.get("results", {})) == {"copy", "close"}
            and all(result.get("done") is True for result in complete["results"].values())
            and complete["results"]["close"].get("error") is None, "copy-error-worker-completion")
    require(complete["identities"] == ready["identities"] and complete["cleanup"] == {"target": "", "sibling": ""},
            "copy-error-cleanup")
    transition(ready["snapshot"], complete["snapshot"], list(OPERATIONS[3:]) * 2)
    require(ready["snapshot"]["resources"] == [2, 2, 2]
            and observation["baseline"]["snapshot"]["resources"] == [0, 0, 0]
            and all(left != right for left, right in zip(ready["identities"]["target"], ready["identities"]["sibling"])),
            "copy-error-acquisition")
    for slot, token, tag, close_tag in (("target", "a", 10, 200), ("sibling", "b", 20, 400)):
        handle, address, physical = ready["identities"][slot]
        require(all(type(value) is int and value > 0 for value in (handle, address, physical)), "copy-error-identity")
        acquired = [event for event in events if event["operation"] == tag]
        require([event["op"] for event in acquired] == [1, 2, 3]
                and acquired[0]["token"] == observation["tokens"][token]
                and acquired[0]["physical"] == acquired[2]["physical"] == physical
                and acquired[1]["address"] == acquired[2]["address"] == address
                and acquired[1]["size"] == acquired[2]["size"] == observation["size"], "copy-error-acquisition")
        closed = [event for event in events if event["operation"] == close_tag]
        require([event["op"] for event in closed] == [10, 4, 5, 6]
                and all(event["address"] == address for event in closed[:3])
                and closed[-1]["physical"] == physical and all(event["rc"] == 0 for event in closed),
                "copy-error-teardown")
        require(owned_fds(observation["complete_fds"], observation["backing_identities"][token])
                == owned_fds(observation["baseline_fds"], observation["backing_identities"][token]),
                "copy-error-fd-cleanup")
    require(set(event["operation"] for event in events) == {10, 20, 100, 200, 300, 400}, "copy-error-operation")
    target = [event for event in events if event["operation"] == 100]
    wanted = [12] + [11] * intent.fault_events + ([8, 9] if intent.park else []) + [7]
    require([event["op"] for event in target] == wanted, "copy-error-dispatch-count")
    require(len({event["thread"] for event in target}) == 1, "copy-error-thread-identity")
    for event in target:
        check_identity(event, ready, intent.direction)
        require(event["rc"] == (intent.exposed_status if event["op"] in (7, 11) else 0),
                "copy-error-native-result")
        if event["op"] in (7, 11):
            require(event["configured"] == 731 * intent.fault_events and event["delegate_result"] == 0
                    and event["delegated"] == int(intent.final_transfer), "copy-error-delegate-effect")
    require(complete["hits"] == intent.fault_events, "copy-error-selection-count")
    require(all(event["rc"] == 0 for event in events if event["operation"] != 100), "copy-error-native-result")
    unmap = next(event for event in events if event["operation"] == 200)
    require(target[-1]["seq"] < unmap["seq"], "copy-error-early-teardown")
    identities = {(os.major(device), os.minor(device), inode)
                  for device, inode in observation["backing_identities"].values()}
    validate_maps(observation["complete_maps"], [],
                  [(identity[1], observation["size"]) for identity in ready["identities"].values()], identities)
    if intent.park:
        validate_retention(observation, intent)
        require(observation.get("gate_ack") == "E" and observation.get("release_ack") == "R"
                and complete["gate_state"] == 2 and target[0]["thread"] != unmap["thread"],
                "copy-error-release-missing")
        release = next(event["seq"] for event in target if event["op"] == 9)
        require(all(event["seq"] < release for event in events if event["operation"] == 300),
                "copy-error-sibling-progress")
        check_effect(observation, intent, "complete")
    else:
        require(complete["gate_state"] == 0, "copy-error-unexpected-gate")
        require(bytes.fromhex(complete["host_after"]) == expected_effect(observation, intent)[1],
                "copy-error-host-effect")
        validate_recovery(observation, intent)


def validate_error(observation, intent):
    validate_completion(observation, intent)
    if intent.require_fault:
        validate_fault(observation)
    validate_exception(observation, intent)


def trial(direction="to", effect="before", schedule="open", control="fault", omit_read=False):
    from driver import Backings, environment_for, kernel_inventory, parent_clean, record

    intent = trial_intent(direction, effect, schedule, control, omit_read)
    original = dict(os.environ)
    parent_clean(original)
    observation = dict(direction=direction, effect=effect, schedule=schedule, control=control, omit_read=omit_read,
                       intent=intent._asdict())
    transcript, raw_stdout = [], []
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
        arguments = [backings.descriptors, backings.size, direction, effect, schedule, control, omit_read,
                     trace.fileno(), acknowledgement_write, release_read]
        record("copy-error-intent", intent=intent._asdict(), injector=dict(control=control, effect=effect,
               schedule=schedule, omit_read=omit_read), seeds={token: digest(value) for token, value in backings.payloads.items()},
               provenance=expected_provenance())
        process = subprocess.Popen([sys.executable, str(HERE / "error_child.py"), json.dumps(arguments)],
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
                record("copy-error-transcript", pid=process.pid, returncode=process.returncode,
                       transcript=transcript, observation=observation, stdout="".join(raw_stdout),
                       stderr=os.pread(stderr.fileno(), os.fstat(stderr.fileno()).st_size, 0).decode(errors="replace"))

        cleanup.callback(teardown)
        buffer = b""

        def receive(expected):
            nonlocal buffer
            deadline = time.monotonic() + 18
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while b"\n" not in buffer:
                    remaining = deadline - time.monotonic()
                    require(remaining > 0 and selector.select(remaining), "copy-error-phase-missing", expected)
                    chunk = os.read(process.stdout.fileno(), 65536)
                    require(chunk and len(buffer) + len(chunk) < 1024 * 1024, "copy-error-phase-missing", expected)
                    buffer += chunk
            line, buffer = buffer.split(b"\n", 1)
            raw_stdout.append(line.decode() + "\n")
            result = json.loads(line)
            transcript.append(result)
            require(result.get("phase") == expected and result.get("pid") == process.pid, "copy-error-phase-order", result)
            return result

        def send(message):
            process.stdin.write((message + "\n").encode())
            process.stdin.flush()

        def gate_ack(expected):
            with selectors.DefaultSelector() as selector:
                selector.register(acknowledgement_read, selectors.EVENT_READ)
                require(selector.select(18), "copy-error-release-missing")
                actual = os.read(acknowledgement_read, 1).decode()
                require(actual == expected, "copy-error-release-missing")
                return actual

        def events():
            return decode(os.pread(trace.fileno(), os.fstat(trace.fileno()).st_size, 0), process.pid)

        def checkpoint(prefix):
            observation[prefix + "_fds"] = kernel_inventory(process.pid,
                {backings.identity(token) for token in backings.descriptors})
            observation[prefix + "_maps"] = read_maps(process.pid)
            observation[prefix + "_backing"] = os.pread(backings.descriptors["a"], backings.size + 1, 0).hex()
            observation[prefix + "_sibling"] = os.pread(backings.descriptors["b"], backings.size + 1, 0).hex()
            backings.external("sentinel", backings.payloads["sentinel"])

        observation.update(size=backings.size, tokens=dict(backings.descriptors),
                           backing_identities={token: backings.identity(token) for token in ("a", "b")},
                           seed_a=backings.payloads["a"].hex(), seed_b=backings.payloads["b"].hex())
        observation["baseline"] = receive("baseline")
        require(observation["baseline"]["provenance"] == expected_provenance()
                and observation["baseline"]["native"].endswith(".so"), "copy-error-provenance")
        checkpoint("baseline")
        send("import")
        observation["ready"] = receive("ready")
        checkpoint("ready")
        check_state(observation["ready"])
        check_live(observation, "ready")
        send("start")
        if intent.park:
            observation["gate_ack"] = gate_ack("E")
            observation["parked"] = receive("parked")
            observation["parked_events"] = events()
            checkpoint("parked")
            validate_retention(observation, intent)
            os.write(release_write, b"R")
            observation["release_ack"] = gate_ack("R")
            send("released")
        else:
            observation["error_complete"] = receive("error_complete")
            checkpoint("error_complete")
            check_state(observation["error_complete"])
            check_live(observation, "error_complete")
            check_effect(observation, intent, "error_complete")
            send("recover")
            observation["recovered"] = receive("recovered")
            checkpoint("recovered")
            send("close")
        observation["complete"] = receive("complete")
        observation["events"] = events()
        checkpoint("complete")
        send("exit")
        process.stdin.close()
        require(process.wait(timeout=12) == 0 and not buffer and not process.stdout.read(), "copy-error-child-exit")
        record("copy-error-native-complete", observation=observation, child_exit=process.returncode)
    validate_completion(observation, intent)
    record("copy-error-prerequisites-complete", intent=intent._asdict(), pid=observation["baseline"]["pid"])
    if intent.require_fault:
        validate_fault(observation)
    validate_exception(observation, intent)
    record("copy-error-verdict", intent=intent._asdict(), pid=observation["baseline"]["pid"], accepted=True)
    return observation


def self_tests(observation, intent):
    validate_error(observation, intent)
    mutations = []
    for error in (None, {"type": "RuntimeError", "message": "aclrtMemcpy H2D failed with code 732"},
                  expected_error("from" if intent.direction == "to" else "to")):
        altered = deepcopy(observation)
        altered["complete"]["results"]["copy"]["error"] = error
        mutations.append((altered, "copy-error-expected-exception"))
    for field, value, code in (("kind", 9, "copy-error-operation-identity"),
                               ("generation", 0, "copy-error-operation-identity"),
                               ("rc", 0, "copy-error-native-result"),
                               ("delegated", 7, "copy-error-delegate-effect")):
        altered = deepcopy(observation)
        next(event for event in altered["events"] if event["op"] == 7 and event["operation"] == 100)[field] = value
        mutations.append((altered, code))
    altered = deepcopy(observation)
    altered["events"].append(deepcopy(next(event for event in altered["events"] if event["op"] == 12)))
    mutations.append((altered, "copy-error-dispatch-count"))
    altered = deepcopy(observation)
    altered["parked_events"] = [event for event in altered["parked_events"] if event["op"] != 8]
    mutations.append((altered, "copy-error-entry-missing"))
    altered = deepcopy(observation)
    altered["parked"]["state"]["target"]["leases"] = 0
    mutations.append((altered, "copy-error-lease-unwind"))
    altered = deepcopy(observation)
    altered["parked_fds"] = deepcopy(altered["baseline_fds"])
    mutations.append((altered, "copy-error-fd-retention"))
    altered = deepcopy(observation)
    altered["complete"]["cleanup"]["target"] = "unobserved cleanup error"
    mutations.append((altered, "copy-error-cleanup"))
    altered = deepcopy(observation)
    if intent.direction == "to":
        altered["parked_backing"] = altered["seed_a"]
        mutations.append((altered, "copy-error-backing-effect"))
    else:
        altered["parked"]["host_parked"] = altered["ready"]["host_before"]
        mutations.append((altered, "copy-error-host-effect"))
    for altered, code in mutations:
        reject(lambda: validate_error(altered, intent), code)
    altered = deepcopy(observation)
    altered.update(control="clean", effect="before", schedule="open", intent={})
    validate_error(altered, intent)
    raw = b"".join(PACKET.pack(*(event[field] for field in FIELDS)) for event in observation["events"])
    decode(raw, observation["baseline"]["pid"])
    reject(lambda: decode(raw[:-1], observation["baseline"]["pid"]), "copy-error-trace-malformed")
    reject(lambda: decode(raw + raw[:PACKET.size], observation["baseline"]["pid"]), "copy-error-trace-order")


def run():
    from driver import record, reject as reject_control

    for direction in ("to", "from"):
        for effect in ("before", "after"):
            for schedule in ("open", "closing"):
                trial(direction, effect, schedule, "clean")
                observation = trial(direction, effect, schedule)
                if effect == "after" and schedule == "closing":
                    self_tests(observation, trial_intent(direction, effect, schedule, "fault"))
                reject_control(lambda: trial(direction, effect, schedule, "mask"), "copy-error-expected-exception")
            reject_control(lambda: trial(direction, effect, "open", "miss"), "copy-error-fault-unreached")
            reject_control(lambda: trial(direction, effect, "open", "fault", omit_read=True), "copy-error-recovery-host")
    record("copy-error-matrix-complete", directions=["to", "from"], effects=["before", "after"],
           schedules=["open", "closing"], masks_rejected=True, missed_faults_rejected=True,
           omitted_recovery_reads_rejected=True, poisoned_separate_destinations=True,
           clean_neighbors=True, parked_clean_neighbors=True, predicate_separated=True,
           assertion_tests=True, compiled_binding=True)
