from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
from agent import create_backing
from mapping_witness import MappingWitness
from abi_witness import NativeWitness, tap_path, tap_provenance
from vma import self_tests as vma_self_tests
from resource_history import run as resource_history_equivalence
from error_copy import run as native_copy_error_completion
from rejection_copy import run as native_copy_rejection_noninterference
from protocol import (CASES, DEVICE, HERE, OPERATIONS, TRIPWIRE, VARIANTS, Discrepancy,
                      check_ack, check_bytes, check_identity, digest, provenance,
                      require, stub_path, transition, validate_report)

DIAGNOSTICS = HERE / ".build/evidence.jsonl"
FRONTIERS = {
    "import": (("import",), (), 0, ""),
    "reserve": (("import", "reserve", "free"), ("import", "free"), 0, ""),
    "map": (OPERATIONS, ("import", "reserve", "release", "free"), 1,
            "aclrtUnmapMem failed with code 1"),
}
ACQUISITIONS = {"import": "aclrtMemImportFromShareableHandle", "reserve": "aclrtReserveMemAddress",
                "map": "aclrtMapMem"}


def record(kind, **payload):
    encoded = (json.dumps({"kind": kind, **payload}, sort_keys=True) + "\n").encode("utf-8")
    DIAGNOSTICS.parent.mkdir(parents=True, exist_ok=True)
    with DIAGNOSTICS.open("a+b", buffering=0) as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        original_size = os.fstat(stream.fileno()).st_size
        try:
            pending = memoryview(encoded)
            while pending:
                written = stream.write(pending)
                if not written:
                    raise OSError("diagnostic write made no progress")
                pending = pending[written:]
        except BaseException:
            os.ftruncate(stream.fileno(), original_size)
            raise



def reject(callable_check, expected_code):
    try:
        callable_check()
    except Discrepancy as error:
        record("expected-rejection", expected=expected_code, observed=error.code, detail=str(error))
        require(error.code == expected_code, "wrong-rejection", str(error))
        return
    raise Discrepancy("control-accepted", expected_code)


def parent_clean(environment):
    require(dict(os.environ) == environment, "parent-environment")
    try:
        getattr(ctypes.CDLL(None), "vmm_stub_identity")
    except AttributeError:
        return
    raise Discrepancy("parent-loader")


def environment_for(variant, tapped=False):
    selected = stub_path(variant).resolve()
    environment = dict(os.environ)
    environment["LD_PRELOAD"] = (str(tap_path()) + ":" if tapped else "") + str(selected)
    directories = {str(stub_path(name).parent.resolve()) for name in VARIANTS}
    inherited = [entry for entry in environment.get("LD_LIBRARY_PATH", "").split(":")
                 if entry and str(Path(entry).resolve()) not in directories]
    environment["LD_LIBRARY_PATH"] = ":".join([str(selected.parent), *inherited])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONFAULTHANDLER"] = "0"
    return environment


def pattern(size, salt):
    return bytes((index * 73 + index // 251 + salt) % 256 for index in range(size))


class Backings:
    def __init__(self):
        self.size = os.sysconf("SC_PAGE_SIZE") * 2
        self.descriptors = {}
        self.payloads = {name: pattern(self.size, salt) for name, salt in
                         (("a", 19), ("b", 61), ("sentinel", 127))}

    def __enter__(self):
        try:
            for name, payload in self.payloads.items():
                descriptor = create_backing("vmm-controller-" + name)
                self.descriptors[name] = descriptor
                os.ftruncate(descriptor, self.size)
                require(os.pwrite(descriptor, payload, 0) == self.size, "seed-write")
            identities = [self.identity(name) for name in self.descriptors]
            require(len(set(identities)) == len(identities), "distinct-backing")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *ignored):
        for descriptor in self.descriptors.values():
            os.close(descriptor)
        self.descriptors.clear()

    def identity(self, token):
        status = os.fstat(self.descriptors[token])
        return status.st_dev, status.st_ino

    def external(self, token, expected):
        actual = os.pread(self.descriptors[token], self.size + 1, 0)
        record("external", token=token, identity=self.identity(token), observed=digest(actual), expected=digest(expected))
        check_bytes(actual, expected)


def kernel_inventory(pid, identities):
    entries = {}
    targets = {}
    for name in os.listdir(f"/proc/{pid}/fd"):
        path = f"/proc/{pid}/fd/{name}"
        try:
            status = os.stat(path)
        except FileNotFoundError:
            continue
        if (status.st_dev, status.st_ino) not in identities:
            continue
        targets[name] = os.readlink(path)
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            opened = os.fstat(descriptor)
            require((opened.st_dev, opened.st_ino) == (status.st_dev, status.st_ino), "kernel-identity-race")
            require(0 < status.st_size <= 1024 * 1024, "kernel-size")
            entries[name] = {"dev": status.st_dev, "ino": status.st_ino, "size": status.st_size,
                             "sha256": digest(os.pread(descriptor, status.st_size + 1, 0))}
        finally:
            os.close(descriptor)
    record("kernel-checkpoint", pid=pid, entries=entries, targets=targets)
    return entries


class Peer:
    def __init__(self, backings, variant="normal", mapping_checks=True, tapped=True, attribution_checks=True):
        self.backings = backings
        self.variant = variant
        self.mapping_checks = mapping_checks and variant in ("normal", "checkpoint_decoy", "short_partial", "overwide_partial")
        self.mapping = MappingWitness(backings, record)
        self.tapped = tapped
        self.attribution_checks = attribution_checks and variant in ("normal", "short_partial", "overwide_partial")
        self.native = NativeWitness(backings, record) if tapped else None
        self.tap_pipes = []
        self.checkpoint_pipes = []
        self.original = dict(os.environ)
        self.process = None
        self.stderr = None
        self.sequence = 0
        self.buffer = b""
        self.transcript = []
        self.latest = None
        self.closed = False

    def __enter__(self):
        parent_clean(self.original)
        self.stderr = tempfile.TemporaryFile()
        try:
            events_read, events_write = os.pipe()
            self.checkpoint_pipes = [events_read, events_write]
            continue_read, continue_write = os.pipe()
            self.checkpoint_pipes.extend([continue_read, continue_write])
            arguments = [sys.executable, str(HERE / "agent.py"), "--variant", self.variant,
                         "--descriptors", json.dumps(self.backings.descriptors), "--size", str(self.backings.size),
                         "--checkpoint-fds", json.dumps([events_write, continue_read])]
            inherited_tap = ()
            if self.tapped:
                tap_read, tap_write = os.pipe()
                self.tap_pipes = [tap_read, tap_write]
                os.set_blocking(tap_read, False)
                arguments += ["--tap-fd", str(tap_write)]
                inherited_tap = (tap_write,)
            self.process = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, env=environment_for(self.variant, self.tapped),
                                            pass_fds=tuple(self.backings.descriptors.values()) + (events_write, continue_read) + inherited_tap, bufsize=0)
            if self.tapped:
                os.close(tap_write)
                self.tap_pipes.remove(tap_write)
            os.close(events_write)
            self.checkpoint_pipes.remove(events_write)
            os.close(continue_read)
            self.checkpoint_pipes.remove(continue_read)
            self.latest = self.receive(0, "ready")
            require(self.latest["provenance"] == provenance(self.variant), "peer-provenance")
            require(self.latest.get("tap") == (tap_provenance(self.variant) if self.tapped else None), "peer-tap-provenance")
            require(Path(self.latest["native"]).suffix == ".so" and self.latest["pid"] == self.process.pid,
                    "peer-native")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def receive(self, sequence, command):
        selector = selectors.DefaultSelector()
        deadline = time.monotonic() + 45
        try:
            selector.register(self.process.stdout, selectors.EVENT_READ, "stdout")
            if command != "exit":
                selector.register(self.checkpoint_pipes[0], selectors.EVENT_READ, "checkpoint")
                if getattr(self, "native", None) is not None:
                    selector.register(self.tap_pipes[0], selectors.EVENT_READ, "native")
            while b"\n" not in self.buffer:
                remaining = deadline - time.monotonic()
                require(remaining > 0, "peer-ack-missing", command)
                ready = selector.select(remaining)
                require(ready, "peer-ack-missing", command)
                for key, ignored in ready:
                    if key.data == "checkpoint":
                        self.mapping.phase(self.process.pid, self.checkpoint_pipes[0], self.checkpoint_pipes[1])
                    elif key.data == "native":
                        self.native.drain(self.tap_pipes[0], self.process.pid)
                    else:
                        chunk = os.read(self.process.stdout.fileno(), 65536)
                        require(chunk, "peer-ack-missing", {"command": command, "returncode": self.process.poll()})
                        self.buffer += chunk
                        require(len(self.buffer) <= 1024 * 1024, "peer-ack-size")
            line, self.buffer = self.buffer.split(b"\n", 1)
        finally:
            selector.close()
        try:
            result = json.loads(line)
        except (ValueError, UnicodeError) as error:
            raise Discrepancy("peer-ack-malformed", str(error)) from error
        check_ack(result, sequence, command)
        self.transcript.append({"direction": "response", "record": result})
        identities = {self.backings.identity(name) for name in self.backings.descriptors}
        if command != "exit":
            kernel = kernel_inventory(self.process.pid, identities)
            require(result["inventory"] == kernel, "kernel-child-reconciliation")
            self.mapping.complete(self.process.pid, result, self.mapping_checks)
            if getattr(self, "native", None) is not None:
                self.native.drain(self.tap_pipes[0], self.process.pid)
                self.native.complete(self.process.pid, result, self.mapping, self.attribution_checks)
        self.latest = result
        return result

    def ask(self, command, **extra):
        self.mapping.begin(command, self.latest["snapshot"])
        self.sequence += 1
        request = {"seq": self.sequence, "cmd": command, **extra}
        if self.native is not None:
            self.native.begin(request)
        self.transcript.append({"direction": "request", "record": request})
        encoded = (json.dumps(request) + "\n").encode()
        self.process.stdin.write(encoded)
        self.process.stdin.flush()
        return self.receive(self.sequence, command)

    def __exit__(self, exception_type, exception, traceback):
        if self.closed:
            return
        self.closed = True
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(parent_clean, self.original)
            for descriptor in self.checkpoint_pipes + self.tap_pipes:
                cleanup.callback(os.close, descriptor)
            self.checkpoint_pipes.clear()
            self.tap_pipes.clear()
            if self.stderr is not None:
                cleanup.callback(self.stderr.close)
            if self.process is not None:
                cleanup.callback(self.process.stdout.close)
                cleanup.callback(self.process.stdin.close)
                try:
                    if exception_type is None:
                        self.ask("exit")
                        self.process.stdin.close()
                        require(self.process.wait(timeout=15) == 0, "peer-exit-status")
                        require(not self.buffer and not self.process.stdout.read(), "peer-extra-output")
                finally:
                    if self.process.poll() is None:
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait(timeout=10)
                    self.stderr.seek(0)
                    record("peer-transcript", variant=self.variant, pid=self.process.pid,
                           returncode=self.process.returncode, interrupted=exception_type is not None,
                           transcript=self.transcript, stderr=self.stderr.read().decode(errors="replace"))


def entries(record_value, backings, token):
    identity = backings.identity(token)
    return {name for name, value in record_value["inventory"].items() if (value["dev"], value["ino"]) == identity}


def ownership_import(baseline, imported, backings, token="a"):
    before = entries(baseline, backings, token)
    after = entries(imported, backings, token)
    require(before <= after and len(after - before) == 1, "owned-duplicate-missing", {"before": sorted(before), "after": sorted(after)})
    return after - before


def ownership_closed(baseline, closed, backings, recycled=False):
    expected = json.loads(json.dumps(baseline["inventory"]))
    for token, descriptor in backings.descriptors.items():
        identity = backings.identity(token)
        for value in expected.values():
            if (value["dev"], value["ino"]) == identity:
                value["sha256"] = digest(os.pread(descriptor, backings.size + 1, 0))
    if recycled:
        caller = str(backings.descriptors["a"])
        sentinel = str(backings.descriptors["sentinel"])
        expected[caller] = expected[sentinel]
    require(closed["inventory"] == expected, "ownership-close", {"expected": expected, "observed": closed["inventory"]})


def import_region(peer, slot="main", token="a", owner=None):
    owner = owner or "owner-" + slot
    result = peer.ask("import", slot=slot, token=token, owner=owner)
    require("exception" not in result and result.get("handle", 0) > 0, "native-import", result.get("exception"))
    check_identity(result["identity"], result["identity"])
    return result


def read_region(peer, expected, slot="main", identity=None):
    result = peer.ask("read", slot=slot)
    require(bytes.fromhex(result["data"]) == expected, "native-bytes")
    if identity is not None:
        check_identity(result["identity"], identity)
    return result


def write_region(peer, payload, slot="main"):
    result = peer.ask("write", slot=slot, data=payload.hex())
    require(bytes.fromhex(result["data"]) == payload, "native-local-readback")
    return result


def cleanup_owner(peer, owner, expected=""):
    cleanup = peer.ask("cleanup", owner=owner)["cleanup"]
    require(cleanup == {"peek": expected, "peek_again": expected, "take": expected,
                        "take_again": "", "unrelated": ""}, "owner-cleanup", cleanup)


def close_region(peer, slot="main", owner=None):
    before = peer.latest["snapshot"]
    live = before["resources"][0] - 1
    closed = peer.ask("close", slot=slot)
    transition(before, closed["snapshot"], OPERATIONS[3:], resources=(live, live, live))
    again = peer.ask("close", slot=slot)
    require(again["snapshot"] == closed["snapshot"], "repeat-close")
    destroyed = peer.ask("destroy", slot=slot)
    require(destroyed["snapshot"] == closed["snapshot"], "destructor-after-close")
    cleanup_owner(peer, owner or "owner-" + slot)
    return destroyed


def lifecycle(which):
    with Backings() as backings, Peer(backings) as peer:
        baseline = peer.latest
        initial = baseline["snapshot"]
        imported = import_region(peer)
        transition(initial, imported["snapshot"], OPERATIONS[:3], resources=(1, 1, 1))
        ownership_import(baseline, imported, backings)
        read_region(peer, backings.payloads["a"], identity=imported["identity"])
        if which == "close_clean":
            closed = close_region(peer)
        else:
            closed = peer.ask("destroy")
            transition(imported["snapshot"], closed["snapshot"], OPERATIONS[3:])
            cleanup_owner(peer, "owner-main")
        ownership_closed(baseline, closed, backings)
        backings.external("a", backings.payloads["a"])
    if which == "close_clean":
        from temporal_copy import trial

        for direction in ("to", "from"):
            trial("pre", direction)


def run_probe(mode, variant):
    with Backings() as backings:
        result = subprocess.run([sys.executable, str(HERE / "agent.py"), "--probe", mode, "--variant", variant,
                                 "--descriptors", json.dumps(backings.descriptors), "--size", str(backings.size)],
                                env=environment_for(variant), pass_fds=tuple(backings.descriptors.values()),
                                capture_output=True, text=True, timeout=45)
        record("probe", mode=mode, variant=variant, returncode=result.returncode,
               stdout=result.stdout, stderr=result.stderr)
        return result


def caught_probe(result, mode, variant, edge=None):
    lines = [line for line in result.stderr.splitlines() if line.startswith("VMM_")]
    prefix = "VMM_PROVENANCE " + json.dumps(provenance(variant), sort_keys=True)
    phases = [prefix]
    if mode == "direct":
        phases += ["VMM_PHASE direct-enter", TRIPWIRE]
    else:
        native = [line for line in lines if line.startswith("VMM_NATIVE ")]
        if len(native) != 1 or not native[0].endswith(".so"):
            return False
        phases += native + ["VMM_PHASE import-enter"]
        if edge == "unmap":
            phases += ["VMM_PHASE import-return", "VMM_PHASE " + mode + "-enter"]
        phases += ["VMM_EDGE " + str(edge), TRIPWIRE]
    return result.returncode == -signal.SIGABRT and not result.stdout and lines == phases


def armed():
    result = run_probe("direct", "normal")
    require(caught_probe(result, "direct", "normal"), "direct-tripwire")


def native_grants():
    for mode in ("explicit", "destructor"):
        baseline = run_probe(mode, "normal")
        require(baseline.returncode == 0 and baseline.stdout == "VMM_PROBE_COMPLETE\n" and TRIPWIRE not in baseline.stderr,
                "grant-baseline")
    for variant in VARIANTS:
        require(caught_probe(run_probe("direct", variant), "direct", variant), "variant-tripwire", variant)
    require(caught_probe(run_probe("explicit", "import_map"), "explicit", "import_map", "map"), "map-grant-phase")
    require(caught_probe(run_probe("explicit", "close_unmap"), "explicit", "close_unmap", "unmap"), "unmap-grant-phase")
    destructor = run_probe("destructor", "close_unmap")
    require(caught_probe(destructor, "destructor", "close_unmap", "unmap"), "destructor-grant-phase")
    require(not caught_probe(destructor, "explicit", "close_unmap", "unmap"), "destructor-not-explicit")
    direct = run_probe("direct", "close_unmap")
    require(not caught_probe(direct, "explicit", "close_unmap", "unmap"), "direct-not-native")


def rollback_trial(peer, backings, operation, prefix, survivor=None, reverse=False):
    baseline = peer.latest
    live = 1 if survivor else 0
    peer.ask("fault", operation=operation)
    owner = prefix + "-failed"
    failed = peer.ask("import", slot=prefix + "-failed", token="a", owner=owner)
    require(failed.get("exception") == {"type": "RuntimeError", "message":
            ACQUISITIONS[operation] + " failed with code 790001"} and failed.get("handle") is None, "reached-native-fault")
    attempts, successes, errors, cleanup = FRONTIERS[operation]
    transition(baseline["snapshot"], failed["snapshot"], attempts, successes, errors, 1, (live, live, live))
    require(failed["inventory"] == baseline["inventory"], "rollback-descriptors")
    cleanup_owner(peer, owner, cleanup)
    if survivor:
        read_region(peer, backings.payloads["b"], "sibling", survivor)
    peer.ask("disable")
    recovery_baseline = peer.latest
    recovered = import_region(peer, prefix + "-recovery", "a", prefix + "-recovery")
    transition(failed["snapshot"], recovered["snapshot"], OPERATIONS[:3], resources=(live + 1,) * 3)
    ownership_import(recovery_baseline, recovered, backings)
    if survivor:
        require(all(left != right for left, right in zip(recovered["identity"], survivor)), "sibling-resource-alias")
    read_region(peer, os.pread(backings.descriptors["a"], backings.size, 0), prefix + "-recovery", recovered["identity"])
    response = pattern(backings.size, 197)
    write_region(peer, response, prefix + "-recovery")
    backings.external("a", response)
    backings.external("b", backings.payloads["b"])
    if survivor:
        read_region(peer, backings.payloads["b"], "sibling", survivor)
    if survivor and reverse:
        close_region(peer, "sibling")
        read_region(peer, response, prefix + "-recovery", recovered["identity"])
    close_region(peer, prefix + "-recovery", prefix + "-recovery")
    if survivor and not reverse:
        read_region(peer, backings.payloads["b"], "sibling", survivor)
        close_region(peer, "sibling")
    if not survivor:
        ownership_closed(baseline, peer.latest, backings)


def acquisitions(siblings=False):
    for operation in FRONTIERS:
        for reverse in ((False, True) if siblings else (False,)):
            with Backings() as backings, Peer(backings) as peer:
                baseline = peer.latest
                sibling = import_region(peer, "sibling", "b")["identity"] if siblings else None
                rollback_trial(peer, backings, operation, operation, sibling, reverse)
                ownership_closed(baseline, peer.latest, backings)


def ownership_trial(variant="normal", recycled=False):
    with Backings() as backings, Peer(backings, variant) as peer:
        baseline = peer.latest
        imported = import_region(peer)
        duplicate = ownership_import(baseline, imported, backings)
        read_region(peer, backings.payloads["a"], identity=imported["identity"])
        if recycled:
            recycled_record = peer.ask("recycle")
            caller = str(backings.descriptors["a"])
            require(entries(recycled_record, backings, "a") == duplicate, "recycled-import-reference")
            require(caller in entries(recycled_record, backings, "sentinel"), "recycled-sentinel")
        payload = pattern(backings.size, 209)
        write_region(peer, payload)
        backings.external("a", payload)
        backings.external("sentinel", backings.payloads["sentinel"])
        expected_baseline = json.loads(json.dumps(baseline))
        for value in expected_baseline["inventory"].values():
            if (value["dev"], value["ino"]) == backings.identity("a"):
                value["sha256"] = digest(payload)
        closed = peer.ask("close")
        ownership_closed(expected_baseline, closed, backings, recycled)
        repeated = peer.ask("close")
        ownership_closed(expected_baseline, repeated, backings, recycled)
        destroyed = peer.ask("destroy")
        ownership_closed(expected_baseline, destroyed, backings, recycled)
        cleanup_owner(peer, "owner-main")
        backings.external("a", payload)
        backings.external("sentinel", backings.payloads["sentinel"])


def ownership():
    ownership_trial(recycled=False)
    ownership_trial(recycled=True)
    reject(lambda: ownership_trial("no_dup", True), "owned-duplicate-missing")
    reject(lambda: ownership_trial("wrong_close", True), "ownership-close")
    reject(lambda: ownership_trial("leak", True), "ownership-close")
    for operation in FRONTIERS:
        with Backings() as backings, Peer(backings) as peer:
            rollback_trial(peer, backings, operation, "fd-" + operation)


def sharing_trial(variant="normal"):
    with Backings() as backings:
        with Peer(backings, variant) as peer:
            baseline = peer.latest
            imported = import_region(peer)
            read_region(peer, backings.payloads["a"])
            payload = pattern(backings.size, 149)
            write_region(peer, payload)
            close_region(peer)
            expected_baseline = json.loads(json.dumps(baseline))
            if variant != "private":
                for value in expected_baseline["inventory"].values():
                    if (value["dev"], value["ino"]) == backings.identity("a"):
                        value["sha256"] = digest(payload)
            ownership_closed(expected_baseline, peer.latest, backings)
            record("private-contrast-local-complete", variant=variant, native=imported["identity"])
            backings.external("a", payload)
            backings.external("b", backings.payloads["b"])
            alias = import_region(peer, "alias", "a")
            original = import_region(peer, "original", "a")
            require(all(left != right for left, right in zip(alias["identity"], original["identity"])), "alias-resource-independence")
            read_region(peer, payload, "alias")
            first = pattern(backings.size, 191)
            write_region(peer, first, "original")
            read_region(peer, first, "alias")
            last = pattern(backings.size, 229)
            write_region(peer, last, "alias")
            read_region(peer, last, "original")
            backings.external("a", last)
            backings.external("b", backings.payloads["b"])
            close_region(peer, "original")
            read_region(peer, last, "alias")
            close_region(peer, "alias")
        with Peer(backings) as fresh:
            import_region(fresh)
            read_region(fresh, last)
            close_region(fresh)
        backings.external("a", last)


def sharing():
    from temporal_copy import trial
    from spatial_copy import clean_trials

    for direction in ("to", "from"):
        trial("disabled", direction)
        trial("post", direction)

    sharing_trial()
    reject(lambda: sharing_trial("private"), "external-bytes")
    clean_trials()


def relay(order):
    with Backings() as backings, contextlib.ExitStack() as stack:
        peers = [stack.enter_context(Peer(backings)) for ignored in range(2)]
        require(peers[0].process.pid != peers[1].process.pid, "independent-exec-peers")
        baselines = [peer.latest for peer in peers]
        identities = [import_region(peer)["identity"] for peer in peers]
        for index, peer in enumerate(peers):
            ownership_import(baselines[index], peer.latest, backings)
            read_region(peer, backings.payloads["a"], identity=identities[index])
        isolation = import_region(peers[1], "isolated", "b")["identity"]
        first = pattern(backings.size, 157)
        second = pattern(backings.size, 233)
        write_region(peers[0], first)
        read_region(peers[1], first, identity=identities[1])
        backings.external("a", first)
        write_region(peers[1], second)
        read_region(peers[0], second, identity=identities[0])
        backings.external("a", second)
        read_region(peers[1], backings.payloads["b"], "isolated", isolation)
        departing, survivor = peers[order], peers[1 - order]
        if order == 1:
            close_region(departing, "isolated")
        close_region(departing)
        ownership_closed(baselines[order], departing.latest, backings)
        departing.__exit__(None, None, None)
        require(departing.process.poll() == 0 and survivor.process.poll() is None, "overlapping-close-exit")
        read_region(survivor, second, identity=identities[1 - order])
        distinct_payload = backings.payloads["b"]
        for operation in FRONTIERS:
            survivor_checkpoint = survivor.ask("checkpoint")
            if order == 0:
                read_region(survivor, distinct_payload, "isolated", isolation)
            with Peer(backings) as failing:
                baseline = failing.latest
                failing.ask("fault", operation=operation)
                failed = failing.ask("import", owner="relay-failed", slot="failed")
                require(failed.get("exception") == {"type": "RuntimeError", "message":
                        ACQUISITIONS[operation] + " failed with code 790001"}, "relay-reached-fault")
                attempts, successes, errors, cleanup = FRONTIERS[operation]
                transition(baseline["snapshot"], failed["snapshot"], attempts, successes, errors, 1)
                require(failed["inventory"] == baseline["inventory"], "relay-rollback-descriptors")
                cleanup_owner(failing, "relay-failed", cleanup)
                unchanged = survivor.ask("checkpoint")
                require(unchanged == dict(survivor_checkpoint, seq=unchanged["seq"]), "survivor-fault-contamination")
                failing.ask("disable")
                recovered = import_region(failing)
                read_region(failing, second, identity=recovered["identity"])
                import_region(failing, "distinct", "b")
                read_region(failing, distinct_payload, "distinct")
                independent = pattern(backings.size, 53)
                write_region(failing, independent, "distinct")
                backings.external("b", independent)
                distinct_payload = independent
                read_region(survivor, second, identity=identities[1 - order])
                if order == 0:
                    read_region(survivor, independent, "isolated", isolation)
                close_region(failing, "distinct")
                close_region(failing)
                ownership_closed(baseline, failing.latest, backings)
            read_region(survivor, second, identity=identities[1 - order])
            backings.external("a", second)
            backings.external("sentinel", backings.payloads["sentinel"])
        final = pattern(backings.size, 37)
        write_region(survivor, final)
        backings.external("a", final)
        if order == 0:
            close_region(survivor, "isolated")
        close_region(survivor)
        ownership_closed(baselines[1 - order], survivor.latest, backings)
        survivor.__exit__(None, None, None)
        with Peer(backings) as fresh:
            import_region(fresh)
            read_region(fresh, final)
            close_region(fresh)
        backings.external("a", final)


def cross_process():
    for order in (0, 1):
        relay(order)


def abi_surface():
    root = Path(os.environ.get("VMM_STAGE", HERE.parents[1]))
    for variant in VARIANTS:
        result = subprocess.run([sys.executable, str(HERE / "verify_abi.py"), str(root), str(stub_path(variant))],
                                capture_output=True, text=True, timeout=20)
        record("abi", variant=variant, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        require(result.returncode == 0, "abi-exports", result.stderr)
    with Backings() as backings, Peer(backings) as peer:
        require(peer.latest["provenance"] == provenance("normal"), "abi-provenance")
        outputs = peer.ask("abi")["abi"]
        require(outputs["device"] == DEVICE and outputs["context"] > 0
                and outputs["granularity"] == os.sysconf("SC_PAGE_SIZE")
                and outputs["layouts"] == [8, 32, 24, 24], "abi-initialized-outputs")
        imported = import_region(peer)
        read_region(peer, backings.payloads["a"], identity=imported["identity"])
        close_region(peer)


def mapping_trial(variant):
    with Backings() as backings, Peer(backings, variant, mapping_checks=False) as peer:
        baseline = peer.latest
        imported = import_region(peer)
        transition(baseline["snapshot"], imported["snapshot"], OPERATIONS[:3], resources=(1, 1, 1))
        duplicate = ownership_import(baseline, imported, backings)
        read_region(peer, backings.payloads["a"], identity=imported["identity"])
        payload = pattern(backings.size, 213)
        write_region(peer, payload)
        peer.ask("recycle")
        require(entries(peer.latest, backings, "a") == duplicate, "recycled-import-reference")
        read_region(peer, payload, identity=imported["identity"])
        closed = close_region(peer)
        ownership_closed(baseline, closed, backings, recycled=True)
        require(not entries(closed, backings, "a"), "mapping-control-descriptor-free")
        backings.external("a", payload)
        backings.external("b", backings.payloads["b"])
        backings.external("sentinel", backings.payloads["sentinel"])
        samples = [sample for sample in peer.mapping.history if sample["phase"] == 3]
        require(len(samples) == 2 and peer.process.poll() is None, "mapping-control-native-close")
        sample = samples[0]
        record("mapping-control-old-predicates-pass", variant=variant, native=imported["identity"],
               snapshot=closed["snapshot"], descriptors=closed["inventory"], checkpoint=sample,
               native_copy_close_repeat_destroy_complete=True)
        if variant == "normal":
            peer.mapping.validate_sample(sample)
        else:
            expected = "residual-reservation" if variant == "release_forget" else "unexpected-backing-extent"
            reject(lambda: peer.mapping.validate_sample(sample), expected)
        record("mapping-control-complete", variant=variant, importer_alive=peer.process.poll() is None)


def mapping_controls():
    for variant in ("normal", "release_forget", "shadow_alias"):
        mapping_trial(variant)


def attribution_trial(variant="normal", tapped=True, reverse=False):
    with Backings() as backings, Peer(backings, variant, tapped=tapped, attribution_checks=False) as peer:
        baseline = peer.latest
        sibling = import_region(peer, "sibling", "b")["identity"]
        transition(baseline["snapshot"], peer.latest["snapshot"], OPERATIONS[:3], resources=(1, 1, 1))
        ownership_import(baseline, peer.latest, backings, "b")
        read_region(peer, backings.payloads["b"], "sibling", sibling)
        rollback_trial(peer, backings, "map", "abi", sibling, reverse)
        ownership_closed(baseline, peer.latest, backings)
        require(peer.latest["snapshot"]["resources"] == [0, 0, 0] and peer.process.poll() is None,
                "attribution-old-completeness")
        for token in ("a", "b", "sentinel"):
            backings.external(token, os.pread(backings.descriptors[token], backings.size, 0)
                              if token == "a" else backings.payloads[token])
        record("attribution-old-predicates-pass", variant=variant, tapped=tapped, reverse=reverse,
               pid=peer.process.pid, importer_alive=peer.process.poll() is None,
               snapshot=peer.latest["snapshot"], descriptors=peer.latest["inventory"],
               old_mapping_checks_enforced=peer.mapping_checks,
               native_rollback_sibling_recovery_close_repeat_destroy_complete=True)
        if tapped:
            if variant == "checkpoint_decoy":
                failed = next(frame for frame in peer.native.frames if frame["request"].get("owner") == "abi-failed")
                event = next(event for event in failed["events"] if event["op"] == 2)
                reported = next(sample for sample in failed["samples"] if sample["phase"] == 1)
                require(event["address"] != reported["address"], "attribution-decoy-not-reached")
                from vma import validate_reservation
                validate_reservation(peer.native.frames[-1]["maps"], event["address"], backings.size)
                record("attribution-native-leak-live", pid=peer.process.pid, actual=event["address"],
                       reported=reported["address"], size=backings.size,
                       maps=peer.native.frames[-1]["maps"], importer_alive=peer.process.poll() is None)
                reject(peer.native.validate_history, "native-reservation-provenance")
            else:
                require(peer.native.validate_history(), "attribution-normal-join")
        record("attribution-control-complete", variant=variant, tapped=tapped, reverse=reverse,
               pid=peer.process.pid, importer_alive=peer.process.poll() is None)


def attribution_controls():
    from abi_selftest import self_tests
    with Backings() as backings:
        self_tests(backings)
    attribution_trial(tapped=False)
    for reverse in (False, True):
        attribution_trial(reverse=reverse)
        attribution_trial("checkpoint_decoy", reverse=reverse)


def negative_controls():
    from temporal_copy import negative_trials as temporal_negative_trials, self_tests as temporal_self_tests, trial
    from spatial_copy import negative_trials

    temporal_self_tests(trial("pre", "to"))
    temporal_negative_trials()
    negative_trials()
    vma_self_tests()
    mapping_controls()
    attribution_controls()
    report = "\n".join("VMM_STUB " + name + " PASS" for name in CASES)
    require(validate_report(report, 0), "report-positive")
    require(not validate_report(report.replace("import_clean PASS", "import_clean FAIL"), 0), "report-semantic-fail")
    reject(lambda: validate_report(report, 1), "report-interrupted")
    reject(lambda: validate_report(report + "\nVMM_STUB import_clean PASS", 0), "report-duplicate")
    reject(lambda: validate_report(report + "\n VMM_STUB import_clean PASS ", 0), "report-duplicate")
    reject(lambda: validate_report(report.replace("import_clean", "unknown"), 0), "report-registry")
    reject(lambda: validate_report(report.replace("VMM_STUB import_clean PASS", ""), 0), "report-registry")
    reject(lambda: validate_report(report.replace("PASS", "BROKEN", 1), 0), "report-malformed")
    valid = {"seq": 1, "cmd": "read", "ok": True, "snapshot": {}, "inventory": {}}
    check_ack(valid, 1, "read")
    reject(lambda: check_ack({}, 1, "read"), "peer-ack-order")
    reject(lambda: check_ack(valid, 2, "read"), "peer-ack-order")
    reject(lambda: check_ack(dict(valid, snapshot=None), 1, "read"), "peer-ack-malformed")
    for sequence in (True, 1.0, "1", None, -1):
        reject(lambda: check_ack(dict(valid, seq=sequence), 1, "read"), "peer-ack-order")
    reject(lambda: check_ack(dict(valid, seq=False), 0, "read"), "peer-ack-order")
    reject(lambda: check_ack(valid, True, "read"), "peer-ack-order")
    reject(lambda: check_ack(valid, 1.0, "read"), "peer-ack-order")
    reject(lambda: check_ack(dict(valid, seq=-1), -1, "read"), "peer-ack-order")
    reject(lambda: check_identity([1, 2, 3], [1, 2, 4]), "resource-identity")
    for identity in (None, {}, [], [1], [1, 2], [1, 2, 3, 4], [True, 2, 3],
                     [1.0, 2, 3], [0, 2, 3], [-1, 2, 3], ["1", 2, 3]):
        reject(lambda: check_identity(identity, identity), "resource-identity")
    reject(lambda: check_identity([1, 2, 3], [True, 2, 3]), "resource-identity")
    reject(lambda: check_identity([1, 2, 3], [1.0, 2, 3]), "resource-identity")
    reject(lambda: check_bytes(b"wrong", b"right"), "external-bytes")
    initial = {"attempts": [], "successes": [], "hits": 0, "errors": 0, "resources": [0, 0, 0]}
    reject(lambda: transition(initial, initial, ["import"], [], hits=1), "resource-transition")
    fake = {"inventory": {}}
    with Backings() as backings:
        reject(lambda: ownership_import(fake, fake, backings), "owned-duplicate-missing")
    actual = run_probe("explicit", "close_unmap")
    require(caught_probe(actual, "explicit", "close_unmap", "unmap"), "negative-real-baseline")
    for stderr in (actual.stderr.replace("VMM_PROVENANCE ", "REMOVED "),
                   actual.stderr + actual.stderr,
                   actual.stderr.replace("VMM_PHASE import-return", "VMM_PHASE malformed"),
                   actual.stderr.replace("VMM_PHASE explicit-enter\n", ""),
                   actual.stderr.replace("\"sha256\":", "\"wrong\":")):
        altered = subprocess.CompletedProcess(actual.args, actual.returncode, actual.stdout, stderr)
        require(not caught_probe(altered, "explicit", "close_unmap", "unmap"), "negative-causal-rejected")
    altered = subprocess.CompletedProcess(actual.args, 1, actual.stdout, actual.stderr)
    require(not caught_probe(altered, "explicit", "close_unmap", "unmap"), "negative-wrong-signal")
    with Backings() as backings, Peer(backings) as peer:
        baseline = peer.latest["snapshot"]
        peer.ask("fault", operation="import", occurrence=2)
        imported = import_region(peer)
        reject(lambda: transition(baseline, imported["snapshot"], ["import"], [], hits=1), "resource-transition")
        peer.ask("disable")
        close_region(peer)
    with Backings() as backings:
        try:
            with Peer(backings) as disconnected:
                import_region(disconnected)
                disconnected.process.stdin.close()
                reject(lambda: disconnected.receive(disconnected.sequence + 1, "checkpoint"), "peer-ack-missing")
                raise Discrepancy("intentional-peer-disconnect")
        except Discrepancy as error:
            require(error.code == "intentional-peer-disconnect", "disconnect-cause")
        require(disconnected.process.poll() is not None, "disconnected-peer-reaping")
    with Backings() as backings:
        original = dict(os.environ)
        try:
            with Peer(backings) as peer:
                import_region(peer)
                raise Discrepancy("intentional-controller-failure")
        except Discrepancy as error:
            require(error.code == "intentional-controller-failure", "failure-cleanup-cause")
        require(peer.process.poll() is not None and peer.process.stdin.closed and peer.process.stdout.closed,
                "failure-reaping")
        parent_clean(original)


EXECUTORS = {
    "import_clean": lambda: lifecycle("import_clean"),
    "close_clean": lambda: lifecycle("close_clean"),
    "stub_armed": armed,
    "abi_surface": abi_surface,
    "native_grant_sensitivity": native_grants,
    "acquisition_rollback": acquisitions,
    "live_sibling_recovery": lambda: acquisitions(True),
    "shared_backing_visibility": sharing,
    "fd_ownership": ownership,
    "cross_process_lifetime": cross_process,
    "oracle_negative_controls": negative_controls,
    "resource_history_equivalence": resource_history_equivalence,
    "native_copy_rejection_noninterference": native_copy_rejection_noninterference,
    "native_copy_error_completion": native_copy_error_completion,
}


def execute_work():
    results = {}
    for case in CASES[:-1]:
        try:
            EXECUTORS[case]()
            results[case] = True
        except Exception as error:
            record("semantic-failure", case=case, error=repr(error))
            print(case + ": " + repr(error), file=sys.stderr, flush=True)
            results[case] = False
    return results


def own_fds():
    result = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            status = os.fstat(int(name))
        except OSError:
            continue
        result[name] = (status.st_dev, status.st_ino, status.st_mode)
    return result


def isolation():
    from controller_selftest import run_sandboxes

    run_sandboxes(native=True)
    original = dict(os.environ)
    parent_clean(original)
    before = own_fds()
    children = Path(f"/proc/self/task/{os.getpid()}/children").read_text()
    for repetition in range(2):
        repeated = execute_work()
        require(all(repeated.values()), "isolation-repeated-matrix", repeated)
        parent_clean(original)
        require(own_fds() == before, "isolation-controller-fds")
        require(Path(f"/proc/self/task/{os.getpid()}/children").read_text() == children, "isolation-child-reaping")
        record("isolation-repetition", repetition=repetition, results=repeated, environment_unchanged=True)


def main():
    results = execute_work()
    try:
        isolation()
        results["parent_isolation"] = True
    except Exception as error:
        record("semantic-failure", case="parent_isolation", error=repr(error))
        print("parent_isolation: " + repr(error), file=sys.stderr, flush=True)
        results["parent_isolation"] = False
    record("matrix-complete", results=results)
    for case, passed in results.items():
        print("VMM_STUB " + case + (" PASS" if passed else " FAIL"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
