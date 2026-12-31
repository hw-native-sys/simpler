from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import sys
import tempfile
import traceback

sys.dont_write_bytecode = True
import driver
from protocol import require

CUTS = {1: "events_read, events_write = os.pipe()",
        3: "continue_read, continue_write = os.pipe()",
        5: "tap_read, tap_write = os.pipe()",
        7: "self.process = subprocess.Popen("}


def children():
    return Path(f"/proc/self/task/{os.getpid()}/children").read_text()


def intact(before, original, child_baseline, backings, payloads):
    driver.parent_clean(original)
    require(driver.own_fds() == before, "controller-fault-fds",
            {"before": before, "after": driver.own_fds()})
    require(children() == child_baseline, "controller-fault-children")
    for token, expected in payloads.items():
        require(os.pread(backings.descriptors[token], backings.size + 1, 0) == expected,
                "controller-fault-caller-backing", token)


def recover(backings, native):
    if native:
        with driver.Peer(backings) as peer:
            baseline = peer.latest
            imported = driver.import_region(peer)
            driver.ownership_import(baseline, imported, backings)
            expected = os.pread(backings.descriptors["a"], backings.size, 0)
            driver.read_region(peer, expected, identity=imported["identity"])
            payload = driver.pattern(backings.size, 203)
            driver.write_region(peer, payload)
            driver.read_region(peer, payload, identity=imported["identity"])
            backings.external("a", payload)
            closed = driver.close_region(peer)
            driver.ownership_closed(baseline, closed, backings)
            require(peer.process.poll() is None, "controller-recovery-live")
            result = {"class": "actual-compiled-binding", "pid": peer.process.pid,
                      "identity": imported["identity"], "explicit_close": True}
        require(peer.process.returncode == 0, "controller-recovery-exit")
        return result
    result = subprocess.run([sys.executable, "-c", "print('controller-only recovery')"],
                            capture_output=True, text=True, timeout=15)
    require(result.returncode == 0 and result.stdout == "controller-only recovery\n",
            "controller-only-recovery")
    return {"class": "controller-only-subprocess", "returncode": result.returncode}


def emfile(free_slots, native=False):
    require(free_slots in CUTS, "controller-unknown-cut")
    tempfile.TemporaryFile().close()
    original = dict(os.environ)
    original_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    driver.parent_clean(original)
    with driver.Backings() as backings, open(__file__, "rb") as retained:
        before = driver.own_fds()
        child_baseline = children()
        payloads = {token: os.pread(descriptor, backings.size, 0)
                    for token, descriptor in backings.descriptors.items()}
        retained_identity = os.fstat(retained.fileno())
        peer = driver.Peer(backings)
        limit = max(map(int, before)) + 32
        require(limit <= original_limit[0], "controller-limit-headroom")
        fillers = []
        reached = None
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, original_limit[1]))
            while True:
                try:
                    require(len(fillers) < 256, "controller-fill-bound")
                    fillers.append(os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC))
                except OSError as error:
                    require(error.errno == errno.EMFILE, "controller-fill-errno", repr(error))
                    break
            for unused in range(free_slots):
                os.close(fillers.pop())
            try:
                peer.__enter__()
            except OSError as error:
                frames = traceback.extract_tb(error.__traceback__)
                entry = [frame for frame in frames if frame.name == "__enter__"
                         and Path(frame.filename).name == "driver.py"]
                require(error.errno == errno.EMFILE and entry, "controller-cut-errno", repr(error))
                source_line = entry[-1].line or ""
                require(source_line.startswith(CUTS[free_slots]), "controller-cut-stage", source_line)
                reached = {"errno": error.errno, "stage": source_line, "free_slots": free_slots}
            else:
                raise AssertionError("controller EMFILE cut was not reached")
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, original_limit)
            for descriptor in fillers:
                os.close(descriptor)
        require(resource.getrlimit(resource.RLIMIT_NOFILE) == original_limit, "controller-limit-restore")
        require(peer.process is None and peer.closed and peer.stderr.closed,
                "controller-partial-entry-cleanup")
        require(not peer.checkpoint_pipes and not peer.tap_pipes, "controller-pipe-ownership")
        intact(before, original, child_baseline, backings, payloads)
        require(os.fstat(retained.fileno()) == retained_identity, "controller-retained-fd")
        recovery = recover(backings, native)
        payloads["a"] = os.pread(backings.descriptors["a"], backings.size, 0)
        intact(before, original, child_baseline, backings, payloads)
        result = {"fault": "EMFILE", "reached": reached, "pre_exit_fd_inventory": before,
                  "fd_inventory_restored": True, "children_restored": True,
                  "environment_unchanged": True, "limit_restored": True,
                  "retained_caller_preserved": True, "recovery": recovery}
        driver.record("controller-fault-complete", **result)
        return result


def controller_only_peer(backings):
    peer = driver.Peer(backings)
    try:
        peer.stderr = tempfile.TemporaryFile()
        peer.checkpoint_pipes = list(os.pipe())
        peer.checkpoint_pipes.extend(os.pipe())
        peer.tap_pipes = list(os.pipe())
        peer.process = subprocess.Popen(
            [sys.executable, "-c", "import sys; print('ready', flush=True); sys.stdin.buffer.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=peer.stderr)
        with selectors.DefaultSelector() as selector:
            selector.register(peer.process.stdout, selectors.EVENT_READ)
            require(selector.select(15), "controller-only-peer-ready")
        require(peer.process.stdout.readline() == b"ready\n", "controller-only-peer-ready")
        return peer
    except BaseException:
        peer.__exit__(*sys.exc_info())
        raise


def diagnostic(native=False):
    original = dict(os.environ)
    driver.parent_clean(original)
    with tempfile.TemporaryDirectory(prefix="vmm-controller-fault-") as scratch:
        with driver.Backings() as backings, open(__file__, "rb") as retained:
            before = driver.own_fds()
            child_baseline = children()
            payloads = {token: os.pread(descriptor, backings.size, 0)
                        for token, descriptor in backings.descriptors.items()}
            retained_identity = os.fstat(retained.fileno())
            peer = driver.Peer(backings).__enter__() if native else controller_only_peer(backings)
            sink = driver.DIAGNOSTICS
            body_failure = RuntimeError("deliberate controller body failure before diagnostic publication")
            observed = None
            pid = peer.process.pid
            try:
                try:
                    with contextlib.ExitStack() as scope:
                        scope.push(peer)
                        if native:
                            driver.import_region(peer)
                            driver.read_region(peer, payloads["a"])
                        require(peer.process.poll() is None, "controller-diagnostic-live-child")
                        driver.DIAGNOSTICS = Path(scratch)
                        raise body_failure
                except IsADirectoryError as error:
                    require(error.errno == errno.EISDIR and error.filename == scratch,
                            "controller-diagnostic-errno", repr(error))
                    chain = []
                    current = error
                    while current is not None and current not in chain:
                        chain.append(current)
                        current = current.__context__
                    require(body_failure in chain, "controller-body-failure-masked")
                    observed = {"errno": error.errno, "type": type(error).__name__,
                                "body_failure_preserved": True}
                else:
                    raise AssertionError("diagnostic publication error was not reached")
            finally:
                driver.DIAGNOSTICS = sink
            require(peer.closed and peer.process.poll() is not None, "controller-diagnostic-reaped")
            require(peer.process.stdin.closed and peer.process.stdout.closed and peer.stderr.closed,
                    "controller-diagnostic-streams")
            require(not peer.checkpoint_pipes and not peer.tap_pipes, "controller-diagnostic-pipes")
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
            else:
                raise AssertionError("owned diagnostic child was not reaped")
            intact(before, original, child_baseline, backings, payloads)
            require(os.fstat(retained.fileno()) == retained_identity, "controller-retained-fd")
            driver.reject(lambda: driver.validate_report("", 1), "report-interrupted")
            recovery = recover(backings, native)
            payloads["a"] = os.pread(backings.descriptors["a"], backings.size, 0)
            intact(before, original, child_baseline, backings, payloads)
            result = {"fault": "diagnostic-EISDIR", "reached": observed, "interrupted_pid": pid,
                      "pre_exit_fd_inventory": before, "fd_inventory_restored": True,
                      "owned_child_reaped": True, "environment_unchanged": True,
                      "retained_caller_preserved": True, "recovery": recovery,
                      "interrupted_execution_accepted": False}
            driver.record("controller-fault-complete", **result)
            return result


def diagnostic_partial(native=False):
    original = dict(os.environ)
    original_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    original_signal = signal.getsignal(signal.SIGXFSZ)
    driver.parent_clean(original)
    with tempfile.TemporaryDirectory(prefix="vmm-controller-publication-") as scratch:
        publication = Path(scratch) / "transcript.jsonl"
        prefix = b'{"kind": "retained-prefix"}\n'
        publication.write_bytes(prefix)
        ceiling = len(prefix) + 64
        require(original_limit[0] == resource.RLIM_INFINITY or ceiling <= original_limit[0],
                "controller-filesize-headroom")
        with driver.Backings() as backings, open(__file__, "rb") as retained:
            before = driver.own_fds()
            child_baseline = children()
            payloads = {token: os.pread(descriptor, backings.size, 0)
                        for token, descriptor in backings.descriptors.items()}
            retained_identity = os.fstat(retained.fileno())
            peer = driver.Peer(backings).__enter__() if native else controller_only_peer(backings)
            sink = driver.DIAGNOSTICS
            body_failure = RuntimeError("deliberate controller body failure before partial publication")
            observed = None
            try:
                try:
                    with contextlib.ExitStack() as scope:
                        scope.push(peer)
                        if native:
                            driver.import_region(peer)
                            driver.read_region(peer, payloads["a"])
                        require(peer.process.poll() is None, "controller-diagnostic-live-child")
                        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                        resource.setrlimit(resource.RLIMIT_FSIZE, (ceiling, original_limit[1]))
                        driver.DIAGNOSTICS = publication
                        raise body_failure
                except OSError as error:
                    require(error.errno == errno.EFBIG, "controller-publication-errno", repr(error))
                    frames = traceback.extract_tb(error.__traceback__)
                    require(any(frame.name == "record" and Path(frame.filename).name == "driver.py"
                                for frame in frames), "controller-publication-stage")
                    chain = []
                    current = error
                    while current is not None and current not in chain:
                        chain.append(current)
                        current = current.__context__
                    require(body_failure in chain, "controller-body-failure-masked")
                    observed = {"errno": error.errno, "type": type(error).__name__,
                                "stage": "peer-transcript", "body_failure_preserved": True,
                                "initial_size": len(prefix), "append_headroom": ceiling - len(prefix)}
                else:
                    raise AssertionError("partial transcript publication fault was not reached")
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, original_limit)
                signal.signal(signal.SIGXFSZ, original_signal)
                driver.DIAGNOSTICS = sink
            require(resource.getrlimit(resource.RLIMIT_FSIZE) == original_limit,
                    "controller-filesize-restore")
            require(signal.getsignal(signal.SIGXFSZ) == original_signal, "controller-signal-restore")
            require(peer.closed and peer.process.poll() is not None, "controller-diagnostic-reaped")
            require(peer.process.stdin.closed and peer.process.stdout.closed and peer.stderr.closed,
                    "controller-diagnostic-streams")
            require(not peer.checkpoint_pipes and not peer.tap_pipes, "controller-diagnostic-pipes")
            try:
                os.waitpid(peer.process.pid, os.WNOHANG)
            except ChildProcessError:
                pass
            else:
                raise AssertionError("owned publication child was not reaped")
            intact(before, original, child_baseline, backings, payloads)
            require(os.fstat(retained.fileno()) == retained_identity, "controller-retained-fd")
            require(publication.read_bytes() == prefix, "controller-publication-prefix",
                    {"expected": prefix.hex(), "observed": publication.read_bytes().hex()})
            driver.reject(lambda: driver.validate_report("", 1), "report-interrupted")
            try:
                driver.DIAGNOSTICS = publication
                recovery = recover(backings, native)
                driver.record("controller-publication-recovered", recovery=recovery)
            finally:
                driver.DIAGNOSTICS = sink
            recovered = publication.read_bytes()
            require(recovered.startswith(prefix) and recovered.endswith(b"\n"),
                    "controller-publication-recovery-prefix")
            records = [json.loads(line) for line in recovered.splitlines()]
            require(records[0] == {"kind": "retained-prefix"}
                    and records[-1]["kind"] == "controller-publication-recovered",
                    "controller-publication-recovery-records")
            if native:
                require(any(item["kind"] == "peer-transcript" and item["returncode"] == 0
                            and not item["interrupted"] for item in records[1:]),
                        "controller-publication-native-recovery")
            payloads["a"] = os.pread(backings.descriptors["a"], backings.size, 0)
            intact(before, original, child_baseline, backings, payloads)
            driver.record("controller-publication-recovery-evidence", recovery=recovery,
                          retained_prefix_hex=prefix.hex(), records=records,
                          evidence_class="compiled-binding" if native else "controller-only")
            result = {"fault": "diagnostic-EFBIG", "reached": observed,
                      "interrupted_pid": peer.process.pid, "pre_exit_fd_inventory": before,
                      "fd_inventory_restored": True, "owned_child_reaped": True,
                      "environment_unchanged": True, "retained_caller_preserved": True,
                      "limit_restored": True, "signal_restored": True,
                      "failed_append_rolled_back": True, "recovery_jsonl_valid": True,
                      "recovery": recovery, "interrupted_execution_accepted": False}
            driver.record("controller-fault-complete", **result)
            return result


def run_sandboxes(native=False):
    original = dict(os.environ)
    before = driver.own_fds()
    child_baseline = children()
    outcomes = []
    for cut in (*CUTS, "diagnostic", "diagnostic-partial"):
        arguments = [sys.executable, str(Path(__file__).resolve()), "--cut", str(cut)]
        if native:
            arguments.append("--native")
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=180)
        driver.record("controller-sandbox", cut=cut, native=native, returncode=result.returncode,
                      stdout=result.stdout, stderr=result.stderr)
        require(result.returncode == 0, "controller-sandbox-failure", result.stderr)
        try:
            outcome = json.loads(result.stdout)
        except ValueError as error:
            raise AssertionError("controller sandbox result missing") from error
        require(outcome["fd_inventory_restored"] and outcome["environment_unchanged"],
                "controller-sandbox-evidence")
        require(outcome["recovery"]["class"] == ("actual-compiled-binding" if native
                                                else "controller-only-subprocess"),
                "controller-recovery-class")
        outcomes.append(outcome)
    driver.parent_clean(original)
    require(driver.own_fds() == before and children() == child_baseline, "controller-sandbox-parent")
    return outcomes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cut", choices=[str(cut) for cut in CUTS] + ["diagnostic", "diagnostic-partial"],
                        required=True)
    parser.add_argument("--native", action="store_true")
    arguments = parser.parse_args()
    if arguments.cut == "diagnostic-partial":
        result = diagnostic_partial(arguments.native)
    else:
        result = (diagnostic(arguments.native) if arguments.cut == "diagnostic"
                  else emfile(int(arguments.cut), arguments.native))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
