# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Calendar timeouts, retained caller buffers and failed-lane containment."""

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler import task_interface as _task_interface
from simpler.task_interface import ArgDirection, CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.scene_test import _pto_isa_compile_cache_token, compile_chip_callable_spec
from simpler_setup.tools.hbg.calendar.scheduler_view import parse_capture

_ROOT = Path(__file__).resolve().parents[5]
_KERNELS = _ROOT / "tests/support/a5/host_build_graph/spmd/kernels"
_STALL_MS = 2500
_TIMEOUT_MS = 2000
_SIM_TIMEOUT_MS = 10000
# Bounded A5 stalls require 507018. The nonreturning watchdog can also report a
# runtime error (507000) or stream timeout (507046). Accepting every code from
# requires_device_reset() would mask unrelated faults.
_A5_FATAL_RESET_CODES = frozenset({507000, 507018, 507046})
_SHAPES = [(mask, lane) for mask in (1, 2, 4, 3, 5, 6, 7) for lane in range(3) if mask & (1 << lane)]
_TICKET_SHAPES = ((1, 0), (2, 1), (4, 2), (6, 1), (7, 0), (7, 1), (7, 2))
# The exhaustive mask/lane sweep is about silicon behaviour, and each case here
# holds a device for its own process because a failed run poisons it. A
# simulator covers standalone Vector and the full MIX.
_SIM_SHAPES = frozenset({(4, 2), (7, 0)})


def _shape_params(shapes, per_pr=()):
    params = []
    for mask, lane in shapes:
        marks = [] if (mask, lane) in _SIM_SHAPES else [pytest.mark.platforms(["a5"])]
        manual_platforms = []
        if (mask, lane) == (7, 0):
            manual_platforms.append("a5sim")
        if (mask, lane) not in per_pr:
            manual_platforms.append("a5")
        if manual_platforms:
            marks.append(pytest.mark.manual(manual_platforms))
        params.append(pytest.param(mask, lane, marks=marks))
    return params


pytestmark = [
    pytest.mark.platforms(["a5sim", "a5"]),
    pytest.mark.device_count(1),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.scheduler_mode("calendar"),
    pytest.mark.timeout(120),
]


def _compile(platform, *, native_graph=False):
    compiler = KernelCompiler(platform=platform)
    variant = "sim" if platform.endswith("sim") else "onboard"
    includes = [str(compiler.platform_dir / variant / "aicore")]
    spec = {
        "orchestration": {
            "source": str(
                _KERNELS
                / ("runtime_graph_failure_orchestration.cpp" if native_graph else "runtime_failure_orchestration.cpp")
            ),
            "function_name": "aicpu_orchestration_entry",
            "signature": [ArgDirection.INOUT, ArgDirection.INOUT],
        },
        "incores": [
            {
                "func_id": lane,
                "name": f"runtime_stall_{lane}",
                "source": str(_KERNELS / f"runtime_failure_{lane}.cpp"),
                "core_type": "aic" if lane == 0 else "aiv",
                "signature": [ArgDirection.INOUT],
                "extra_include_dirs": includes,
            }
            for lane in range(3)
        ]
        + [
            {
                "func_id": 3,
                "name": "verify_fanin",
                "source": str(_KERNELS / "verify_fanin.cpp"),
                "core_type": "aiv",
                "signature": [ArgDirection.IN, ArgDirection.INOUT],
                "extra_include_dirs": includes,
            }
        ],
    }
    return compile_chip_callable_spec(
        spec, platform, "host_build_graph", (__name__, platform, native_graph, _pto_isa_compile_cache_token())
    )


def _args(worker, buffers, values, blocks, mask, lane, stall_ms):
    args = TaskArgs()
    assert len(buffers) == len(values)
    for buffer, value in zip(buffers, values):
        value.zero_()
        worker.copy_to(buffer, value)
        args.add_tensor(buffer.tensor(shapes=tuple(value.shape), dtype=DataType.INT64), TensorArgType.INOUT)
    for scalar in (blocks, mask, lane, stall_ms):
        args.add_scalar(scalar)
    return args


def _capture(prefix):
    paths = list(prefix.rglob("chip_swimlane_records.json"))
    if not paths:
        raise FileNotFoundError(f"No chip swimlane records under {prefix}")
    assert len(paths) == 1, paths
    return paths[0], json.loads(paths[0].read_text())


def _check_calendar_capture(raw, native_graph, failed):
    metadata = raw["metadata"]
    assert metadata["runtime"] == "host_build_graph"
    assert metadata["scheduler_model"] == "calendar"
    events = parse_capture(raw["calendar_task_events"])
    assert events["dropped"] == events["unmatched_deferred_updates"] == 0
    has_graph_record = any("graph_shell_id" in row for row in raw["aicpu_lifecycle_records"])
    has_boundary = any(row["kind"] == "sync_all_received" for row in events["boundary_records"])
    assert (has_graph_record or has_boundary) == native_graph
    collection = metadata["collection"]
    end = collection["execution_end"]
    assert end["sequence"] > 0
    invocation = collection.get("host_invocation")
    if invocation is not None:
        assert invocation["pid"] == os.getpid() and invocation["inv"] > 0
    assert (end["status"] != 0) == failed, end
    if failed:
        assert collection["verdict"] in ("partial_cut_unknown", "partial_safe"), collection
    return end["sequence"], invocation


def _check_successful_capture(raw):
    tasks = raw["aicore_tasks"]
    records = raw["calendar_task_events"]["records"]
    executed = {(row[0], row[1], row[6]) for row in tasks}
    retired = {
        (row["worker_id"], row["task_id"], row["block_index"]) for row in records if row["kind"] == "local_retired"
    }
    assert len(executed) == len(tasks) and executed <= retired


def _check_output(values, capacity, blocks, mask, *, failed, successor_returned):
    records = values[0].view(capacity * 3 + 1, 16)
    expected = torch.zeros_like(records)
    for block in range(blocks):
        for lane in range(3):
            row = records[block * 3 + lane]
            if not mask & (1 << lane) or (failed and row[0] == 0):
                continue
            expected[block * 3 + lane, :2] = 1
            expected[block * 3 + lane, 8:12] = torch.tensor([block + 1, blocks, lane + 1, 1])
            assert row[12] > 0 and row[13] >= row[12]
            expected[block * 3 + lane, 12:14] = row[12:14]
    torch.testing.assert_close(records, expected, rtol=0, atol=0)
    summary = torch.zeros_like(values[1])
    if successor_returned:
        summary[0] = blocks * bin(mask).count("1")
    torch.testing.assert_close(values[1], summary, rtol=0, atol=0)


def _check_failed_capture(raw, root_id, blocks, mask, lane, *, nonreturning=False, stall_ms=_STALL_MS):
    events = raw["calendar_task_events"]["records"]
    returns = [row for row in events if row["kind"] == "kernel_end"]
    root_returns = [row for row in returns if row["task_id"] == root_id]
    assert all(row["block_count"] == blocks for row in root_returns)
    successors = [row for row in returns if row["task_id"] != root_id]
    assert len(successors) <= 1
    stalled_lanes = {1, 2} if mask in (2, 4) else {lane}
    stalled = [row for row in root_returns if row["block_index"] == 0 and row["cluster_lane"] in stalled_lanes]
    if nonreturning:
        assert not stalled, "the non-returning kernel produced a return record"
        assert not successors, "the successor ran with an unfinished input"
    else:
        assert len(stalled) == 1, stalled
        (execution,) = stalled
        frequency = raw["metadata"]["clock_freq_hz"]
        assert execution["cycles"] - execution["kernel_start_cycles"] >= stall_ms * frequency // 1000
        # Bounded returns can publish DONE before a lane reaches its next EXIT checkpoint.
        if successors:
            (successor,) = successors
            assert successor["block_count"] == 1
            assert len(root_returns) == blocks * bin(mask).count("1"), "successor ran with an unfinished input"
            assert successor["kernel_start_cycles"] >= max(row["finish_cycles"] for row in root_returns), (
                "successor started before its inputs finished"
            )
    lifecycle = raw["aicpu_lifecycle_records"]
    observers = [row for row in lifecycle if row.get("observe_start_cycles")]
    assert observers and all(
        row["observe_end_cycles"] >= row["observe_start_cycles"] and row["sinks_observed_cycles"] == 0
        for row in observers
    )
    return bool(successors)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mask,lane", _shape_params(_SHAPES))
@pytest.mark.parametrize("blocks", (1, 2))
def test_bounded_kernel_timeout_keeps_failed_run_contained(st_platform, st_device_ids, mask, lane, blocks, monkeypatch):
    _exercise_failure(st_platform, st_device_ids, mask, lane, blocks, monkeypatch, _STALL_MS)


@pytest.mark.manual(["a5"])
@pytest.mark.parametrize("mask,lane", [(2, 1), (7, 2)])
def test_native_graph_failure_does_not_release_exit(st_platform, st_device_ids, mask, lane, monkeypatch):
    timeout_ms = _SIM_TIMEOUT_MS if st_platform.endswith("sim") else _TIMEOUT_MS
    stall_ms = _STALL_MS * timeout_ms // _TIMEOUT_MS
    monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", str(timeout_ms))
    output_root = _ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix="native-graph-failure-", dir=output_root))
    device = int(st_device_ids[0])
    evidence = _run_pass(st_platform, device, artifacts, mask, lane, 2, stall_ms, recovery=False, native_graph=True)
    if st_platform.endswith("sim"):
        evidence += _run_pass(st_platform, device, artifacts, mask, lane, 2, stall_ms, recovery=True, native_graph=True)
    else:
        code = (
            "import runpy,sys,json; from pathlib import Path; "
            "ns=runpy.run_path(sys.argv[1]); p=json.loads(sys.argv[2]); p['artifacts']=Path(p['artifacts']); "
            "print(ns['_RECOVERY_MARKER']+json.dumps(ns['_run_pass'](**p)))"
        )
        parameters = dict(
            platform=st_platform,
            device_id=device,
            artifacts=str(artifacts),
            mask=mask,
            lane=lane,
            blocks=2,
            stall_ms=stall_ms,
            recovery=True,
            native_graph=True,
        )
        result = subprocess.run(
            [sys.executable, "-u", "-c", code, str(Path(__file__).resolve()), json.dumps(parameters)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        rows = [
            json.loads(line.removeprefix(_RECOVERY_MARKER))
            for line in result.stdout.splitlines()
            if line.startswith(_RECOVERY_MARKER)
        ]
        assert len(rows) == 1, result.stdout + result.stderr
        evidence += rows[0]
    (artifacts / "result.json").write_text(json.dumps(evidence, indent=2))


@pytest.mark.platforms(["a5"])
@pytest.mark.manual(["a5"])
@pytest.mark.timeout(180)
@pytest.mark.parametrize("mask,lane", _SHAPES)
def test_nonreturning_kernel_timeout_keeps_failed_run_contained(st_platform, st_device_ids, mask, lane, monkeypatch):
    # The simulator has no STARS watchdog; a non-returning kernel would wedge it.
    assert st_platform == "a5"
    monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", "3000000")
    monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "4000")
    _exercise_failure(st_platform, st_device_ids, mask, lane, 2, monkeypatch, -1)


@pytest.mark.parametrize("mask,lane", _shape_params(_TICKET_SHAPES))
def test_large_ticket_claim_timeout_keeps_failed_run_contained(st_platform, st_device_ids, mask, lane, monkeypatch):
    # 257 exceeds twice every supported single-chip claimant population.
    _exercise_failure(st_platform, st_device_ids, mask, lane, 257, monkeypatch, _STALL_MS)


# The orchestration reads this device's own cluster count and launches two
# full waves against it. The host cannot know that count before the run, so it
# asks with this sentinel and sizes its buffers for the widest topology the
# platform admits.
_MAX_CLUSTERS = 36
_TWO_WAVE_REQUEST = -1


def _lane_positions_per_cluster(mask):
    # A cluster offers two execution positions when a single AIV lane carries
    # the task, and one otherwise.
    return 2 if mask in (2, 4) else 1


def _two_wave_capacity(mask):
    return _MAX_CLUSTERS * _lane_positions_per_cluster(mask) * 2


def _root_block_num(raw):
    rows = raw["aicore_tasks"]
    root_id = min(row[1] for row in rows)
    counts = {row[7] for row in rows if row[1] == root_id}
    assert len(counts) == 1
    return root_id, counts.pop()


def _check_two_wave_topology(raw, blocks, mask, required):
    if not required:
        return
    streams = raw["scheduler_records"]["streams"]
    clusters = {row["cluster_index"] for row in streams if row["producer"] == "aicore"}
    assert blocks == len(clusters) * _lane_positions_per_cluster(mask) * 2


# Per-PR exercises a bounded AIV stall with all three MIX lanes active across two waves.
@pytest.mark.parametrize("mask,lane", _shape_params(_TICKET_SHAPES, per_pr={(7, 1)}))
def test_two_wave_ticket_claim_timeout_keeps_failed_run_contained(st_platform, st_device_ids, mask, lane, monkeypatch):
    _exercise_failure(
        st_platform,
        st_device_ids,
        mask,
        lane,
        _TWO_WAVE_REQUEST,
        monkeypatch,
        _STALL_MS,
        two_wave=True,
    )


_RECOVERY_MARKER = "RESIDENT_RECOVERY_EVIDENCE "
_NATIVE_IDENTITY = re.compile(r"\(run_id=(\d+) slot=(\d+) generation=(\d+) dispatch_id=(\d+)\)")


def _owned_wait_release(raw, snapshot, native_error):
    """Qualify the fixture's free assertion from this call's owned RTS wait records."""
    result = {"complete": False, "reason": "unqualified", "kernel_stop_mechanism": "unknown"}

    def require(condition, reason):
        if not condition:
            raise ValueError(reason)

    def fields(line):
        row = {}
        for word in line.split("[STRACE] ", 1)[1].split():
            if "=" in word:
                key, value = word.split("=", 1)
                require(key not in row, "duplicate field")
                row[key] = value
        return row

    try:
        require(snapshot.get("host_log_complete") and not snapshot.get("printed_records_truncated"), "incomplete log")
        require(snapshot["pid"] == os.getpid(), "foreign snapshot PID")
        require(
            len(raw) == snapshot["bytes"] and hashlib.sha256(raw).hexdigest() == snapshot["sha256"], "snapshot bytes"
        )
        matches = _NATIVE_IDENTITY.findall(native_error)
        require(len(matches) == 1, "missing or ambiguous caught native identity")
        run, slot, generation, dispatch = map(int, matches[0])
        invocation = snapshot["call"]["host_invocation"]
        require(invocation and invocation["pid"] == snapshot["pid"], "missing Host invocation")
        identity = {"gen": str(generation), "disp": str(dispatch), "slot": str(slot)}
        lines = raw.decode("utf-8").splitlines()
        anchors = {
            (int(device), runner)
            for line in lines
            for device, runner in re.findall(r"Callable registration: device=(\d+) runner=(0x[0-9a-fA-F]+)", line)
            if int(device) == snapshot["call"]["device"]
        }
        require(len(anchors) == 1, "missing or ambiguous owned registration")
        device, context = anchors.pop()
        require(int(context, 16) != 0, "null registration context")
        bindings, pending, completed, roots, releases = {}, {}, {}, [], []
        pid = str(snapshot["pid"])
        for line in lines:
            if "[STRACE] " not in line:
                continue
            name_match = re.search(r"\bname=([^ ]+)", line)
            if name_match is None or not (
                name_match[1].startswith("chip.run.proof.")
                or name_match[1].startswith("chip.run.borrow_release")
                or name_match[1] == "chip.run"
            ):
                continue
            row = fields(line)
            require(row["pid"] == pid, "foreign record PID")
            name = row["name"]
            require(not name.endswith(".invalid"), "invalid diagnostic record")
            thread = row["pid"], row["tid"]
            own = all(row.get(key) == value for key, value in identity.items())
            if name == "chip.run.proof.record":
                if not releases:
                    require(
                        all(proof["event"] != row["e"] for proof in completed.values()),
                        "event rebound before borrow release",
                    )
                bindings[row["e"]] = row
                pending.pop(thread, None)
            elif name == "chip.run.proof.event_wait":
                require(thread not in pending, "unpaired raw wait")
                pending[thread] = row
            elif name == "chip.run.proof.consume":
                sdk = pending.pop(thread, None)
                if not own:
                    continue
                if row["op"] == "query" and row["owner"] == "0":
                    require(sdk is None, "query consumed a raw wait")
                    continue
                bound = bindings.get(row["e"])
                require(
                    bound is not None and all(bound.get(key) == value for key, value in identity.items()),
                    "foreign event binding",
                )
                require(sdk is not None and sdk["e"] == row["e"], "missing raw wait")
                require(row["op"] == "wait" and sdk["fresh"] == "1" and sdk["status_valid"] == "0", "not a fresh wait")
                require(bound["f"] == row["f"] and bound["role"] == row["role"], "foreign fence or role")
                if sdk["rc"] == row["rc"] == "507047" and sdk["timeout_ms"] == "20":
                    require(row["c"] == "0" and row["owner"] == "1", "invalid retryable wait")
                    continue
                require(
                    sdk["rc"] == row["rc"] == "0" and row["c"] == row["owner"] == "1", "pending or unowned boundary"
                )
                role = int(row["role"])
                require(role in (0, 1) and role not in completed, "duplicate boundary role")
                cache = int(row["cache"])
                mask = sum(1 << done for done in completed)
                require(0 <= cache <= 3 and not cache & (1 << role) and not cache & ~mask, "foreign cache proof")
                completed[role] = {"event": row["e"], "fence": row["f"], "stream": bound["s"], "inv": bound["inv"]}
            elif name == "chip.run.borrow_release" and own:
                require(set(completed) == {0, 1}, "release preceded both boundaries")
                require(row["ctx"] == context and int(row["borrow"]) == slot + 1, "foreign borrow context")
                require(int(row["run"]) == run and row["proof"] == "1" and row["keep"] == "0", "borrow retained")
                releases.append(row)
            elif name == "chip.run" and row.get("inv") == str(invocation["inv"]):
                require(
                    row.get("ctx") == context
                    and row.get("run_id") == str(run)
                    and row.get("slot_id") == str(slot)
                    and row.get("generation") == str(generation)
                    and row.get("dispatch_id") == str(dispatch),
                    "foreign native root",
                )
                roots.append(row)
        require(set(completed) == {0, 1} and len(releases) == len(roots) == 1, "missing own proof or release")
        require(completed[0]["event"] != completed[1]["event"], "aliased event roles")
        require(completed[0]["fence"] == completed[1]["fence"], "different fences")
        require(all(proof["inv"] == roots[0]["inv"] for proof in completed.values()), "foreign invocation")
        result.update(
            complete=True,
            reason="owned two-boundary wait and borrow release",
            identity=identity,
            run_id=run,
            device=device,
            context=context,
            boundaries=completed,
            context_anchor="same owned log registration; no native failure record is assumed",
        )
    except (KeyError, TypeError, ValueError) as error:
        result["reason"] = str(error)[:256]
    return result


def _retain_completion_proof(
    artifacts, stage, buffers, *, failed, call=None, free_outcome=None, close_returned=None, native_error=None
):
    """Take a best-effort snapshot of this process's existing completion diagnostics."""
    if call and call.get("recovery"):
        stage = f"recovery-{stage}"
    row = {
        "stage": stage,
        "pid": os.getpid(),
        "mono_ns": time.monotonic_ns(),
        "free_outcome": free_outcome,
        "close_returned": close_returned,
    }
    records = []
    try:
        row["call"] = dict(call or {})
        row["buffers"] = [
            {"identity": repr(buffer.identity), "base": int(buffer.base), "bytes": int(buffer.nbytes)}
            for buffer in buffers
        ]
        row["flushed"] = _task_interface._flush_host_log(1000)
        row["pending"] = _task_interface._host_log_pending_records()
        row["dropped"] = _task_interface._host_log_dropped_records()
        directory = _task_interface._native_host_log_directory()
        if not directory:
            raise RuntimeError("this process has no bound host-log directory")
        source = Path(directory) / f"host.{os.getpid()}.log"
        descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RuntimeError("owned host log is not a regular file")
            raw = stream.read()
        target = Path(artifacts) / f"proof-host-{stage}.log"
        target.write_bytes(raw)
        row.update(log=target.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        records = [
            line
            for line in raw.decode("utf-8", errors="replace").splitlines()
            if not (" rc=507047 " in line and "name=chip.run.proof." in line)
            and any(
                marker in line
                for marker in (
                    "name=chip.run.proof.",
                    "name=chip.run.borrow_release",
                    "name=chip.run.claim_release ",
                    "name=chip.run ",
                )
            )
        ]
        row["proof_records"] = len(records)
        row["printed_records_truncated"] = len(records) > 64 or any(len(line) > 1024 for line in records[-64:])
        row["host_log_complete"] = bool(row["flushed"] and row["pending"] == 0 and row["dropped"] == 0)
        if native_error is not None:
            row["last_use"] = _owned_wait_release(raw, row, native_error)
    except BaseException as error:  # noqa: BLE001 -- diagnostics cannot replace the original run/free/close error
        row.update(host_log_complete=False, diagnostic_error=f"{type(error).__name__}: {error}"[:512])
    try:
        (Path(artifacts) / f"proof-{stage}.json").write_text(json.dumps(row, indent=2) + "\n")
    except BaseException as error:  # noqa: BLE001 -- stderr is the remaining diagnostic destination
        row["snapshot_error"] = f"{type(error).__name__}: {error}"[:512]
    if failed:
        # CI's existing failure capture prints stderr; the process's transient
        # host-log spool is removed on exit and the scene workflow has no upload.
        try:
            print("RESIDENT_COMPLETION_PROOF " + json.dumps(row), file=sys.stderr, flush=True)
            for line in records[-64:]:
                print(line[:1024], file=sys.stderr, flush=True)
        except BaseException as error:  # noqa: BLE001 -- failed stderr cannot replace the original exception
            row["stderr_error"] = f"{type(error).__name__}: {error}"[:512]
    return row


def _confirm_abort_retained_buffers(artifacts, buffers, call, native_error):
    evidence = _retain_completion_proof(artifacts, "after-abort", buffers, failed=False, call=call)
    if not evidence["host_log_complete"]:
        return None
    log = (artifacts / evidence["log"]).read_text()
    slots = re.findall(
        r"A5 Calendar slot (\d+): runtime error -100 \(SCHEDULER_TIMEOUT\), "
        r"AICPU error 507018, AICore stream abort returned 0",
        log,
    )
    if not slots:
        return None
    assert len(slots) == 1, evidence
    matches = _NATIVE_IDENTITY.findall(native_error)
    assert len(matches) == 1 and matches[0][1] == slots[0], evidence
    run, slot, generation, dispatch = matches[0]
    release = f"gen={generation} disp={dispatch} slot={slot} run={run} proof=0 keep=1"
    assert re.search(rf"name=chip.run.borrow_release .* {release}", log), evidence
    return int(slot)


def _assert_resubmit_refused(worker, handle, args, config):
    rejected_count = worker.scheduler_mode_publish_count
    with pytest.raises(RuntimeError, match="poisoned|a prior run's ordered cleanup failed"):
        worker.run(handle, args, config)
    assert worker.scheduler_mode_publish_count == rejected_count


def _checked_failure_code(error, platform, *, nonreturning):
    match = re.search(r"\b(?:finalize_native_run|wait_native_run_completion) failed with code (-?\d+)\b", str(error))
    assert match is not None, str(error)
    code = int(match[1])
    if nonreturning and platform == "a5":
        assert code == -100 or code in _A5_FATAL_RESET_CODES, str(error)
    else:
        assert code == (-100 if platform.endswith("sim") else 507018), str(error)
    return code


def _assert_fatal_free_refused(worker, memory, buffers):
    """A fatal A5 context retains caller storage until reset even after all borrows end."""
    committed = worker.committed_device_memory()
    assert committed >= sum(buffer.nbytes for buffer in buffers)
    for buffer in reversed(buffers):
        expected = f"free: releasing device address {int(buffer.base):#x} failed with code -1000"
        with pytest.raises(RuntimeError) as refusal:
            memory.free(buffer)
        actual = str(refusal.value)
        assert actual == expected, f"unexpected free refusal: expected {expected!r}, got {actual!r}"
        assert worker.committed_device_memory() == committed, "refused free changed committed storage"


def _run_pass(  # noqa: PLR0912, PLR0915 -- one Worker owns healthy, failed, and cleanup paths
    platform, device_id, artifacts, mask, lane, blocks, stall_ms, *, recovery, two_wave=False, native_graph=False
):
    """Drive one Worker over this case and return its evidence rows.

    Returned bounded SIM faults use their joined-producer release check.
    Onboard faults require this call's own RTS evidence before testing release policy.
    Unavailable diagnostics fail qualification without deciding runtime policy.
    Onboard recovery uses the fresh process `_recovery_pass` spawns.
    """
    nonreturning = stall_ms < 0
    capacity = _two_wave_capacity(mask) if blocks < 0 else blocks
    callable_obj = _compile(platform, native_graph=native_graph)
    _task_interface._bind_host_log_session_directory()
    worker = Worker(WorkerSpec(2, device_id=int(device_id)), platform=platform, runtime="host_build_graph")
    buffers = []
    failed = False
    free_outcome = None
    run_in_flight = False
    evidence = []
    healthy_root = None
    healthy_threads = None
    proof_call = {
        "platform": platform,
        "device": int(device_id),
        "mask": mask,
        "lane": lane,
        "requested_blocks": blocks,
        "recovery": recovery,
    }
    try:
        handle = worker.register(callable_obj)
        worker.init()
        memory = worker.device_memory()
        values = [torch.zeros(size, dtype=torch.int64) for size in ((capacity * 3 + 1) * 16, 16)]
        for value in values:
            buffers.append(memory.malloc(value.nbytes))
        for duration in (0,) if recovery else (0, stall_ms):
            args = _args(worker, buffers, values, blocks, mask, lane, duration)
            prefix = artifacts / ("recovered" if recovery else "failed" if duration else "healthy")
            prefix.mkdir()
            config = CallConfig()
            config.enable_chip_swimlane = 4
            config.output_prefix = str(prefix)
            before = worker.scheduler_mode_publish_count
            proof_call.update(stall_ms=duration, capture=str(prefix), host_invocation=None)
            started = time.monotonic()
            run_in_flight = True
            failure_code = None
            if duration:
                failed = True
                with pytest.raises(RuntimeError) as error:
                    worker.run(handle, args, config)
                failure_code = _checked_failure_code(error.value, platform, nonreturning=nonreturning)
            else:
                worker.run(handle, args, config)
                run_in_flight = False
            # Wall time is diagnostic only; containment and recovery checks gate this case.
            elapsed = time.monotonic() - started
            assert worker.scheduler_mode_publish_count > before
            assert worker.scheduler_runtime_mode == 5
            try:
                path, raw = _capture(prefix)
            except FileNotFoundError:
                if not failed or platform != "a5":
                    raise
                # An aborted core may leave its active profiling buffer unpublished.
                # Verify the abort and retained borrows before close resets the device.
                slot = _confirm_abort_retained_buffers(artifacts, buffers, proof_call, str(error.value))
                if slot is None:
                    raise
                _assert_resubmit_refused(worker, handle, args, config)
                evidence.append(
                    {
                        "capture": None,
                        "failed": True,
                        "pipeline_slot": slot,
                        "output_verified": False,
                        "native_error": str(error.value),
                        "run_seconds": elapsed,
                        "runtime_mode": worker.scheduler_runtime_mode,
                        "resubmit_refused": True,
                        "borrowed_buffers_kept": True,
                    }
                )
                continue
            sequence, invocation = _check_calendar_capture(raw, native_graph, failed)
            proof_call.update(capture=str(path), host_invocation=invocation)
            # A graph materialization event can name a thread whose lifecycle record is missing.
            thread_ids = {
                row["aicpu_thread_id"] for row in raw["aicpu_lifecycle_records"] if "graph_shell_id" not in row
            }
            if failed:
                assert sequence > evidence[-1]["execution_sequence"]
                if invocation is not None:
                    assert invocation != evidence[-1]["host_invocation"]
                # A failed run must report all the same active participants as the healthy run.
                assert thread_ids == healthy_threads
                assert healthy_root is not None
                root_id, launched = healthy_root
                successor_returned = _check_failed_capture(
                    raw, root_id, launched, mask, lane, nonreturning=nonreturning, stall_ms=stall_ms
                )
            else:
                assert len(thread_ids) >= 2 and thread_ids == set(range(len(thread_ids)))
                healthy_threads = thread_ids
                healthy_root = _root_block_num(raw)
                _, launched = healthy_root
                assert blocks < 0 or launched == blocks
                _check_two_wave_topology(raw, launched, mask, two_wave)
                successor_returned = True
            # A STARS-killed op can poison device access; its D2H output is
            # not readable evidence. Host-exported failure records remain
            # mandatory and must not masquerade as a successful capture.
            if not (failed and nonreturning):
                assert len(buffers) == len(values)
                for buffer, value in zip(buffers, values):
                    worker.copy_from(value, buffer)
                _check_output(values, capacity, launched, mask, failed=failed, successor_returned=successor_returned)
            if failed:
                if not nonreturning:
                    assert values[0].view(-1, 16)[lane, 0] == 1
                _assert_resubmit_refused(worker, handle, args, config)
                joined_sim = platform.endswith("sim") and not nonreturning
                own_wait_complete = False
                if not joined_sim:
                    own_wait_complete = (
                        _retain_completion_proof(
                            artifacts,
                            "before-free",
                            buffers,
                            failed=True,
                            call=proof_call,
                            native_error=str(error.value),
                        )
                        .get("last_use", {})
                        .get("complete", False)
                    )
                if not (joined_sim or own_wait_complete):
                    pytest.fail("owned RTS last-use evidence unavailable; buffers retained until close")
                if platform == "a5" and failure_code in _A5_FATAL_RESET_CODES:
                    _assert_fatal_free_refused(worker, memory, buffers)
                    free_outcome = "refused"
                else:
                    while buffers:
                        memory.free(buffers[-1])
                        buffers.pop()
                    run_in_flight = False
                    free_outcome = "released"
            else:
                _check_successful_capture(raw)
            evidence.append(
                {
                    "capture": str(path.relative_to(artifacts)),
                    "failed": failed,
                    "execution_sequence": sequence,
                    "host_invocation": invocation,
                    "output_verified": not (failed and nonreturning),
                    "native_error": str(error.value) if failed else None,
                    "run_seconds": elapsed,
                    "runtime_mode": worker.scheduler_runtime_mode,
                    "resubmit_refused": failed,
                    "borrowed_buffers_kept": failed and bool(buffers),
                }
            )
    finally:
        try:
            if not failed and not run_in_flight:
                for buffer in buffers:
                    memory.free(buffer)
        finally:
            _retain_completion_proof(
                artifacts, "before-close", buffers, failed=failed, call=proof_call, free_outcome=free_outcome
            )
            closing = time.monotonic()
            close_returned = False
            try:
                worker.close()
                close_returned = True
            finally:
                close_elapsed = time.monotonic() - closing
                _retain_completion_proof(
                    artifacts,
                    "after-close",
                    buffers,
                    failed=failed or not close_returned,
                    call=proof_call,
                    free_outcome=free_outcome,
                    close_returned=close_returned,
                )
            if evidence:
                evidence[-1]["worker_close_seconds"] = close_elapsed
    return evidence


def _recovery_pass(platform, device_id, artifacts, mask, lane, blocks, stall_ms, two_wave):
    """Run the recovery pass in a fresh process and return its evidence rows."""
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--platform",
            platform,
            "--device",
            str(device_id),
            "--artifacts",
            str(artifacts),
            "--mask",
            str(mask),
            "--lane",
            str(lane),
            # A sentinel block count and a non-returning stall are negative;
            # the inline form keeps argparse from reading them as options.
            f"--blocks={blocks}",
            f"--stall-ms={stall_ms}",
            *(["--two-wave"] if two_wave else []),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [
        json.loads(line.removeprefix(_RECOVERY_MARKER))
        for line in result.stdout.splitlines()
        if line.startswith(_RECOVERY_MARKER)
    ]
    assert len(rows) == 1, result.stdout + result.stderr
    return rows[0]


def _exercise_failure(st_platform, st_device_ids, mask, lane, blocks, monkeypatch, stall_ms, *, two_wave=False):
    # A simulator's watchdog includes host scheduling delays in healthy and
    # recovery passes. The bounded fault must outlast that budget.
    timeout_ms = _SIM_TIMEOUT_MS if st_platform.endswith("sim") else _TIMEOUT_MS
    if stall_ms > 0:
        stall_ms = stall_ms * timeout_ms // _TIMEOUT_MS
    monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", str(timeout_ms))
    failure_kind = "nonreturning" if stall_ms < 0 else "bounded"
    output_root = _ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    artifacts = Path(
        tempfile.mkdtemp(
            prefix=f"calendar-failure-{failure_kind}-{st_platform}-m{mask}-l{lane}-n{blocks}-", dir=output_root
        )
    )
    device_id = int(st_device_ids[0])
    evidence = _run_pass(
        st_platform, device_id, artifacts, mask, lane, blocks, stall_ms, recovery=False, two_wave=two_wave
    )
    # Only an onboard runtime binds the releasable hook that holds a failed
    # run's device reservation, so only there must the recovery pass pay for a
    # fresh process. A simulator admits the second Worker in this one.
    if st_platform.endswith("sim"):
        evidence += _run_pass(
            st_platform, device_id, artifacts, mask, lane, blocks, stall_ms, recovery=True, two_wave=two_wave
        )
    else:
        evidence += _recovery_pass(st_platform, device_id, artifacts, mask, lane, blocks, stall_ms, two_wave)
    (artifacts / "result.json").write_text(
        json.dumps(
            {"mask": mask, "lane": lane, "blocks": blocks, "failure_kind": failure_kind, "runs": evidence}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run this case's recovery pass in its own process.")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--mask", type=int, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--stall-ms", type=int, required=True)
    parser.add_argument("--two-wave", action="store_true")
    options = parser.parse_args()
    print(
        _RECOVERY_MARKER
        + json.dumps(
            _run_pass(
                options.platform,
                options.device,
                Path(options.artifacts),
                options.mask,
                options.lane,
                options.blocks,
                options.stall_ms,
                recovery=True,
                two_wave=options.two_wave,
            )
        ),
        flush=True,
    )
