# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the calendar timeout fixture with controlled evidence."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch

from simpler_setup.tools.hbg.task_id import TaskId
from tests.st.a5.host_build_graph.async_completion import test_condition_boundaries as boundaries
from tests.st.a5.host_build_graph.async_completion.helpers import CounterRunner, Scenario, failed_calendar_capture


@pytest.fixture(scope="module")
def native(request):
    request.config.addinivalue_line("markers", "scheduler_mode(kind): required scheduler selection")
    path = Path(__file__).resolve().parents[5] / "st/a5/host_build_graph/resident_failure/test_resident_failure.py"
    spec = importlib.util.spec_from_file_location("_resident_failure_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        yield module


def test_missing_swimlane_requires_matching_hardware_abort(tmp_path, monkeypatch, capfd):
    receipt = (
        "A5 Calendar slot 0: runtime error -102 (ASYNC_WAIT_OVERFLOW), "
        "AICPU error 507018, AICore stream abort returned 0"
    )
    runner = MagicMock(capture=tmp_path)
    runner.submit.return_value.wait.side_effect = RuntimeError(receipt)
    factory = MagicMock(return_value=nullcontext(runner))
    monkeypatch.setattr(boundaries, "CounterRunner", factory)
    with pytest.warns(RuntimeWarning, match="Graph consumer execution unverified"):
        boundaries.test_capacity_overflow_is_not_success("a5", [0], tmp_path, capfd, Scenario.GRAPH, 2, level=4)
    assert factory.call_args.kwargs == {"profiling_level": 4, "disable_pgo": False}
    assert "Graph consumer execution unverified" in (tmp_path / "overflow.log").read_text()
    for log in (
        "",
        receipt[:-1] + "1",
        receipt.replace("-102", "-100"),
        receipt + "\n" + receipt.replace("slot 0", "slot 1"),
    ):
        with pytest.raises(AssertionError, match="abort receipt"):
            failed_calendar_capture(tmp_path, "a5", log, -102, "ASYNC_WAIT_OVERFLOW")
    with pytest.raises(AssertionError):
        failed_calendar_capture(tmp_path, "a5sim", receipt, -102, "ASYNC_WAIT_OVERFLOW")


def test_unready_graph_gate_requires_its_own_stopped_run(tmp_path, request):
    request.config.addinivalue_line("markers", "scheduler_mode(kind): required scheduler selection")
    gate = importlib.import_module("tests.st.a5.host_build_graph.graph_execution.test_graph_execution")
    evidence = (
        "finalize_native_run failed with code 507018 (run_id=4 slot=1 generation=2 dispatch_id=5)\n"
        "Observed runtime status: -101 (shared scheduler header not read) error=ASYNC_COMPLETION_INVALID\n"
        "name=chip.run.borrow_release ts=38 dur=0 gen=2 disp=5 slot=1 run=4 proof=0 keep=1\n"
    )
    gate._check_failed_graph_gate(tmp_path, "a5", evidence)
    for log in (
        evidence.replace("507018", "507046"),
        evidence.replace("-101", "-100"),
        evidence.replace("ASYNC_COMPLETION_INVALID", "INVALID_ARGUMENTS"),
        evidence.replace("generation=2", "generation=3"),
        evidence.replace("proof=0 keep=1", "proof=1 keep=0"),
    ):
        with pytest.raises(AssertionError):
            gate._check_failed_graph_gate(tmp_path, "a5", log)
    with pytest.raises(AssertionError):
        gate._check_failed_graph_gate(tmp_path, "a5sim", evidence)

    capture = {
        "metadata": {"collection": {"execution_end": {"status": -101}}},
        "calendar_task_events": {"records": [], "boundary_records": [{"kind": "sync_all_issued"}]},
    }
    (tmp_path / "chip_swimlane_records.json").write_text(json.dumps(capture))
    with pytest.raises(AssertionError):
        gate._check_failed_graph_gate(tmp_path, "a5", evidence)


def test_overflow_after_success_without_diagnostics(tmp_path, monkeypatch, capfd):
    runner = MagicMock()
    runner.submit.return_value.wait.side_effect = RuntimeError("ASYNC_WAIT_OVERFLOW")
    factory = MagicMock(return_value=nullcontext(runner))
    monkeypatch.setattr(boundaries, "CounterRunner", factory)

    boundaries.test_capacity_overflow_is_not_success("a5sim", [0], tmp_path, capfd, Scenario.BASIC, 1, level=0)

    assert factory.call_args.kwargs == {"profiling_level": 0, "disable_pgo": True}
    runner.assert_has_calls([call.require_support(), call.submit()])
    runner.close_after_expected_error.assert_called_once_with(capfd)


@pytest.mark.parametrize("evidence", ["matched", "wrong_pid", "missing_reason", "live_child"])
def test_failed_window_close_requires_reaped_owner_evidence(tmp_path, capfd, evidence):
    worker = MagicMock(_chip_pids=[123], _chip_shms=[])
    worker.teardown_reports.return_value = {123: object()}
    worker.create_buffer.side_effect = RuntimeError("Worker.create_buffer: requires an initialized (READY) worker")
    runner = object.__new__(CounterRunner)
    runner.worker = worker
    runner.domain = SimpleNamespace(name="signals", released=True, freed=False)
    runner.directory = tmp_path

    def close():
        if evidence != "live_child":
            worker._chip_pids.clear()
        if evidence != "missing_reason":
            print("RuntimeError: communication cleanup is unconfirmed; keeping communication owners", file=sys.stderr)
        pid = 321 if evidence == "wrong_pid" else 123
        cause = RuntimeError(f"child teardown: pid {pid} exited with code 1")
        raise RuntimeError(f"domain 'signals': window reclamation is unconfirmed; {cause}") from cause

    worker.close.side_effect = close
    if evidence == "matched":
        runner.close_after_expected_error(capfd)
        assert runner.closed
    else:
        with pytest.raises(AssertionError):
            runner.close_after_expected_error(capfd)
        assert not (tmp_path / "error_close.log").exists()


@pytest.mark.parametrize("stream", ["aicore", "calendar"])
@pytest.mark.parametrize("consumer", [TaskId.make_sub_task(0, 2).raw, TaskId.make_global(3).raw])
def test_overflow_rejects_consumer_despite_zero_host_records(monkeypatch, tmp_path, capfd, stream, consumer):
    runner = MagicMock(slots=6, records=torch.zeros(12, 32), capture=tmp_path)
    runner.submit.return_value.wait.side_effect = RuntimeError("ASYNC_WAIT_OVERFLOW")
    monkeypatch.setattr(boundaries, "CounterRunner", MagicMock(return_value=nullcontext(runner)))
    raw = {
        "metadata": {
            "scheduler_model": "calendar",
            "collection": {"execution_end": {"sequence": 2, "status": -102}, "verdict": "partial_cut_unknown"},
        },
        "aicpu_lifecycle_records": [{"graph_shell_id": 0}, {"graph_shell_id": 2}],
        "aicore_tasks": [[8, consumer, 1, 10, 20, 0, 0, 1]] if stream == "aicore" else [],
        "calendar_task_events": {
            "dropped": 0,
            "unmatched_deferred_updates": 0,
            "records": [{"kind": "kernel_end", "task_id": consumer}] if stream == "calendar" else [],
        },
    }
    (tmp_path / "chip_swimlane_records.json").write_text(json.dumps(raw))
    with pytest.raises(AssertionError, match="Graph consumer"):
        boundaries.test_capacity_overflow_is_not_success("a5sim", [0], tmp_path, capfd, Scenario.GRAPH, 2, level=4)


def test_abort_proof_requires_matching_borrow_identity(native, monkeypatch, tmp_path):
    log = tmp_path / f"host.{os.getpid()}.log"
    log.write_text(
        "A5 Calendar slot 0: runtime error -100 (SCHEDULER_TIMEOUT), "
        "AICPU error 507018, AICore stream abort returned 0\n"
        "name=chip.run.borrow_release ts=38 dur=0 ctx=0x20 borrow=1 gen=2 disp=0 slot=0 run=0 proof=0 keep=1\n"
    )
    monkeypatch.setattr(native._task_interface, "_native_host_log_directory", lambda: str(tmp_path))
    monkeypatch.setattr(native._task_interface, "_flush_host_log", lambda timeout: True)
    monkeypatch.setattr(native._task_interface, "_host_log_pending_records", lambda: 0)
    monkeypatch.setattr(native._task_interface, "_host_log_dropped_records", lambda: 0)
    error = "wait_native_run_completion failed with code 507018 (run_id=0 slot=0 generation=2 dispatch_id=0)"
    assert native._confirm_abort_retained_buffers(tmp_path, [], {}, error) == 0
    with pytest.raises(AssertionError):
        native._confirm_abort_retained_buffers(tmp_path, [], {}, error.replace("generation=2", "generation=3"))


def test_failed_completion_proof_prints_owned_borrow_release(native, monkeypatch, tmp_path, capsys):
    # Controlled file/log leaves exercise the real failure helper, not device proof.
    logs = tmp_path / "owned-host-logs"
    logs.mkdir()
    records = [
        "[TIMING] name=chip.run.proof.query_return e=0x10 rc=0 status_valid=1 status=1 fresh=1",
        "[TIMING] name=chip.run.proof.consume gen=2 disp=2 slot=0 role=0 cache=0 owner=1",
        "[TIMING] name=chip.run.borrow_release ctx=0x20 borrow=0x30 gen=2 disp=2 slot=0 run=2 proof=1 keep=0",
        "[TIMING] name=chip.run.borrow_release.invalid truncated=1",
    ]
    raw = ("\n".join(records) + "\n").encode()
    (logs / f"host.{os.getpid()}.log").write_bytes(raw)
    monkeypatch.setattr(native._task_interface, "_native_host_log_directory", lambda: str(logs))
    monkeypatch.setattr(native._task_interface, "_flush_host_log", lambda timeout: True)
    monkeypatch.setattr(native._task_interface, "_host_log_pending_records", lambda: 0)
    monkeypatch.setattr(native._task_interface, "_host_log_dropped_records", lambda: 1)

    row = native._retain_completion_proof(tmp_path, "controlled-failure", [], failed=True)

    stderr = capsys.readouterr().err
    for record in records:
        assert record in stderr
    assert row["proof_records"] == len(records)
    assert row["host_log_complete"] is False
    assert row["dropped"] == 1
    assert row["printed_records_truncated"] is False
    assert (tmp_path / row["log"]).read_bytes() == raw
    assert json.loads((tmp_path / "proof-controlled-failure.json").read_text()) == row
    assert json.loads(stderr.splitlines()[0].removeprefix("RESIDENT_COMPLETION_PROOF ")) == row


def test_resident_routes_registration_to_the_owned_log_before_worker_creation(native, tmp_path):
    # A fresh process isolates the real logger's first-nonempty directory binding.
    script = textwrap.dedent(
        """
        import importlib.util
        import json
        import os
        import sys
        from pathlib import Path
        from simpler import task_interface as api

        spec = importlib.util.spec_from_file_location("resident_log_route", sys.argv[1])
        scene = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = scene
        spec.loader.exec_module(scene)
        artifacts = Path(sys.argv[2])
        assert not api._native_host_log_directory()
        api._initialize_host_log(25)
        registration = "Callable registration: device=5 runner=0x1234 cid=0"
        events = {}

        class RegistrationComplete(Exception):
            pass

        class LoggedWorker:
            def __init__(self, spec, *, platform, runtime):
                events["bound_at_construction"] = api._native_host_log_directory()

            def register(self, target):
                assert api._native_emit_host_log(25, "controlled_registration", registration)
                assert api._flush_host_log(1000)
                return object()

            def init(self):
                api._initialize_host_log(25)
                raise RegistrationComplete()

            def close(self):
                events["closed"] = True

        scene._compile = lambda platform, *, native_graph=False: object()
        scene.Worker = LoggedWorker
        try:
            scene._run_pass("a5", 5, artifacts, 1, 0, 1, 2500, recovery=False)
        except RegistrationComplete:
            pass
        else:
            raise AssertionError("the controlled Worker did not reach registration/init")
        # Binding here models the later output-prefix binding if registration was missed.
        directory = api._bind_host_log_session_directory()
        assert api._native_emit_host_log(25, "controlled_tail", "registration route finished")
        row = scene._retain_completion_proof(artifacts, "registration-route", [], failed=False)
        raw = (artifacts / row["log"]).read_text()
        events.update(pid=os.getpid(), snapshot=row, raw=raw)
        print(json.dumps(events), flush=True)
        assert registration in raw, "the real native logger left registration only on stderr"
        assert events["bound_at_construction"] == directory
        assert events["closed"]
        assert row["host_log_complete"] and row["pid"] == os.getpid()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(native.__file__), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Callable registration: device=5 runner=0x1234 cid=0" not in result.stderr


def test_resident_log_bind_failure_precedes_worker_creation(native, monkeypatch, tmp_path):
    events = []

    def refuse_binding():
        events.append("bind")
        raise RuntimeError("controlled host-log binding refused")

    def create_worker(spec, *, platform, runtime):
        pytest.fail("a Worker was created before the diagnostic sink was bound")

    monkeypatch.setattr(native, "_compile", lambda platform, *, native_graph=False: events.append("compile"))
    monkeypatch.setattr(native._task_interface, "_bind_host_log_session_directory", refuse_binding)
    monkeypatch.setattr(native, "Worker", create_worker)
    with pytest.raises(RuntimeError, match="controlled host-log binding refused"):
        native._run_pass("a5", 5, tmp_path, 1, 0, 1, 2500, recovery=False)
    assert events == ["compile", "bind"]


def _calendar_capture(inv=2, *, returned=True, failed=False, pid=None):
    start, end = 100, 2_500_000_100
    kernel_end = {
        "kind": "kernel_end",
        "task_id": 0,
        "worker_id": 0,
        "cluster_index": 0,
        "cluster_lane": 0,
        "block_index": 0,
        "block_count": 1,
        "cycles": end,
        "dispatch_cycles": start,
        "kernel_start_cycles": start,
        "finish_cycles": end,
    }
    return {
        "metadata": {
            "runtime": "host_build_graph",
            "scheduler_model": "calendar",
            "clock_freq_hz": 1_000_000_000,
            "collection": {
                "host_invocation": {"pid": os.getpid() if pid is None else pid, "inv": inv},
                "execution_end": {"sequence": 100 + inv, "status": -100 if failed else 0},
                "verdict": "partial_cut_unknown" if failed else "published",
            },
        },
        "aicore_tasks": [[0, 0, 0, start, end, 0, 0, 1]],
        "calendar_task_events": {
            "records": [kernel_end if returned else {**kernel_end, "kind": "ready", "cycles": start}],
            "boundary_records": [],
            "dropped": 0,
            "unmatched_deferred_updates": 0,
            "folded_task_ids": [],
            "inline_completed_task_ids": [],
        },
        "aicpu_lifecycle_records": [
            {
                "aicpu_thread_id": thread,
                "observe_start_cycles": 1000 if thread == 1 else 0,
                "observe_end_cycles": end if thread == 1 else 0,
                "sinks_observed_cycles": 0,
            }
            for thread in (0, 1)
        ],
    }


@pytest.mark.parametrize("damage", (None, "wrong_block", "missing_retire"))
def test_completed_calendar_capture_requires_retirement(native, damage):
    raw = _calendar_capture()
    events = raw["calendar_task_events"]["records"]
    if damage != "missing_retire":
        events.append({**events[0], "kind": "local_retired", "block_index": 1 if damage == "wrong_block" else 0})
    if damage is None:
        native._check_successful_capture(raw)
    else:
        with pytest.raises(AssertionError):
            native._check_successful_capture(raw)


def test_nonreturning_probe_is_hardware_only_and_covers_each_executing_lane(native):
    test = native.test_nonreturning_kernel_timeout_keeps_failed_run_contained
    platforms = [mark.args[0] for mark in test.pytestmark if mark.name == "platforms"]
    assert platforms == [["a5"]]
    shapes = [mark.args[1] for mark in test.pytestmark if mark.name == "parametrize"]
    assert len(shapes) == 1
    assert sorted(shapes[0]) == [(mask, lane) for mask in range(1, 8) for lane in range(3) if mask & (1 << lane)]
    assert [mark.args[0] for mark in test.pytestmark if mark.name == "manual"] == [["a5"]]


@pytest.mark.parametrize("returned", (False, True))
def test_current_nonreturning_capture_requires_no_kernel_return(native, returned):
    raw = _calendar_capture(returned=returned)
    if returned:
        with pytest.raises(AssertionError, match="non-returning kernel"):
            native._check_failed_capture(raw, 0, 1, 1, 0, nonreturning=True)
    else:
        native._check_failed_capture(raw, 0, 1, 1, 0, nonreturning=True)


@pytest.mark.parametrize(
    "corruption", ("duplicate", "missing_return", "wrong_n", "guard", "consumer", "inactive", "padding")
)
def test_failed_output_checks_return_writes_and_untouched_successor(native, corruption):
    records = torch.zeros((4, 16), dtype=torch.int64)
    for lane in (0, 1):
        records[lane, :2] = 1
        records[lane, 8:14] = torch.tensor([1, 1, lane + 1, 1, 100, 200])
    values = [records.flatten(), torch.zeros(16, dtype=torch.int64)]
    native._check_output(values, 1, 1, 3, failed=True, successor_returned=False)
    if corruption == "duplicate":
        records[0, 0] = 2
    elif corruption == "missing_return":
        records[0, 1] = 0
    elif corruption == "wrong_n":
        records[0, 9] = 2
    elif corruption == "guard":
        records[3, 0] = 1
    elif corruption == "consumer":
        values[1][0] = 2
    elif corruption == "inactive":
        records[2, 0] = 1
    else:
        records[0, 14] = 1
    with pytest.raises(AssertionError):
        native._check_output(values, 1, 1, 3, failed=True, successor_returned=False)


@pytest.mark.parametrize("recovery", (False, True))
@pytest.mark.parametrize("native_graph", (False, True))
def test_unexpected_healthy_failure_preserves_error_and_closes_worker(
    native, monkeypatch, tmp_path, recovery, native_graph
):
    class FailingWorker:
        closed = False

        def __init__(self, spec, *, platform, runtime):
            pass

        def register(self, callable_obj):
            return object()

        def init(self):
            pass

        def device_memory(self):
            return SimpleNamespace(malloc=lambda size: object(), free=self._free)

        scheduler_mode_publish_count = 0

        def run(self, *args):
            raise RuntimeError("unexpected healthy-pass timeout")

        def _free(self, buffer):
            pytest.fail("failed run still borrows the buffer")

        def close(self):
            FailingWorker.closed = True

    monkeypatch.setattr(native, "Worker", FailingWorker)
    monkeypatch.setattr(native, "_compile", lambda platform, **kwargs: object())
    monkeypatch.setattr(native, "_args", lambda *args: object())
    with pytest.raises(RuntimeError, match="unexpected healthy-pass timeout"):
        native._run_pass("a5sim", 0, tmp_path, 7, 0, 257, 2500, recovery=recovery, native_graph=native_graph)
    assert FailingWorker.closed


@pytest.mark.parametrize("platform", ("a5sim", "a5"))
@pytest.mark.parametrize("stall_ms", (2500, -1))
def test_failure_budget_keeps_simulation_headroom_and_fault_injection(
    native, monkeypatch, tmp_path, platform, stall_ms
):
    calls = []

    def run_pass(platform, device_id, artifacts, mask, lane, blocks, stall_ms, *args, **kwargs):
        calls.append((int(os.environ["SIMPLER_SCHEDULER_TIMEOUT_MS"]), stall_ms))
        return []

    monkeypatch.setattr(native, "_ROOT", tmp_path)
    monkeypatch.setattr(native, "_run_pass", run_pass)
    monkeypatch.setattr(native, "_recovery_pass", run_pass)
    native._exercise_failure(platform, [0], 7, 0, 257, monkeypatch, stall_ms)
    assert len(calls) == 2 and calls[0] == calls[1]
    timeout_ms, duration = calls[0]
    if platform == "a5sim":
        assert timeout_ms >= 10000
    else:
        assert timeout_ms == 2000
    if stall_ms < 0:
        assert duration == -1
    else:
        assert duration >= timeout_ms * 5 // 4


@pytest.mark.parametrize("platform", ("a5sim", "a5"))
def test_native_graph_failure_budget_covers_failure_and_recovery(native, monkeypatch, tmp_path, platform):
    calls = []

    def run_pass(platform, device_id, artifacts, mask, lane, blocks, stall_ms, *, recovery, native_graph):
        assert native_graph
        calls.append((int(os.environ["SIMPLER_SCHEDULER_TIMEOUT_MS"]), stall_ms, recovery))
        return []

    def recover_in_subprocess(command, **kwargs):
        run_pass(**json.loads(command[-1]))
        return SimpleNamespace(returncode=0, stdout=native._RECOVERY_MARKER + "[]", stderr="")

    monkeypatch.setattr(native, "_ROOT", tmp_path)
    monkeypatch.setattr(native, "_run_pass", run_pass)
    monkeypatch.setattr(native.subprocess, "run", recover_in_subprocess)
    native.test_native_graph_failure_does_not_release_exit(platform, [0], 7, 2, monkeypatch)
    assert len(calls) == 2 and calls[0][:2] == calls[1][:2]
    assert [call[2] for call in calls] == [False, True]
    timeout_ms, duration, _ = calls[0]
    assert timeout_ms >= 10000 if platform == "a5sim" else timeout_ms == 2000
    assert duration >= timeout_ms * 5 // 4


def test_failed_capture_checks_the_actual_injected_stall(native):
    raw = _calendar_capture()
    native._check_failed_capture(raw, 0, 1, 7, 0)
    raw["calendar_task_events"]["records"][0]["cycles"] -= 1
    with pytest.raises(AssertionError):
        native._check_failed_capture(raw, 0, 1, 7, 0)


@pytest.mark.parametrize(
    "completed,early,error",
    [(False, False, "unfinished input"), (True, True, "before its inputs finished"), (True, False, None)],
)
def test_bounded_failure_successor_requires_completed_inputs(native, completed, early, error):
    raw = _calendar_capture()
    events = raw["calendar_task_events"]["records"]
    root = events[0]
    if completed:
        events.extend({**root, "cluster_lane": lane} for lane in (1, 2))
    start = root["finish_cycles"] - int(early)
    events.append({**root, "task_id": 1, "kernel_start_cycles": start, "finish_cycles": start + 100})
    if error is None:
        assert native._check_failed_capture(raw, 0, 1, 7, 0)
    else:
        with pytest.raises(AssertionError, match=error):
            native._check_failed_capture(raw, 0, 1, 7, 0)


@pytest.mark.parametrize("platform,stall_ms", [("a5sim", 2500), ("a5", 2500), ("a5sim", -1), ("a5", -1)])
def test_returned_sim_fault_releases_only_physically_finished_buffers(
    native, monkeypatch, tmp_path, platform, stall_ms
):
    _check_fault_buffer_policy(native, monkeypatch, tmp_path, platform, stall_ms)


def test_partial_buffer_release_does_not_retry_a_confirmed_free(native, monkeypatch, tmp_path):
    _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5sim", 2500, fail_second_free=True)


@pytest.mark.parametrize(
    "platform,code,damage,expected_error",
    [
        ("a5", 507018, None, None),
        ("a5sim", -100, None, None),
        ("a5", -100, None, AssertionError),
        ("a5", 507011, None, AssertionError),
        ("a5", 507015, None, AssertionError),
        ("a5", 507000, None, AssertionError),
        ("a5", 507046, None, AssertionError),
        ("a5", 0, None, pytest.fail.Exception),
        ("a5sim", 507018, None, AssertionError),
        ("a5", 507018, "missing", FileNotFoundError),
        ("a5", 507018, "invocation", AssertionError),
        ("a5sim", -100, "sequence", AssertionError),
        ("a5sim", -100, "status", AssertionError),
        ("a5", 507018, "metadata", AssertionError),
        ("a5", 507018, "dropped", AssertionError),
        ("a5", 507018, "returned", AssertionError),
        ("a5", 507018, "output", AssertionError),
    ],
)
def test_bounded_fault_requires_strong_error_and_owned_records(
    native, monkeypatch, tmp_path, platform, code, damage, expected_error
):
    # The real scene body and validators run on controlled Worker/file leaves.
    # These records are CPU fixture data, not device fault/stop evidence.
    if expected_error is None:
        _check_fault_buffer_policy(
            native, monkeypatch, tmp_path, platform, 2500, reported_code=code, validate_records=True, damage=damage
        )
    else:
        with pytest.raises(expected_error):
            _check_fault_buffer_policy(
                native,
                monkeypatch,
                tmp_path,
                platform,
                2500,
                reported_code=code,
                validate_records=True,
                damage=damage,
            )


def _check_fault_buffer_policy(
    native,
    monkeypatch,
    tmp_path,
    platform,
    stall_ms,
    *,
    fail_second_free=False,
    reported_code=None,
    validate_records=False,
    damage=None,
    owned_wait_case=None,
):
    events = []
    freed = []
    free_calls = []
    owners = []
    allocations = []
    close_snapshots = []
    original_retain_proof = native._retain_completion_proof

    def retain_proof(artifacts, stage, buffers, **kwargs):
        if stage == "before-close":
            close_snapshots.append(tuple(buffers))
        return original_retain_proof(artifacts, stage, buffers, **kwargs)

    monkeypatch.setattr(native, "_retain_completion_proof", retain_proof)

    class ControlledWorker:
        scheduler_mode_publish_count = 0
        scheduler_runtime_mode = 5
        poisoned = False

        def __init__(self, spec, *, platform, runtime):
            owners.append(self)

        def register(self, callable_obj):
            return object()

        def init(self):
            pass

        def device_memory(self):
            return SimpleNamespace(malloc=self._malloc, free=self._free)

        def committed_device_memory(self):
            return sum(buffer.nbytes for buffer in allocations if buffer not in freed)

        def _malloc(self, size):
            if owned_wait_case is not None:
                buffer = SimpleNamespace(identity=("controlled-owner", size), base=size * 4096, nbytes=size)
            else:
                buffer = object()
            allocations.append(buffer)
            return buffer

        def run(self, handle, duration, config):
            if self.poisoned:
                events.append("poison-refusal")
                raise RuntimeError("poisoned")
            self.scheduler_mode_publish_count += 1
            self.poisoned = duration != 0
            if self.poisoned:
                events.append("run-error")
                code = reported_code
                if code is None:
                    code = 507018 if platform == "a5" and stall_ms > 0 else -100
                if code != 0:
                    if owned_wait_case is not None:
                        raise RuntimeError(owned_wait_case["expected_error"])
                    raise RuntimeError(f"finalize_native_run failed with code {code}")
                return
            events.append("healthy")

        def copy_from(self, value, buffer):
            if validate_records:
                if value.numel() == 16:
                    value[0] = 0 if self.poisoned else 3
                else:
                    records = value.view(-1, 16)
                    for lane in range(3):
                        records[lane, :2] = 1
                        records[lane, 8:14] = torch.tensor([1, 1, lane + 1, 1, 100, 200])
                    if self.poisoned and damage == "output":
                        records[-1, 0] = 1
            elif self.poisoned:
                value[0] = 1

        def _free(self, buffer):
            assert "failed-capture" in events and "poison-refusal" in events
            events.append("free")
            free_calls.append(buffer)
            if (owned_wait_case is None and (platform == "a5" or stall_ms < 0)) or (
                owned_wait_case is not None and not owned_wait_case.get("allow_free", True)
            ):
                raise RuntimeError("still in use by a submitted run")
            if fail_second_free and len(free_calls) == 2:
                raise RuntimeError("controlled free refused")
            if owned_wait_case is not None and "free_code" in owned_wait_case:
                if damage == "lost-allocation":
                    freed.append(buffer)
                address = buffer.base + int(damage == "wrong-address")
                raise RuntimeError(
                    f"free: releasing device address {address:#x} failed with code {owned_wait_case['free_code']}"
                )
            freed.append(buffer)

        def close(self):
            events.append("close")

    def capture(prefix):
        owner = owners[0]
        if validate_records and owner.poisoned and damage == "missing":
            raise FileNotFoundError("controlled missing owned capture")
        inv = owner.scheduler_mode_publish_count
        raw = _calendar_capture(
            inv=inv,
            pid=native.os.getpid(),
            returned=not (owner.poisoned and damage == "returned"),
            failed=owner.poisoned,
        )
        collection = raw["metadata"]["collection"]
        if owner.poisoned and damage == "invocation":
            collection["host_invocation"]["inv"] -= 1
        if owner.poisoned and damage == "sequence":
            collection["execution_end"]["sequence"] -= 1
        if owner.poisoned and damage == "status":
            collection["execution_end"]["status"] = 0
        if owner.poisoned and damage == "metadata":
            raw["metadata"]["scheduler_model"] = "unknown"
        if owner.poisoned and damage == "dropped":
            raw["calendar_task_events"]["dropped"] = 1
        return prefix / "capture.json", raw

    if owned_wait_case is not None:
        logs = tmp_path / "owned-host-logs"
        logs.mkdir()
        (logs / f"host.{owned_wait_case['pid']}.log").write_text(owned_wait_case["rows"])
        controlled_os = SimpleNamespace(**vars(os))
        controlled_os.getpid = lambda: owned_wait_case["pid"]
        monkeypatch.setattr(native, "os", controlled_os)
        monkeypatch.setattr(native._task_interface, "_native_host_log_directory", lambda: str(logs))
        monkeypatch.setattr(native._task_interface, "_flush_host_log", lambda _: owned_wait_case.get("flush", True))
        monkeypatch.setattr(
            native._task_interface, "_host_log_pending_records", lambda: owned_wait_case.get("pending", 0)
        )
        monkeypatch.setattr(
            native._task_interface, "_host_log_dropped_records", lambda: owned_wait_case.get("dropped", 0)
        )

    original_capture_check = native._check_failed_capture
    original_output_check = native._check_output

    def failed_capture(*args, **kwargs):
        if validate_records:
            original_capture_check(*args, **kwargs)
        events.append("failed-capture")

    def check_output(*args, **kwargs):
        if validate_records:
            original_output_check(*args, **kwargs)
        events.append("output-checked")

    monkeypatch.setattr(native, "Worker", ControlledWorker)
    monkeypatch.setattr(native, "_compile", lambda platform, *, native_graph=False: object())
    monkeypatch.setattr(native, "_args", lambda *args: args[-1])
    monkeypatch.setattr(native, "_capture", capture)
    monkeypatch.setattr(native, "_check_output", check_output)
    monkeypatch.setattr(native, "_check_failed_capture", failed_capture)
    monkeypatch.setattr(native, "_check_successful_capture", lambda raw: None)
    if fail_second_free:
        with pytest.raises(RuntimeError, match="controlled free refused"):
            native._run_pass(
                platform,
                owned_wait_case["device"] if owned_wait_case else 0,
                tmp_path,
                7,
                0,
                1,
                stall_ms,
                recovery=False,
            )
        assert len(freed) == 1
    elif (
        reported_code != 0
        and not (platform == "a5sim" and stall_ms > 0)
        and (owned_wait_case is None or owned_wait_case.get("unavailable", False))
    ):
        with pytest.raises(pytest.fail.Exception, match="owned RTS last-use evidence unavailable"):
            native._run_pass(
                platform,
                owned_wait_case["device"] if owned_wait_case else 0,
                tmp_path,
                7,
                0,
                1,
                stall_ms,
                recovery=False,
            )
        assert free_calls == freed == []
        assert close_snapshots == [tuple(allocations)]
        assert len(allocations) == 2
        assert events[-1] == "close"
        assert events.index("run-error") < events.index("failed-capture") < events.index("poison-refusal")
        return
    else:
        rows = native._run_pass(
            platform, owned_wait_case["device"] if owned_wait_case else 0, tmp_path, 7, 0, 1, stall_ms, recovery=False
        )
        released = (platform == "a5sim" and stall_ms > 0) or (
            owned_wait_case is not None
            and "free_code" not in owned_wait_case
            and owned_wait_case.get("allow_free", True)
        )
        assert rows[-1]["borrowed_buffers_kept"] is not released
        assert len(freed) == (2 if released else 0)
        if not released:
            assert close_snapshots == [tuple(allocations)]
    assert len(free_calls) == 2 and free_calls[0] is not free_calls[1]
    assert events[-1] == "close"
    assert (
        events.index("run-error")
        < events.index("failed-capture")
        < events.index("poison-refusal")
        < events.index("free")
    )


# Proof rows modelled on CI output with controlled file and flush behavior.
_OWNED_WAIT_CASES = [
    {
        "pid": 3352729,
        "device": 3,
        "stall_ms": 2500,
        "rows": "[mono_ns=1730405513072910][T0x7c3efc7ccb80][TIMING] record_host_orch_callable: "
        "[device_runner_base.cpp:2622] Callable registration: device=3 runner=0xffd9f40 cid=0 "
        "chip_hash=0xe872f4cfc3275442 aicore_image_hash=0xf2a664cc7ea838a0 host_dlopen_count=1\n"
        "[mono_ns=1730405606649755][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=1 hid=0 depth=0 name=chip.run.proof.record ts=1730405606646650 dur=0 "
        "f=0xcbbbe40 e=0xcea1e28 s=0x1399a8e8 role=0 gen=1 disp=0 slot=0\n"
        "[mono_ns=1730405606669845][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=1 hid=0 depth=0 name=chip.run.proof.record ts=1730405606669144 dur=0 "
        "f=0xcbbbe40 e=0xce8e1a8 s=0x13897908 role=1 gen=1 disp=0 slot=0\n"
        "[mono_ns=1730405607216846][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730405607215794 dur=0 "
        "e=0xce8e1a8 rc=0 status_valid=0 status=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730405607219890][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730405607219259 dur=0 "
        "f=0xcbbbe40 e=0xce8e1a8 role=1 gen=1 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730405607222043][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730405607221583 dur=0 "
        "e=0xcea1e28 rc=0 status_valid=0 status=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730405607224908][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730405607224467 dur=0 "
        "f=0xcbbbe40 e=0xcea1e28 role=0 gen=1 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730405609679581][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=1 hid=0 depth=1 name=chip.run.claim_release ts=1730405609678519 dur=501 \n"
        "[mono_ns=1730405609688735][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.borrow_release ts=1730405609685560 dur=0 "
        "ctx=0xffd9f40 borrow=1 gen=1 disp=0 slot=0 run=0 proof=1 keep=0\n"
        "[mono_ns=1730405609704368][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.observe_begin ts=1730405609703587 dur=0 "
        "gen=1 disp=0 slot=0 aicpu=0x13897908 aicore=0x1399a8e8\n"
        "[mono_ns=1730405609712070][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730405609711439 dur=0 "
        "role=AICPU s=0x13897908 rc=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730405609716116][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730405609715615 dur=0 "
        "role=AICore s=0x1399a8e8 rc=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730405609718019][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.observe_return ts=1730405609717518 dur=0 "
        "gen=1 disp=0 slot=0 rc=0 cached=1 physical=1 polled=0 poll=0 retained=1\n"
        "[mono_ns=1730405609731879][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=1 hid=0 depth=0 name=chip.run ts=1730405515303647 dur=94427551 run_id=0 "
        "dispatch_id=0 slot_id=0 generation=1 ctx=0xffd9f40\n"
        "[mono_ns=1730405626233771][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=2 hid=0 depth=0 name=chip.run.proof.record ts=1730405626232739 dur=0 "
        "f=0xcbbbe40 e=0xcea1e28 s=0x1399a8e8 role=0 gen=2 disp=0 slot=0\n"
        "[mono_ns=1730405626249515][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=2 hid=0 depth=0 name=chip.run.proof.record ts=1730405626249024 dur=0 "
        "f=0xcbbbe40 e=0xce8e1a8 s=0x13897908 role=1 gen=2 disp=0 slot=0\n"
        "[mono_ns=1730408134689467][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730408134686643 dur=0 "
        "e=0xce8e1a8 rc=0 status_valid=0 status=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730408134696277][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730408134695356 dur=0 "
        "f=0xcbbbe40 e=0xce8e1a8 role=1 gen=2 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730408134732231][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730408134731680 dur=0 "
        "e=0xcea1e28 rc=0 status_valid=0 status=0 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730408134734094][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730408134733623 dur=0 "
        "f=0xcbbbe40 e=0xcea1e28 role=0 gen=2 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730408137302107][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=2 hid=0 depth=1 name=chip.run.claim_release ts=1730408137300925 dur=571 \n"
        "[mono_ns=1730408137309929][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.borrow_release ts=1730408137307375 dur=0 "
        "ctx=0xffd9f40 borrow=1 gen=2 disp=0 slot=0 run=0 proof=1 keep=0\n"
        "[mono_ns=1730408137324671][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.observe_begin ts=1730408137323910 dur=0 "
        "gen=2 disp=0 slot=0 aicpu=0x13897908 aicore=0x1399a8e8\n"
        "[mono_ns=1730408137493594][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730408137492623 dur=0 "
        "role=AICPU s=0x13897908 rc=507018 timeout_ms=6000 fresh=1\n"
        "[mono_ns=1730408137620765][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=0 hid=0 depth=0 name=chip.run.proof.observe_return ts=1730408137620114 dur=0 "
        "gen=2 disp=0 slot=0 rc=507018 cached=1 physical=1 polled=0 poll=0 retained=1\n"
        "[mono_ns=1730408137667656][T0x7c3efc7ccb80][TIMING] emit_host_span: [STRACE] v=1 pid=3352729 "
        "tid=3352729 inv=2 hid=0 depth=0 name=chip.run ts=1730405625725568 dur=2511941537 run_id=0 "
        "dispatch_id=0 slot_id=0 generation=2 ctx=0xffd9f40\n",
        "expected_error": "finalize_native_run failed with code 507018 (run_id=0 slot=0 generation=2 dispatch_id=0)",
    },
    {
        "pid": 3358189,
        "device": 1,
        "stall_ms": -1,
        "rows": "[mono_ns=1730444803091589][T0x77d7a085ab80][TIMING] record_host_orch_callable: "
        "[device_runner_base.cpp:2622] Callable registration: device=1 runner=0x1fbee240 cid=0 "
        "chip_hash=0xe872f4cfc3275442 aicore_image_hash=0xf2a664cc7ea838a0 host_dlopen_count=1\n"
        "[mono_ns=1730444905612605][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=1 hid=0 depth=0 name=chip.run.proof.record ts=1730444905609200 dur=0 "
        "f=0x1c67e0f0 e=0x1c92f138 s=0x235af758 role=0 gen=1 disp=0 slot=0\n"
        "[mono_ns=1730444905637212][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=1 hid=0 depth=0 name=chip.run.proof.record ts=1730444905636561 dur=0 "
        "f=0x1c67e0f0 e=0x1c91a138 s=0x234ac778 role=1 gen=1 disp=0 slot=0\n"
        "[mono_ns=1730444912023284][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730444912017065 dur=0 "
        "e=0x1c91a138 rc=0 status_valid=0 status=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730444912038707][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730444912037976 dur=0 "
        "f=0x1c67e0f0 e=0x1c91a138 role=1 gen=1 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730444912045888][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730444912045388 dur=0 "
        "e=0x1c92f138 rc=0 status_valid=0 status=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730444912049323][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730444912048833 dur=0 "
        "f=0x1c67e0f0 e=0x1c92f138 role=0 gen=1 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730444915522545][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=1 hid=0 depth=1 name=chip.run.claim_release ts=1730444915521333 dur=641 \n"
        "[mono_ns=1730444915537538][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.borrow_release ts=1730444915534553 dur=0 "
        "ctx=0x1fbee240 borrow=1 gen=1 disp=0 slot=0 run=0 proof=1 keep=0\n"
        "[mono_ns=1730444915572811][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.observe_begin ts=1730444915571909 dur=0 "
        "gen=1 disp=0 slot=0 aicpu=0x234ac778 aicore=0x235af758\n"
        "[mono_ns=1730444915581824][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730444915581213 dur=0 "
        "role=AICPU s=0x234ac778 rc=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730444915586221][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730444915585780 dur=0 "
        "role=AICore s=0x235af758 rc=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730444915588444][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.observe_return ts=1730444915587943 dur=0 "
        "gen=1 disp=0 slot=0 rc=0 cached=1 physical=1 polled=0 poll=0 retained=1\n"
        "[mono_ns=1730444915607573][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=1 hid=0 depth=0 name=chip.run ts=1730444804476037 dur=111130775 run_id=0 "
        "dispatch_id=0 slot_id=0 generation=1 ctx=0x1fbee240\n"
        "[mono_ns=1730444926986287][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=2 hid=0 depth=0 name=chip.run.proof.record ts=1730444926985015 dur=0 "
        "f=0x1c67e0f0 e=0x1c92f138 s=0x235af758 role=0 gen=2 disp=0 slot=0\n"
        "[mono_ns=1730444927014679][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=2 hid=0 depth=0 name=chip.run.proof.record ts=1730444927014118 dur=0 "
        "f=0x1c67e0f0 e=0x1c91a138 s=0x234ac778 role=1 gen=2 disp=0 slot=0\n"
        "[mono_ns=1730447935142016][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730447935134244 dur=0 "
        "e=0x1c91a138 rc=0 status_valid=0 status=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730447935153984][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730447935153033 dur=0 "
        "f=0x1c67e0f0 e=0x1c91a138 role=1 gen=2 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730449225709528][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.event_wait ts=1730449225704801 dur=0 "
        "e=0x1c92f138 rc=0 status_valid=0 status=0 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730449225722577][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.consume ts=1730449225721776 dur=0 "
        "f=0x1c67e0f0 e=0x1c92f138 role=0 gen=2 disp=0 slot=0 op=wait rc=0 c=1 cache=0 owner=1\n"
        "[mono_ns=1730449229187036][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=2 hid=0 depth=1 name=chip.run.claim_release ts=1730449229185343 dur=982 \n"
        "[mono_ns=1730449229201057][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.borrow_release ts=1730449229197672 dur=0 "
        "ctx=0x1fbee240 borrow=1 gen=2 disp=0 slot=0 run=0 proof=1 keep=0\n"
        "[mono_ns=1730449229235609][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.observe_begin ts=1730449229234797 dur=0 "
        "gen=2 disp=0 slot=0 aicpu=0x234ac778 aicore=0x235af758\n"
        "[mono_ns=1730449229406655][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.stream_wait ts=1730449229405534 dur=0 "
        "role=AICPU s=0x234ac778 rc=507018 timeout_ms=4000 fresh=1\n"
        "[mono_ns=1730449229561027][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=0 hid=0 depth=0 name=chip.run.proof.observe_return ts=1730449229560346 dur=0 "
        "gen=2 disp=0 slot=0 rc=507018 cached=1 physical=1 polled=0 poll=0 retained=1\n"
        "[mono_ns=1730449229697151][T0x77d7a085ab80][TIMING] emit_host_span: [STRACE] v=1 pid=3358189 "
        "tid=3358189 inv=2 hid=0 depth=0 name=chip.run ts=1730444926051113 dur=4303645347 run_id=0 "
        "dispatch_id=0 slot_id=0 generation=2 ctx=0x1fbee240\n",
        "expected_error": "finalize_native_run failed with code 507018 (run_id=0 slot=0 generation=2 dispatch_id=0)",
    },
]


def test_nonreturning_accepts_stream_timeout_at_wait(native):
    error = RuntimeError("wait_native_run_completion failed with code 507046")
    assert native._checked_failure_code(error, "a5", nonreturning=True) == 507046


@pytest.mark.parametrize("code", [507047, 5070460])
def test_nonreturning_rejects_unexpected_wait_code(native, monkeypatch, tmp_path, code):
    case = _OWNED_WAIT_CASES[1]
    error = f"wait_native_run_completion failed with code {code} (run_id=0 slot=0 generation=2 dispatch_id=0)"
    with pytest.raises(AssertionError, match=f"failed with code {code}"):
        _check_fault_buffer_policy(
            native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case={**case, "expected_error": error}
        )


@pytest.mark.parametrize(
    "case,code",
    [
        pytest.param(_OWNED_WAIT_CASES[0], 507018, id="bounded"),
        *[pytest.param(_OWNED_WAIT_CASES[1], code, id=f"nonreturning-{code}") for code in (507000, 507018, 507046)],
    ],
)
def test_fatal_a5_retains_storage_despite_completed_borrows(native, monkeypatch, tmp_path, case, code):
    error = case["expected_error"].replace("507018", str(code))
    fault = {
        **case,
        "expected_error": error,
        "rows": case["rows"].replace("rc=507018", f"rc={code}"),
        "free_code": -1000,
    }
    _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case=fault)
    before = json.loads((tmp_path / "proof-after-close.json").read_text())
    assert before["close_returned"] and before["free_outcome"] == "refused"
    assert len(before["buffers"]) == 2
    recovery = native._retain_completion_proof(tmp_path, "after-close", [], failed=False, call={"recovery": True})
    assert recovery["log"] != before["log"]
    assert json.loads((tmp_path / "proof-after-close.json").read_text()) == before


@pytest.mark.parametrize(
    "damage,expected",
    [
        ("wrong-address", r"^unexpected free refusal: expected .* -1000.*got .* -1000"),
        ("wrong-code", r"^unexpected free refusal: expected .* -1000.*got .* -1003"),
        ("lost-allocation", "refused free changed committed storage"),
    ],
)
def test_fatal_a5_requires_exact_refusal_and_preserved_storage(native, monkeypatch, tmp_path, damage, expected):
    case = {**_OWNED_WAIT_CASES[0], "free_code": -1003 if damage == "wrong-code" else -1000}
    with pytest.raises(AssertionError, match=expected):
        _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5", 2500, owned_wait_case=case, damage=damage)


def _damaged_wait_case(damage):
    case = copy.deepcopy(_OWNED_WAIT_CASES[0])
    case["allow_free"] = False
    case["unavailable"] = True
    rows = case["rows"].splitlines()
    index = next(i for i, row in enumerate(rows) if "name=chip.run.proof.consume " in row and "gen=2 " in row)
    if damage == "missing":
        rows.pop(index)
    elif damage == "pending":
        rows[index - 1] = rows[index - 1].replace("rc=0 ", "rc=507018 ")
    elif damage == "foreign-pid":
        rows[index] = rows[index].replace(f"pid={case['pid']} ", f"pid={case['pid'] + 1} ")
    elif damage == "foreign-generation":
        rows[index] = rows[index].replace("gen=2 ", "gen=99 ")
    elif damage == "foreign-fence":
        fields = dict(word.split("=", 1) for word in rows[index].split() if "=" in word)
        rows[index] = rows[index].replace("f=" + fields["f"], "f=0x1")
    elif damage == "foreign-context":
        i = next(i for i, row in enumerate(rows) if "name=chip.run.borrow_release " in row and "gen=2 " in row)
        fields = dict(word.split("=", 1) for word in rows[i].split() if "=" in word)
        rows[i] = rows[i].replace("ctx=" + fields["ctx"], "ctx=0x1")
    elif damage == "owner-query":
        rows[index] = rows[index].replace("owner=1", "owner=0")
    elif damage == "cached":
        rows[index] = rows[index].replace("cache=0 ", "cache=3 ")
    elif damage == "not-fresh":
        rows[index - 1] = rows[index - 1].replace("fresh=1", "fresh=0")
    elif damage == "duplicate":
        rows.insert(index + 1, rows[index])
    elif damage == "registration":
        rows = [row for row in rows if "Callable registration:" not in row]
    elif damage == "invalid":
        rows[index] = rows[index].replace("name=chip.run.proof.consume", "name=chip.run.proof.invalid")
    elif damage == "rebound":
        record = next(row for row in rows if "name=chip.run.proof.record " in row and "gen=2 " in row)
        i = next(i for i, row in enumerate(rows) if "name=chip.run.borrow_release " in row and "gen=2 " in row)
        rows.insert(i, record.replace("gen=2 ", "gen=99 "))
    elif damage in ("dropped", "pending-records", "flush"):
        case[{"dropped": "dropped", "pending-records": "pending", "flush": "flush"}[damage]] = (
            False if damage == "flush" else 1
        )
    else:
        raise AssertionError(damage)
    case["rows"] = "\n".join(rows) + "\n"
    return case


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "pending",
        "foreign-pid",
        "foreign-generation",
        "foreign-fence",
        "foreign-context",
        "owner-query",
        "cached",
        "not-fresh",
        "duplicate",
        "registration",
        "invalid",
        "rebound",
        "dropped",
        "pending-records",
        "flush",
    ],
)
def test_unavailable_rts_wait_evidence_fails_qualification_before_free(native, monkeypatch, tmp_path, damage):
    case = _damaged_wait_case(damage)
    _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case=case)


@pytest.mark.parametrize("allow_free", [False, True])
def test_unavailable_logs_do_not_determine_runtime_free_policy(native, monkeypatch, tmp_path, allow_free):
    case = _damaged_wait_case("missing")
    case["allow_free"] = allow_free
    _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case=case)


def test_fatal_a5_rejects_successful_individual_free(native, monkeypatch, tmp_path):
    case = _OWNED_WAIT_CASES[0]
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _check_fault_buffer_policy(native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case=case)


@pytest.mark.parametrize("fail_second_free", [False, True])
def test_nonfatal_completed_wait_releases_each_buffer_once(native, monkeypatch, tmp_path, fail_second_free):
    case = copy.deepcopy(_OWNED_WAIT_CASES[1])
    case["expected_error"] = case["expected_error"].replace("507018", "-100")
    case["rows"] = case["rows"].replace("rc=507018", "rc=0")
    _check_fault_buffer_policy(
        native, monkeypatch, tmp_path, "a5", case["stall_ms"], owned_wait_case=case, fail_second_free=fail_second_free
    )
