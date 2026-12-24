# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the early-enqueue scenes' child-log readers with controlled CPU inputs.

Receipts arrive before device work intervals and native roots. Dispatch IDs and
slots are local to each child, and reused slots can have many invocations.
Only complete, matching evidence can establish early enqueue and execution order.
"""

import ast
import contextlib
import importlib.util
import json
import mmap
import os
import socket
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id

from simpler_setup.tools.strace_timing import NativeOverlapError, parse_spans
from tests.st import early_enqueue_evidence as evidence
from tests.st.a2a3.tensormap_and_ringbuffer.dfx_joined_launch.control import UnsettledSubmission, gated_refill
from tests.st.admission_probes import ReuseEvidence, wait_for_first_release
from tests.ut.py.hardware.test_worker_caller_stream import _check_joined_launch

_SUITES = {
    "a2a3_tmr": "st/a2a3/tensormap_and_ringbuffer/early_enqueue/test_early_enqueue.py",
    "a5_tmr": "st/a5/tensormap_and_ringbuffer/early_enqueue/test_early_enqueue.py",
}

_PREDECESSOR = (1, 0)
_SUCCESSOR = (2, 1)
_PAIR = (_PREDECESSOR, _SUCCESSOR)

_REFILL_SUITES = {
    "a2a3_tmr": ("st/a2a3/tensormap_and_ringbuffer/test_dfx_joined_launch_attribution.py", 64),
    "a2a3_hbg": ("st/a2a3/host_build_graph/test_dfx_joined_launch_attribution.py", 513),
    "a5_tmr": ("st/a5/tensormap_and_ringbuffer/test_dfx_joined_launch_attribution.py", 64),
    "a5_hbg": ("st/a5/host_build_graph/test_dfx_joined_launch_attribution.py", 513),
}


def _refill_scene_body(relative_path):
    """Load the actual consumer and reader without importing a native runtime.

    Execution and diagnostic leaves below are controlled CPU models. The submit/wait loop,
    full-tile checks and final reuse/join assertions are the scene's unmodified AST.
    """
    import torch  # noqa: PLC0415

    path = Path(__file__).resolve().parents[2] / relative_path
    source = ast.parse(path.read_text())
    constants = {
        "SIZE",
        "DTYPE",
        "_SPIN_ITERS",
        "_REFILL_INPUT_VALUES",
        "_CHAIN_LENGTH",
        "_JOIN_SPAN",
        "_OWNER_ARTIFACTS",
    }
    functions = {
        "_golden",
        "_attributes",
        "_join_records",
        "_established_pairs",
        "_find_artifacts",
        "_assert_ordered_ends",
    }
    methods = {"_refill_owns_its_records", "_drain"}
    nodes = []
    for node in source.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "_ChildTrace":
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "TestDfxJoinedLaunchAttribution":
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name in methods:
                    nodes.append(member)
                elif isinstance(member, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "DEVICE_OWNERS" for target in member.targets
                ):
                    nodes.append(member)
    namespace = {"torch": torch, "contextlib": contextlib, "Path": Path}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("name", sorted(_REFILL_SUITES))
@pytest.mark.parametrize("fail_at_flush", [False, True])
def test_dfx_refill_offers_successors_before_strong_observation(name, tmp_path, fail_at_flush):
    """A stream observer can finish later executions without observing their own results.

    Two physical credits admit new work independently of retained semantic results. Waiting
    on an old, unobserved handle drains whatever is currently on that shared stream; it does
    not become a no-op merely because another handle's wait finished its physical execution.
    The records here model that ordering, never hardware or SDK support.
    """
    relative_path, additions = _REFILL_SUITES[name]
    scene = _refill_scene_body(relative_path)
    torch = scene["torch"]
    jobs, events, spans, tiles = [], [], [], []
    gates = []
    generations = [0, 0]
    tensor_refs = []

    def tracked_frombuffer(*args, **kwargs):
        tensor = torch.frombuffer(*args, **kwargs)
        tensor_refs.append(weakref.ref(tensor))
        return tensor

    owner_patterns = {
        owner: pattern.replace("*", "1")
        for owner, pattern in scene["_OWNER_ARTIFACTS"].items()
        if owner in scene["DEVICE_OWNERS"]
    }

    def views(buffers):
        return [torch.frombuffer(buffer.shm.buf, dtype=scene["DTYPE"], count=16384) for buffer in buffers]

    def retire(job):
        job.ended = True
        events.append(("physical_end", job.epoch))

    class Gate:
        def __init__(self, _prefix):
            self.index = len(gates)
            self.address = self.index + 1
            gates.append(self)

        def wait_entered(self, _timeout):
            assert self.index < len(jobs) and not jobs[self.index].ended
            events.append(("entered", self.index + 1))

        def verify(self, identity):
            assert identity["run_id"] == self.index + 1

        def release(self):
            if self.index < len(jobs) and not jobs[self.index].ended:
                retire(jobs[self.index])
            events.append(("release", self.index + 1))

        def close(self):
            assert self.index >= len(jobs) or jobs[self.index].ended

    def observe(job):
        events.append(("wait", job.epoch))
        if job.observed:
            return
        # The strong observer waits for the currently offered stream suffix, but delivers
        # only this handle's result. A later handle still owes its own strong observation.
        for pending in jobs:
            if not pending.ended:
                retire(pending)
        a, b, output = views(job.buffers)
        value = (5, 11, 17, 23, 29, 35)[job.epoch - 1]
        assert torch.all(a == value) and torch.all(b == value + 1)
        output.fill_(value + additions * (value + 1))
        job.observed = True

    def submit(_worker, buffers, prefix, *scalars):
        if name == "a2a3_tmr":
            assert not scalars
        else:
            assert scalars == (scene["_SPIN_ITERS"],)
        live = [job for job in jobs if not job.ended]
        if len(live) == 2:
            retire(live.pop(0))
        free_slot = next(slot for slot in range(2) if all(job.slot != slot for job in live))
        generations[free_slot] += 1
        job = SimpleNamespace(
            epoch=len(jobs) + 1,
            slot=free_slot,
            generation=generations[free_slot],
            prefix=prefix,
            buffers=buffers,
            ended=False,
            observed=False,
        )
        if live:
            spans.append(
                SimpleNamespace(
                    name=scene["_JOIN_SPAN"],
                    inv=500 + job.epoch,
                    pid=4242,
                    attrs=(
                        f"p_inv={500 + live[-1].epoch} p_disp={live[-1].epoch} p_slot={live[-1].slot} "
                        f"s_disp={job.epoch} s_slot={job.slot} observed=1 unfired=1 rc=0"
                    ),
                )
            )
        jobs.append(job)
        prefix.mkdir(parents=True, exist_ok=True)
        (prefix / "dispatch_identity.json").write_text(
            json.dumps(
                {
                    "run_id": job.epoch,
                    "host_pid": 4242,
                    "owner_instance_id": "controlled-owner",
                    "endpoint_dispatch_id": job.epoch,
                    "pipeline_slot": job.slot,
                    "pipeline_generation": job.generation,
                    "task_slot": job.epoch - 1,
                    "group_index": 0,
                    "group_size": 1,
                }
            )
        )
        events.append(("submit", job.epoch))
        return SimpleNamespace(_run_id=job.epoch, wait=lambda: observe(job))

    def flush():
        assert len(jobs) == 6 and all(job.observed for job in jobs)
        events.append(("flush", len(jobs)))
        if fail_at_flush:
            raise RuntimeError("injected diagnostic failure")
        for job in jobs:
            for pattern in owner_patterns.values():
                artifact = job.prefix / pattern
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.touch()

    def attributed(prefix, index, _simulated, _what, *, input_value):
        job = jobs[index]
        assert prefix == job.prefix and input_value == (5, 11, 17, 23, 29, 35)[index]
        return {
            "execution_end": {"sequence": 101 + index, "start_cycle": 10 * index + 1, "end_cycle": 10 * index + 9},
            "run_id": job.epoch,
            "owner_instance_id": "controlled-owner",
            "host_pid": 4242,
            "pipeline_slot": job.slot,
            "pipeline_generation": job.generation,
            "endpoint_dispatch_id": job.epoch,
        }

    def allclose(actual, expected, **kwargs):
        assert actual.numel() == expected.numel() == 16384
        tiles.append(actual.numel())
        return torch.allclose(actual, expected, **kwargs)

    class Fifo:
        @property
        def _active_run_id(self):
            assert len(jobs) == 2 and not jobs[1].ended
            if not jobs[0].ended:
                retire(jobs[0])
                return 1
            events.append(("credit", 1))
            return 2

    scene.update(
        wait_for_first_release=wait_for_first_release,
        torch=SimpleNamespace(frombuffer=tracked_frombuffer, allclose=allclose),
        gated_refill=gated_refill,
        UnsettledSubmission=UnsettledSubmission,
    )

    def activated(run_id, _timeout):
        job = jobs[run_id - 1]
        return {
            "pid": 4242,
            "identity": [run_id, job.slot, job.generation, run_id, run_id - 1, 0, 1],
            "activated": 1,
            "launched": 1,
        }

    trace = SimpleNamespace(
        _paths={4242: None}, spans=lambda: spans, await_activation=activated, await_launch=activated
    )
    case = SimpleNamespace(
        _notify=SimpleNamespace(gate=Gate),
        RTOL=0,
        ATOL=0,
        _diagnostic_config=lambda prefix, **_kwargs: prefix,
        _submit=submit,
        _drain=scene["_drain"].__func__,
        _checked_owners=lambda: list(owner_patterns),
        _assert_one_run_owns_this_namespace=attributed,
        _wait_for_both_runs=lambda *_args, **_kwargs: spans,
    )
    worker = SimpleNamespace(
        _orch=SimpleNamespace(_o=Fifo()),
        _config={"device_ids": [0]},
        create_buffer=lambda nbytes: SimpleNamespace(shm=SimpleNamespace(buf=bytearray(nbytes))),
        flush_diagnostics=flush,
    )
    if fail_at_flush:
        with pytest.raises(RuntimeError, match="injected diagnostic failure") as failure:
            scene["_refill_owns_its_records"](case, worker, tmp_path / name, False, trace)
        assert failure.value.__traceback__ is not None
        assert not any(ref() is not None for ref in tensor_refs), "traceback retained CPU tensor exports"
        return
    try:
        scene["_refill_owns_its_records"](case, worker, tmp_path / name, False, trace)
    except AssertionError as error:
        pytest.fail(f"{error}\ncontrolled two-credit/strong-observer events: {events}")
    assert events.index(("physical_end", 1)) < events.index(("credit", 1)) < events.index(("submit", 3))
    assert tiles == [16384] * 6
    assert events.index(("submit", 6)) < events.index(("wait", 1))
    assert [epoch for event, epoch in events if event == "wait"] == list(range(1, 7))
    if gates:
        for epoch in range(1, len(gates) + 1):
            assert events.index(("submit", epoch + 1)) < events.index(("release", epoch))
            assert events.index(("release", epoch)) < events.index(("wait", 1))


def _load_suite(name, relative_path, monkeypatch):
    """One early-enqueue scene module, loaded by path.

    By path rather than by import, so this does not depend on the scene tree being an importable
    package, and under a private module name so the ``SceneTestCase`` classes it defines are not
    reachable for collection from this lane.
    """
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(f"_evidence_reader_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("wrong_output", [False, True])
def test_hbg_control_refusal_traceback_does_not_pin_host_views(monkeypatch, wrong_output):
    import torch  # noqa: PLC0415

    module = _load_suite("a5_hbg", "st/a5/host_build_graph/early_enqueue/test_early_enqueue.py", monkeypatch)
    case = module.TestA5ThreeRunCapacity()
    buffers, errors = [], []
    owner = mint_owner_instance_id()

    def create_buffer(size):
        buffer = create_host_shared_buffer(size, owner, len(buffers) + 1)
        buffers.append(buffer)
        return buffer

    def copy_from(buffer, device):
        torch.frombuffer(buffer.shm.buf, dtype=torch.float32).copy_(device)

    class Handle:
        def __init__(self, source, control, target):
            self.source, self.control, self.target = source, control, target
            self.error = RuntimeError("prepare_native_run failed") if isinstance(control, torch.Tensor) else None
            if self.error is not None:
                errors.append(self.error)

        def wait(self):
            if self.error is not None:
                raise self.error
            source = torch.frombuffer(self.source.shm.buf, dtype=torch.float32)
            control = torch.frombuffer(self.control.shm.buf, dtype=torch.float32)
            self.target.copy_(case._link(source, control))
            if wrong_output:
                self.target[-1] += 1

    monkeypatch.setattr(case, "_require_three_sets", lambda *_: None)
    monkeypatch.setattr(
        case, "_submit_link", lambda _worker, source, control, target, *_a, **_kw: Handle(source, control, target)
    )
    monkeypatch.setattr(module, "_RunTrace", lambda *_: None)
    monkeypatch.setattr(module, "_await_child_log_line", lambda *_: "require_host_tensor refused DEVICE")
    memory = SimpleNamespace(malloc=lambda nbytes: torch.empty(nbytes // 4, dtype=torch.float32), free=lambda *_: None)
    worker = SimpleNamespace(
        create_buffer=create_buffer,
        device_memory=lambda *, worker_id: memory,
        copy_from=copy_from,
    )
    try:
        if wrong_output:
            with pytest.raises(AssertionError, match="predecessor's own result"):
                case.test_a_device_control_tensor_is_refused_until_it_is_copied_to_the_host("a5", worker)
        else:
            case.test_a_device_control_tensor_is_refused_until_it_is_copied_to_the_host("a5", worker)
        assert errors and errors[0].__traceback__ is not None
        for buffer in buffers:
            buffer.close()
    finally:
        for error in errors:
            error.__traceback__ = None
        for buffer in buffers:
            buffer.close()


def _controlled_stream_fault_case(
    scene,
    monkeypatch,
    tmp_path,
    *,
    alter_log=None,
    alter_error=None,
    wrong_success_output=False,
    fatal_succeeds=False,
    missing_frame=False,
    fault_index=None,
):
    """Actual scene/reader with synthetic transport, native log and stream outcomes.

    No native or SDK execution occurs here. A real hardware run must supply these records from
    its own child. The controlled parent snapshots and error strings preserve their full identity
    so the actual scene cannot qualify a foreign or merely poisoned error by accident.
    """
    arch = scene.split("_", 1)[0]
    wide = scene.endswith("wide")
    module = _load_suite(f"fault_{scene}", _SUITES[f"{arch}_tmr"], monkeypatch)
    name = (
        "TestA5TmrWideFailureAttribution"
        if wide
        else ("TestA2a3TmrEarlyEnqueueErrorAttribution" if arch == "a2a3" else "TestA5TmrEarlyEnqueueErrorAttribution")
    )
    case = object.__new__(getattr(module, name))
    count = 5 if wide else 2
    original = (1 if wide else 0) if fault_index is None else fault_index
    pid, device = 4242, 2
    directory = tmp_path / "child-logs"
    directory.mkdir()
    log = directory / f"host.{pid}.log"
    log.touch()
    submitted, waited, snapshots, trackers, sampler_events = [], [], [], [], []

    def identity(index):
        return (index + 1, index if wide else index % 2, 1, index + 1, index + 1, 0, 1)

    def append(text):
        with log.open("a") as stream:
            stream.write(text + "\n")

    def span(index, name, attrs):
        return f"[STRACE] v=1 pid={pid} tid={pid} inv={100 + index} hid=abc depth=0 name={name} ts=100 dur=1 {attrs}"

    def error():
        run, slot, generation, dispatch, *_ = identity(original)
        return (
            f"chip run lane is poisoned: finalize_native_run failed with code 507018 "
            f"(run_id={run} slot={slot} generation={generation} dispatch_id={dispatch})"
        )

    class Buffer:
        def __init__(self, nbytes):
            self.shm = SimpleNamespace(buf=memoryview(bytearray(nbytes)))

    class Handle:
        def __init__(self, index, buffers):
            self.index, self.buffers = index, buffers

        def wait(self):
            waited.append(self.index)
            if self.index < original:
                views = [module.torch.frombuffer(b.shm.buf, dtype=module.torch.float32) for b in self.buffers]
                views[2].copy_(views[0] + 64 * views[1])
                if wrong_success_output:
                    views[2][-1] += 1
                return
            if self.index == original:
                _run, slot, generation, dispatch, *_ = identity(original)
                append(
                    f"[mono_ns=100][T0x1092][ERROR] log_run_failure: Run device failure: device={device} "
                    f"runner=0xabc rc=507018 generation={generation} "
                    f"dispatch_id={dispatch} pipeline_slot={slot} cid=1 chip_hash=0x1 chip_dev=0x2 runtime_args=0x3"
                )
            # Device writes can reach the output before the stream reports an error.
            module.torch.frombuffer(self.buffers[2].shm.buf, dtype=module.torch.float32)[-1] = 1
            if self.index == count - 1:
                if alter_log is not None:
                    log.write_text(alter_log(log.read_text()))
                if fatal_succeeds:
                    return
            raise RuntimeError(error() if alter_error is None else alter_error(error()))

    original_trackers = module._CaseRuns

    class CapturedCaseRuns(original_trackers):
        def __init__(self, frames):
            super().__init__(frames)
            trackers.append(self)

    def submit(_worker, buffers, _prefix, **_kwargs):
        index = len(submitted)
        submitted.append(index)
        ident = identity(index)
        if not missing_frame or index != count - 1:
            snapshots.append((ident, module._TASK_LAUNCHED, module._TASK_ACCEPTED))
        for tracker in trackers:
            tracker.note(list(snapshots))
        run, slot, generation, dispatch, *_ = ident
        append(
            span(
                index,
                "chip.run",
                f"run_id={run} dispatch_id={dispatch} slot_id={slot} generation={generation} ctx=0xabc",
            )
        )
        append(
            span(
                index,
                "chip.run.runner_run.device_wall",
                f"clk=dev dev_id={device} dev_start_cycle={10 * index + 1} "
                f"dev_end_cycle={10 * index + 9} dev_cnt_hz=1000",
            )
        )
        if index == 1:
            append(
                span(
                    index,
                    "chip.run.joined_launch",
                    "p_disp=1 p_slot=0 p_inv=100 s_disp=2 s_slot=1 observed=1 unfired=1 rc=0",
                )
            )
        return Handle(index, buffers)

    monkeypatch.setattr(evidence, "_child_log_directory", lambda: str(directory))
    monkeypatch.setattr(module, "_frame_views", lambda *_args, **_kwargs: contextlib.nullcontext(snapshots))
    monkeypatch.setattr(module, "_coherent_snapshot", lambda _frames: list(snapshots))
    monkeypatch.setattr(module, "_CaseRuns", CapturedCaseRuns)
    monkeypatch.setattr(module, "_EVIDENCE_BUDGET_S", 0.0)
    monkeypatch.setattr(case, "_submit_vector", submit)
    if wide:
        original_observer = module._WideWindowObserver

        class CapturedObserver(original_observer):
            def __enter__(self):
                result = super().__enter__()
                sampler_events.append("ready")
                return result

            def __exit__(self, *args):
                result = super().__exit__(*args)
                assert not self._thread.is_alive()
                sampler_events.append("stopped")
                return result

        monkeypatch.setattr(module, "_WideWindowObserver", CapturedObserver)
    mapping = mmap.mmap(-1, 64)
    mapping_view = memoryview(mapping)
    worker = SimpleNamespace(
        _chip_pids=[pid],
        _config={"device_ids": [device]},
        _chip_run_resource_set_counts=[count],
        _chip_shms=[SimpleNamespace(buf=mapping_view)],
        create_buffer=Buffer,
    )

    def invoke():
        try:
            if wide:
                case.test_one_failure_amid_a_wide_prefix_is_its_own("a5", worker)
            else:
                case.test_a_failing_successor_reports_its_own_status(arch, worker)
        finally:
            # This is real buffer-protocol backing. A leaked sampler export makes close fail,
            # including on a controlled scene failure; shutdown is never mocked away.
            mapping_view.release()
            mapping.close()

    return SimpleNamespace(
        invoke=invoke,
        submitted=submitted,
        waited=waited,
        count=count,
        log=log,
        sampler_events=sampler_events,
        worker=worker,
        handle_type=Handle,
    )


@pytest.mark.parametrize("scene", ["a2a3_narrow", "a5_narrow", "a5_wide"])
@pytest.mark.parametrize("wrong_success_output", [False, True])
def test_fault_tracebacks_do_not_pin_host_outputs(scene, wrong_success_output, monkeypatch, tmp_path):
    controlled = _controlled_stream_fault_case(
        scene, monkeypatch, tmp_path, fault_index=1, wrong_success_output=wrong_success_output
    )
    buffers, errors = [], []
    owner = mint_owner_instance_id()

    def create_buffer(size):
        buffer = create_host_shared_buffer(size, owner, len(buffers) + 1)
        buffers.append(buffer)
        return buffer

    original_wait = controlled.handle_type.wait

    def retain_failure(handle):
        try:
            return original_wait(handle)
        except RuntimeError as error:
            errors.append(error)
            raise

    monkeypatch.setattr(controlled.worker, "create_buffer", create_buffer)
    monkeypatch.setattr(controlled.handle_type, "wait", retain_failure)
    try:
        if wrong_success_output:
            with pytest.raises(AssertionError, match="successful call.*incorrect output"):
                controlled.invoke()
        else:
            controlled.invoke()
        assert errors and all(error.__traceback__ is not None for error in errors)
        for buffer in buffers:
            buffer.close()
    finally:
        for error in errors:
            error.__traceback__ = None
        for buffer in buffers:
            buffer.close()


@pytest.mark.parametrize(
    "scene,fault_index",
    [
        ("a2a3_narrow", 0),
        ("a2a3_narrow", 1),
        ("a5_narrow", 0),
        ("a5_narrow", 1),
        ("a5_wide", 1),
        ("a5_wide", 4),
    ],
)
def test_queued_fault_uses_owned_stream_observation_instead_of_kernel_isolation(
    scene, fault_index, monkeypatch, tmp_path
):
    controlled = _controlled_stream_fault_case(scene, monkeypatch, tmp_path, fault_index=fault_index)
    controlled.invoke()
    assert controlled.submitted == list(range(controlled.count))
    assert controlled.waited == list(range(controlled.count)), "every accepted handle must still be drained"
    if scene.endswith("wide"):
        assert controlled.sampler_events == ["ready", "stopped"]


@pytest.mark.parametrize("scene", ["a2a3_narrow", "a5_narrow", "a5_wide"])
def test_queued_fault_uses_owned_native_error_without_device_timing(scene, monkeypatch, tmp_path):
    controlled = _controlled_stream_fault_case(
        scene,
        monkeypatch,
        tmp_path,
        alter_log=lambda text: "\n".join(
            line for line in text.splitlines() if "name=chip.run.runner_run.device_wall " not in line
        )
        + "\n",
    )
    controlled.invoke()
    assert controlled.waited == list(range(controlled.count))


@pytest.mark.parametrize("scene", ["a2a3_narrow", "a5_narrow", "a5_wide"])
@pytest.mark.parametrize("fault", ["bare_poison", "unsupported_status", "fatal_success", "missing_frame"])
def test_queued_fault_keeps_error_identity_and_drain_guards(scene, fault, monkeypatch, tmp_path):
    controls = {
        "bare_poison": {"alter_error": lambda _error: "chip run lane is poisoned"},
        "unsupported_status": {"alter_error": lambda error: error.replace("507018", "507046")},
        "fatal_success": {"fatal_succeeds": True},
        "missing_frame": {"missing_frame": True},
    }
    controlled = _controlled_stream_fault_case(scene, monkeypatch, tmp_path, **controls[fault])
    reason = {
        "bare_poison": "unsupported or unowned stream error",
        "unsupported_status": "unsupported or unowned stream error",
        "fatal_success": "completed successfully",
        "missing_frame": "five accepted native identities" if scene.endswith("wide") else "two runs were not both seen",
    }[fault]
    with pytest.raises(AssertionError, match=reason):
        controlled.invoke()
    assert controlled.submitted == list(range(controlled.count))
    assert controlled.waited == list(range(controlled.count))


def test_wide_stream_error_does_not_waive_any_successful_output(monkeypatch, tmp_path):
    controlled = _controlled_stream_fault_case("a5_wide", monkeypatch, tmp_path, wrong_success_output=True)
    with pytest.raises(AssertionError):
        controlled.invoke()
    assert controlled.waited == list(range(5))


@pytest.mark.parametrize("scene", ["a2a3_narrow", "a5_narrow"])
def test_queued_stream_error_still_requires_this_exact_pair_to_have_joined(scene, monkeypatch, tmp_path):
    controlled = _controlled_stream_fault_case(
        scene,
        monkeypatch,
        tmp_path,
        alter_log=lambda text: "\n".join(
            line for line in text.splitlines() if "name=chip.run.joined_launch " not in line
        )
        + "\n",
    )
    with pytest.raises(AssertionError, match="never recorded"):
        controlled.invoke()
    assert controlled.waited == [0, 1]


def _synthetic_stream_rows(*, run=1, dispatch=1, slot=0, generation=1, device=2, pid=4242):
    """Exact existing record schemas, deliberately synthetic CPU parser input."""
    head = f"[STRACE] v=1 pid={pid} tid={pid} inv=100 hid=abc depth=0 "
    root = head + (
        f"name=chip.run ts=100 dur=1 run_id={run} dispatch_id={dispatch} slot_id={slot} "
        f"generation={generation} ctx=0xabc\n"
    )
    wall = head + (
        f"name=chip.run.runner_run.device_wall ts=0 dur=1 clk=dev dev_id={device} "
        "dev_start_cycle=1 dev_end_cycle=2 dev_cnt_hz=1000\n"
    )
    native = (
        f"[mono_ns=100][T0x1092][ERROR] log_run_failure: Run device failure: device={device} "
        f"runner=0xabc rc=507018 generation={generation} dispatch_id={dispatch} "
        f"pipeline_slot={slot} cid=1 chip_hash=0x1 chip_dev=0x2 runtime_args=0x3\n"
    )
    error = (
        f"chip run lane is poisoned: finalize_native_run failed with code 507018 "
        f"(run_id={run} slot={slot} generation={generation} dispatch_id={dispatch})"
    )
    return root, wall, native, error


def _owned_stream_cursor(suite, monkeypatch, tmp_path, before="", device=2):
    path = tmp_path / "host.4242.log"
    path.write_text(before)
    monkeypatch.setattr(evidence, "_child_log_directory", lambda: str(tmp_path))
    return suite._RunTrace(SimpleNamespace(_chip_pids=[4242], _config={"device_ids": [device]})), path


@pytest.mark.parametrize("zero_values", [False, True])
def test_owned_stream_failure_joins_exact_fields_including_zero(suite, monkeypatch, tmp_path, zero_values):
    values = dict(run=0, dispatch=0, slot=0, generation=0, device=0) if zero_values else {}
    root, wall, native, error = _synthetic_stream_rows(**values)
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path, device=0 if zero_values else 2)
    path.write_text(native)
    trace.take()
    assert trace.stream_failure(4242, error) is None
    with path.open("a") as stream:
        stream.write(root + wall)
    trace.take()
    observation = trace.stream_failure(4242, error)
    assert observation is not None
    assert observation["run_id"] == (0 if zero_values else 1)
    assert observation["slot_id"] == 0
    assert observation["rc"] == 507018


def test_native_failure_accepts_the_hosts_actual_null_pointer_format(suite, monkeypatch, tmp_path):
    rendered = suite.ctypes.create_string_buffer(32)
    snprintf = suite.ctypes.CDLL(None).snprintf
    snprintf.argtypes = [suite.ctypes.c_void_p, suite.ctypes.c_size_t, suite.ctypes.c_char_p]
    snprintf.restype = suite.ctypes.c_int
    count = snprintf(rendered, len(rendered), b"%p", suite.ctypes.c_void_p(None))
    assert 0 < count < len(rendered)
    root, wall, native, error = _synthetic_stream_rows()
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    path.write_text(root + wall + native.replace("runtime_args=0x3", "runtime_args=" + rendered.value.decode()))
    trace.take()
    assert trace.stream_failure(4242, error) is not None


def test_owned_native_failure_with_exact_root_needs_no_device_wall(suite, monkeypatch, tmp_path):
    root, _wall, native, error = _synthetic_stream_rows()
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    path.write_text(root + native)
    trace.take()
    assert trace.stream_failure(4242, error) is not None, (
        "failed strong observation need not emit device timing; its owned native record still names the device"
    )


@pytest.mark.parametrize("field", ["device", "generation", "dispatch_id", "pipeline_slot", "rc"])
def test_owned_stream_failure_rejects_each_mismatched_native_field(suite, monkeypatch, tmp_path, field):
    root, wall, native, error = _synthetic_stream_rows()
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    import re  # noqa: PLC0415 -- control mutates one existing native field

    native = re.sub(rf"\b{field}=-?\d+", f"{field}=999", native)
    path.write_text(root + wall + native)
    trace.take()
    assert trace.stream_failure(4242, error) is None


@pytest.mark.parametrize("field", ["run_id", "slot", "generation", "dispatch_id"])
def test_owned_stream_failure_rejects_each_mismatched_handle_field(suite, monkeypatch, tmp_path, field):
    root, wall, native, error = _synthetic_stream_rows()
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    import re  # noqa: PLC0415 -- control mutates one handle identity field

    path.write_text(root + wall + native)
    trace.take()
    error = re.sub(rf"\b{field}=\d+", f"{field}=999", error)
    assert trace.stream_failure(4242, error) is None


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "foreign_file",
        "foreign_root_pid",
        "foreign_runner",
        "truncated",
        "conflicting_root",
        "conflicting_device",
        "conflicting_status",
        "second_invocation",
        "wrong_wall_device",
        "malformed_root",
        "malformed_wall",
    ],
)
def test_owned_stream_failure_refuses_absent_or_ambiguous_provenance(suite, monkeypatch, tmp_path, fault):
    root, wall, native, error = _synthetic_stream_rows()
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path, native if fault == "stale" else "")
    if fault == "stale":
        with path.open("a") as stream:
            stream.write(root + wall)
    elif fault == "foreign_file":
        path.write_text(root + wall)
        (tmp_path / "host.999.log").write_text(native)
    elif fault == "foreign_runner":
        path.write_text(root + wall + native.replace("runner=0xabc", "runner=0xbc0"))
    elif fault == "foreign_root_pid":
        path.write_text(root.replace("pid=4242", "pid=999") + wall + native)
    elif fault == "truncated":
        path.write_text(root + wall + native.split(" cid=", 1)[0] + "~\n")
    elif fault == "conflicting_root":
        path.write_text(root + root.replace("run_id=1", "run_id=99") + wall + native)
    elif fault == "conflicting_device":
        path.write_text(root + wall + wall.replace("dev_id=2", "dev_id=99") + native)
    elif fault == "conflicting_status":
        path.write_text(root + wall + native + native.replace("rc=507018", "rc=507046"))
    elif fault == "wrong_wall_device":
        path.write_text(root + wall.replace("dev_id=2", "dev_id=999") + native)
    elif fault == "malformed_root":
        path.write_text(root + root.replace("generation=1", "generation=~") + wall + native)
    elif fault == "malformed_wall":
        path.write_text(root + wall + wall.replace("dev_id=2", "dev_id=~") + native)
    else:
        path.write_text(root + root.replace("inv=100", "inv=101") + wall + native)
    trace.take()
    assert trace.stream_failure(4242, error) is None


@pytest.mark.parametrize("config", [None, {}, {"device_ids": []}, {"device_ids": [2, 3]}])
def test_stream_identity_needs_explicit_unambiguous_pid_device_binding(suite, monkeypatch, tmp_path, config):
    root, wall, native, error = _synthetic_stream_rows()
    path = tmp_path / "host.4242.log"
    path.touch()
    monkeypatch.setattr(evidence, "_child_log_directory", lambda: str(tmp_path))
    worker = SimpleNamespace(_chip_pids=[4242])
    if config is not None:
        worker._config = config
    trace = suite._RunTrace(worker)
    path.write_text(root + wall + native)
    trace.take()
    assert trace.run_of_invocation[4242, 100] == (1, 0), "the existing reader does not require the new binding"
    assert trace.stream_failure(4242, error) is None


def test_stream_identity_uses_actual_pid_device_order_without_timing(suite, monkeypatch, tmp_path):
    for pid in (4242, 5353):
        (tmp_path / f"host.{pid}.log").touch()
    monkeypatch.setattr(evidence, "_child_log_directory", lambda: str(tmp_path))
    trace = suite._RunTrace(SimpleNamespace(_chip_pids=[4242, 5353], _config={"device_ids": [7, 2]}))
    root, _wall, native, error = _synthetic_stream_rows(pid=5353, device=2)
    (tmp_path / "host.5353.log").write_text(root + native)
    trace.take()
    assert trace.stream_failure(4242, error) is None
    assert trace.stream_failure(5353, error)["device"] == 2


def test_stream_identity_rejects_native_device_outside_its_owned_pid_binding(suite, monkeypatch, tmp_path):
    root, _wall, native, error = _synthetic_stream_rows(device=7)
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path, device=2)
    path.write_text(root + native)
    trace.take()
    assert trace.stream_failure(4242, error) is None


def test_propagated_lane_error_needs_an_independently_failed_handle(suite, monkeypatch, tmp_path):
    root, wall, native, error = _synthetic_stream_rows()
    second_root, second_wall, _native, _error = _synthetic_stream_rows(run=2, dispatch=2, slot=1)
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    path.write_text(
        root + wall + native + second_root.replace("inv=100", "inv=101") + second_wall.replace("inv=100", "inv=101")
    )
    trace.take()
    expected = suite.torch.ones(16384)
    # A matching native record alone cannot make a successful first handle into an SDK error.
    # The second handle's poison text must anchor to an actual failed first observation.
    with pytest.raises(AssertionError, match="no handle independently reported"):
        suite._assert_stream_observations(
            trace,
            4242,
            _planted_case_runs(suite, [(1, 0), (2, 1)]),
            [(expected.clone(), expected, None), (suite.torch.zeros(16384), expected, error)],
            [],
            "controlled propagated error",
        )


@pytest.mark.parametrize("blocked", [False, True], ids=["stopped", "still-reading"])
def test_wide_fault_sampler_keeps_real_mapping_until_checked_thread_shutdown(blocked, monkeypatch, tmp_path):
    module = _load_suite("a5_fault_sampler", _SUITES["a5_tmr"], monkeypatch)
    mapping = mmap.mmap(-1, 64)
    mapping_view = memoryview(mapping)
    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=mapping_view)])
    entered, release = module.threading.Event(), module.threading.Event()
    calls = []

    def snapshot(_entries):
        calls.append(mapping[0])
        if blocked and len(calls) == 2:
            entered.set()
            assert release.wait(5.0)
            calls.append(mapping[0])
        return []

    monkeypatch.setattr(module, "_coherent_snapshot", snapshot)
    observer = module._WideWindowObserver(worker, [], _planted_case_runs(module, []), 5)
    try:
        observer.__enter__()
        assert observer.samples >= 1, "the protected observer must be ready before the case submits"
        if blocked:
            assert entered.wait(2.0)
            monkeypatch.setattr(module, "_OBSERVER_JOIN_BUDGET_S", 0.0)
            with pytest.raises(AssertionError, match="did not exit"):
                observer.__exit__(None, None, None)
            mapping_view.release()
            with pytest.raises(BufferError):
                mapping.close()
        else:
            observer.__exit__(None, None, None)
            mapping_view.release()
            mapping.close()
    finally:
        release.set()
        observer._thread.join(2.0)
        assert not observer._thread.is_alive()
        observer._shutdown()
        mapping_view.release()
        mapping.close()
    assert calls and all(value == 0 for value in calls)


@pytest.fixture(params=sorted(_SUITES), ids=sorted(_SUITES))
def suite(request, monkeypatch):
    return _load_suite(request.param, _SUITES[request.param], monkeypatch)


@pytest.fixture
def hbg_suite(monkeypatch):
    return _load_suite("a5_hbg", "st/a5/host_build_graph/early_enqueue/test_early_enqueue.py", monkeypatch)


@pytest.mark.parametrize(
    ("refill", "error"),
    [
        ([(2, 1), (3, 2), (4, 0)], None),
        ([(2, 1), (3, 2), (4, 2)], "share a pipeline slot"),
        ([(2, 0), (3, 2), (4, 1)], "dispatch 2 moved from slot 1 to 0"),
    ],
    ids=["reuse-retired-slot", "shared-slot", "moved-live-dispatch"],
)
def test_hbg_refill_slot_ownership(hbg_suite, refill, error):
    def snapshot(pairs):
        return [
            ((dispatch, slot, dispatch, dispatch, 0, 0, 1), hbg_suite._TASK_LAUNCHED, hbg_suite._TASK_ACCEPTED)
            for dispatch, slot in pairs
        ]

    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=memoryview(b"x"))], _chip_run_resource_set_counts=[11])
    observer = hbg_suite._CapacityObserver(worker, [], None)
    with observer._mapping_hold:
        observer._observe(snapshot([(1, 0), (2, 1), (3, 2)]), {0, 1, 2})
        with pytest.raises(AssertionError, match=error) if error else contextlib.nullcontext():
            observer._observe(snapshot(refill), {0, 1, 2})


def test_hbg_capacity_counts_slots_held_at_one_instant(hbg_suite):
    samples = [set(range(7)), set(range(1, 8)), set(), set(range(8)), set()]
    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=memoryview(b"x"))], _chip_run_resource_set_counts=[11])
    observer = hbg_suite._CapacityObserver(worker, [], None)
    with observer._mapping_hold:
        for held, expected_peak in zip(samples, (7, 7, 7, 8, 8)):
            observer._observe([], held)
            assert observer.widest_held == expected_peak


def test_hbg_occupancy_requires_the_live_entry_to_return_its_request_frame(hbg_suite, monkeypatch):
    buf = bytearray(hbg_suite.MAILBOX_RUN_ENTRY_STRIDE)
    addr = hbg_suite.ctypes.addressof(hbg_suite.ctypes.c_char.from_buffer(buf))
    generation = hbg_suite.ctypes.c_uint64.from_buffer(buf, hbg_suite._OFF_ENTRY_GENERATION)
    consumed = hbg_suite.ctypes.c_uint64.from_buffer(buf, hbg_suite._OFF_ENTRY_FRAME_CONSUMED_GENERATION)
    entries = [(addr, buf)]
    state = hbg_suite.ctypes.c_int32.from_buffer(buf, hbg_suite._OFF_ENTRY_STATE)
    state.value = hbg_suite._TASK_LAUNCHED
    generation.value = 1
    assert hbg_suite._capacity_snapshot(entries)[1] == set()
    consumed.value = 19
    assert hbg_suite._capacity_snapshot(entries)[1] == {0}
    state.value = hbg_suite._TASK_ENDED
    assert hbg_suite._capacity_snapshot(entries)[1] == set()
    state.value = hbg_suite._TASK_LAUNCHED
    generation.value = 2
    assert hbg_suite._capacity_snapshot(entries)[1] == set()

    read_launches = hbg_suite._coherent_snapshot

    def reuse_during_sample(entries):
        generation.value += 1
        return read_launches(entries)

    monkeypatch.setattr(hbg_suite, "_coherent_snapshot", reuse_during_sample)
    assert hbg_suite._capacity_snapshot(entries) == (None, set())


def test_hbg_first_gate_waits_for_occupancy_even_if_launches_do_not_change(hbg_suite, monkeypatch):
    launched = {1, 2, 3, 4}
    snapshot = [
        ((dispatch, slot, dispatch, dispatch, 0, 0, 1), hbg_suite._TASK_LAUNCHED, hbg_suite._TASK_ACCEPTED)
        for slot, dispatch in enumerate(sorted(launched))
    ]
    held = set(range(8))
    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=memoryview(b"x"))], _chip_run_resource_set_counts=[11])
    observer = hbg_suite._CapacityObserver(worker, [], None)
    waiting = hbg_suite.threading.Event()
    wait = observer._changed.wait

    def report_wait(timeout):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(observer._changed, "wait", report_wait)
    with observer._mapping_hold, hbg_suite.ThreadPoolExecutor(max_workers=1) as pool:
        observer._observe([], held)
        held.difference_update(range(4, 8))
        observer._observe(snapshot, held)
        gate = pool.submit(observer.wait_window, 8, dispatches=launched)
        assert waiting.wait(2), "the first gate did not wait for all eight slots"
        held.update(range(4, 8))
        observer._observe(snapshot, held)
        assert gate.result(timeout=2) == 4


def test_hbg_refill_requires_a_new_launch_with_a_larger_grant(hbg_suite, monkeypatch):
    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=memoryview(b"x"))], _chip_run_resource_set_counts=[11])
    observer = hbg_suite._CapacityObserver(worker, [], None)

    def observe(first, last):
        snapshot = [
            ((i, (i - 1) % 8, (i - 1) // 8 + 1, i, 0, 0, 1), hbg_suite._TASK_LAUNCHED, hbg_suite._TASK_ACCEPTED)
            for i in range(first, last + 1)
        ]
        observer._observe(snapshot, {row[0][1] for row in snapshot})

    with observer._mapping_hold:
        observe(1, 8)
        frontier = observer.wait_window(8, dispatches=set(range(1, 6)))
        assert frontier == 8
        monkeypatch.setattr(hbg_suite, "_EVIDENCE_BUDGET_S", 0)
        for first in (1, 2):
            observe(first, 8)
            with pytest.raises(AssertionError, match="progress beyond 8"):
                observer.wait_window(5, dispatches=set(range(2, 7)), after=frontier)
        observe(2, 9)
        assert observer.wait_window(5, dispatches=set(range(2, 7)), after=frontier) == 9
        observer.evidence.assert_refilled()


@pytest.mark.parametrize("failure_phase", ["before-gate", "in-window", "during-cleanup"])
def test_hbg_gate_cleanup_preserves_primary_failure(hbg_suite, monkeypatch, failure_phase):
    window_waiting = hbg_suite.threading.Event()
    releases = []
    submissions = []
    released = hbg_suite.threading.Event()
    real_submit = hbg_suite.ThreadPoolExecutor.submit

    def track_submit(pool, call, *args):
        future = real_submit(pool, call, *args)
        submissions.append(future)
        return future

    class Gate:
        def __init__(self, token):
            self.token = token

        def wait_entered(self, timeout):
            if failure_phase == "before-gate":
                assert isinstance(submissions[0].exception(timeout=timeout), ValueError)
                # The first submission failed before the chip connected.
                notifications = object.__new__(hbg_suite.NativeNotifications)
                notifications.inbox = None
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    listener.listen(1)
                    listener.settimeout(0.01)
                    notifications.listener = listener
                    notifications.wait("armed", timeout, token=self.token)
            self.entered = {"identity": [1, 0, 1, 1, 0, 0, 1]}

        def release(self):
            releases.append(self.token)
            released.set()
            assert isinstance(submissions[0].exception(timeout=2), ValueError)
            raise TimeoutError(f"release unavailable for gate {self.token}")

    def submit(_worker, _group, prefix):
        if failure_phase == "in-window":
            if prefix == "one":
                return None
            assert window_waiting.wait(timeout=2)
        elif failure_phase == "during-cleanup":
            assert released.wait(timeout=2)
        raise ValueError("chip submission failed")

    worker = SimpleNamespace(_chip_shms=[SimpleNamespace(buf=memoryview(b"x"))], _chip_run_resource_set_counts=[11])
    observer = hbg_suite._CapacityObserver(worker, [], None)
    observer._observe([], {0})
    real_wait = observer._changed.wait

    def on_wait(timeout):
        window_waiting.set()
        assert real_wait(timeout), "submission failure did not wake the waiting controller"
        return True

    def invalid_window(*_args, **_kwargs):
        raise AssertionError("invalid capacity window")

    monkeypatch.setattr(observer._changed, "wait", on_wait)
    if failure_phase == "during-cleanup":
        monkeypatch.setattr(observer, "wait_window", invalid_window)
    monkeypatch.setattr(hbg_suite.ThreadPoolExecutor, "submit", track_submit)
    monkeypatch.setattr(hbg_suite, "_frame_views", lambda _: contextlib.nullcontext([]))
    monkeypatch.setattr(hbg_suite, "_CaseRuns", lambda _: None)
    monkeypatch.setattr(hbg_suite, "_RunTrace", lambda _: None)
    monkeypatch.setattr(hbg_suite, "_CapacityObserver", lambda *_: contextlib.nullcontext(observer))
    case = SimpleNamespace(
        _tensor_from_host_buffer=lambda _, value: (None, value), _expected=lambda a, b: a + b, _submit_vector=submit
    )
    gates = SimpleNamespace(gates={i: Gate(i) for i in (1, 2)})
    error, message = (
        (ValueError, "chip submission failed")
        if failure_phase != "during-cleanup"
        else (AssertionError, "invalid capacity window")
    )
    with pytest.raises(error, match=message) as failure:
        hbg_suite._exercise_capacity(case, object(), gates, ["one", "two", "three", "four"], 2, 3)
    assert releases == [1, 2]
    notes = getattr(failure.value, "__notes__", [])
    for token in releases:
        assert any(f"TimeoutError: release unavailable for gate {token}" in note for note in notes)
    if failure_phase == "before-gate":
        assert isinstance(failure.value.__context__, TimeoutError)
        assert isinstance(failure.value.__context__.__cause__, socket.timeout)


def _planted_case_runs(suite, keys):
    """A suite's own ``_CaseRuns`` holding exactly these keys, with no mailbox behind it."""
    case_runs = object.__new__(suite._CaseRuns)
    case_runs.floor = 0
    case_runs._keys = set(keys)
    return case_runs


def _execution_rows(dispatch, *, pid=4242, device=2, begin=None, core_begin=None):
    """Each row has its own origin. Only absolute cycles order work across invocations."""
    prefix = f"[STRACE] v=1 pid={pid} tid=1 inv={dispatch + 99} hid=abc depth=2 "
    start = dispatch * 100 if begin is None else begin
    core_start = dispatch * 1000 if core_begin is None else core_begin
    wall = prefix + (
        f"name=chip.run.runner_run.device_wall ts=0 dur=10 clk=dev dev_id={device} "
        f"dev_start_cycle={start} dev_end_cycle={dispatch * 100 + 90} dev_cnt_hz=1000\n"
    )
    core = prefix + (
        f"name=chip.run.runner_run.aicore_wall ts=0 dur=10 clk=dev clock_source=aicore "
        f"aicore_start_cycle={core_start} aicore_end_cycle={dispatch * 1000 + 900} aicore_cnt_hz=1000\n"
    )
    root = prefix.replace("depth=2", "depth=0") + (
        f"name=chip.run ts=100 dur=1 run_id={dispatch} dispatch_id={dispatch} slot_id={dispatch - 1} "
        "generation=1 ctx=0xabc\n"
    )
    return wall, core, root


def _receipt(dispatch=2, pid=4242):
    return (
        f"[STRACE] v=1 pid={pid} tid=1 inv={dispatch + 99} hid=abc depth=1 name=chip.run.joined_launch ts=10 dur=0 "
        f"p_disp={dispatch - 1} p_slot={dispatch - 2} p_inv={dispatch + 98} s_disp={dispatch} s_slot={dispatch - 1} "
        "observed=1 unfired=1 rc=0\n"
    )


@pytest.mark.parametrize("case", ["touching", "overlap", "missing-predecessor", "missing-successor"])
def test_direct_caller_checks_a5_hbg_work_after_warmup(case):
    first, first_core, first_root = _execution_rows(2)
    second, second_core, second_root = _execution_rows(3, core_begin=2899 if case == "overlap" else 2900)
    if case == "missing-predecessor":
        first_core = ""
    if case == "missing-successor":
        second_core = ""
    warmup = "".join(_execution_rows(1))
    output = warmup + _receipt(3) + first + first_core + first_root + second + second_core + second_root
    if case == "touching":
        _check_joined_launch(output, "a5", "host_build_graph")
    else:
        with pytest.raises(AssertionError, match="AICore"):
            _check_joined_launch(output, "a5", "host_build_graph")


@pytest.mark.parametrize("arch,runtime", [("a2a3", "host_build_graph"), ("a5", "tensormap_and_ringbuffer")])
def test_direct_caller_accepts_aicpu_evidence_without_aicore_timing(arch, runtime):
    output = _receipt(3) + "".join(wall + root for wall, _, root in map(_execution_rows, (1, 2, 3)))
    _check_joined_launch(output, arch, runtime)


def test_receipt_waits_for_both_walls_and_matching_native_roots(suite, tmp_path, monkeypatch):
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    first, _, first_root = _execution_rows(1)
    second, _, second_root = _execution_rows(2, begin=190)
    path.write_text(_receipt() + first + first_root)
    records = trace.take()
    assert evidence.established_pairs(records, _PAIR, 4242) == {_PAIR}
    assert not trace.ordered_pairs(records, _PAIR)
    with path.open("a") as stream:
        stream.write(second + second_root.rstrip())
    assert not trace.take()
    assert not trace.ordered_pairs(records, _PAIR), "an incomplete root cannot identify the last invocation"
    with path.open("a") as stream:
        stream.write("\n")
    trace.assert_ordered(_PAIR, 0, records=records)


@pytest.mark.parametrize(
    "before,after",
    [
        ("p_inv=100", "p_inv=99"),
        pytest.param(_receipt(), _receipt() + _receipt().replace("unfired=1", "unfired=0"), id="duplicate-join"),
        ("p_slot=0", "p_slot=7"),
        ("s_disp=2", "s_disp=3"),
        ("observed=1", "observed=0"),
        ("unfired=1", "unfired=0"),
        ("rc=0", "rc=1"),
        ("dev_id=2", "dev_id=9"),
        ("generation=1", "generation=~"),
    ],
)
def test_join_needs_the_exact_pending_predecessor_and_owned_device(suite, tmp_path, monkeypatch, before, after):
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    first, _, first_root = _execution_rows(1)
    second, _, second_root = _execution_rows(2)
    text = _receipt() + first + first_root + second + second_root
    assert before in text
    path.write_text(text.replace(before, after))
    with pytest.raises(AssertionError, match="missing joined execution evidence"):
        trace.assert_ordered(_PAIR, 0)


@pytest.mark.parametrize(
    "before,after",
    [
        ("ctx=0xabc", "ctx=0xdef"),
        ("slot_id=1", "slot_id=2"),
        ("dispatch_id=2", "dispatch_id=3"),
        ("dev_cnt_hz=1000", "dev_cnt_hz=500"),
        ("dev_start_cycle=200", "dev_start_cycle=189"),
    ],
)
def test_conflicting_join_or_overlapping_work_is_rejected(suite, tmp_path, monkeypatch, before, after):
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    first, _, first_root = _execution_rows(1)
    second, _, second_root = _execution_rows(2)
    assert before in second + second_root
    path.write_text(_receipt() + first + first_root + (second + second_root).replace(before, after))
    with pytest.raises(NativeOverlapError):
        trace.assert_ordered(_PAIR, 0)


def test_another_endpoints_record_is_not_this_endpoints_evidence(suite, monkeypatch, tmp_path):
    mine, theirs = 4242, 5353
    monkeypatch.setattr(evidence, "_child_log_directory", lambda: str(tmp_path))
    trace = suite._RunTrace(SimpleNamespace(_chip_pids=[mine, theirs], _config={"device_ids": [2, 4]}))
    first, _, first_root = _execution_rows(1, pid=theirs, device=4)
    second, _, second_root = _execution_rows(2, pid=theirs, device=4)
    (tmp_path / f"host.{theirs}.log").write_text(_receipt(pid=theirs) + first + first_root + second + second_root)
    (tmp_path / f"host.{mine}.log").write_text(_receipt(pid=mine))
    records = trace.take()
    assert trace.ordered_pairs(records, _PAIR, theirs) == {_PAIR}
    assert not trace.ordered_pairs(records, _PAIR, mine)
    with pytest.raises(AssertionError, match="missing joined execution evidence"):
        trace.assert_ordered(_PAIR, 0, pid=mine, records=records)


@pytest.mark.parametrize(
    "status", ["serial", "missing", "joined", "query_failed", "early_launch", "wrong_release_inv", "wrong_launch_pid"]
)
def test_serial_control_requires_release_before_launch_and_no_join(suite, tmp_path, monkeypatch, status):
    trace, path = _owned_stream_cursor(suite, monkeypatch, tmp_path)
    runs = _planted_case_runs(suite, _PAIR)
    first, _, first_root = _execution_rows(1)
    second, _, second_root = _execution_rows(2)
    prefix = "[STRACE] v=1 pid=4242 tid=1"
    release = f"{prefix} inv=100 hid=abc depth=1 name=chip.run.claim_release ts=450 dur=1\n"
    launch = f"{prefix} inv=101 hid=abc depth=1 name=chip.run.runner_run ts=450 dur=100\n"
    serial = first + release + first_root + launch + second + second_root
    if status == "missing":
        path.write_text(serial.removesuffix(second_root))
        with pytest.raises(AssertionError, match="both serial control runs must retire"):
            trace.assert_serial(runs, 0)
    elif status == "serial":
        path.write_text(serial)
        trace.assert_serial(runs, 0)
    elif status == "early_launch":
        path.write_text(serial.replace(launch, launch.replace("ts=450", "ts=449")))
        with pytest.raises(AssertionError, match="launched before claim release"):
            trace.assert_serial(runs, 0)
    elif status in ("wrong_release_inv", "wrong_launch_pid"):
        if status == "wrong_release_inv":
            path.write_text(serial.replace(release, release.replace("inv=100", "inv=99")))
        else:
            path.write_text(serial.replace(launch, launch.replace("pid=4242", "pid=5555")))
        with pytest.raises(AssertionError, match="missing serial host evidence"):
            trace.assert_serial(runs, 0)
    else:
        receipt = _receipt()
        if status == "query_failed":
            receipt = receipt.replace("observed=1 unfired=1 rc=0", "observed=0 unfired=0 rc=1")
        path.write_text(receipt + serial)
        with pytest.raises(AssertionError, match="serial control published a joined launch"):
            trace.assert_serial(runs, 0)


@pytest.mark.parametrize("scene", ["a2a3_narrow", "a5_narrow"])
def test_queued_fault_needs_the_exact_predecessor_invocation(scene, monkeypatch, tmp_path):
    controlled = _controlled_stream_fault_case(
        scene, monkeypatch, tmp_path, alter_log=lambda text: text.replace("p_inv=100", "p_inv=999")
    )
    with pytest.raises(AssertionError, match="never recorded"):
        controlled.invoke()
    assert controlled.waited == [0, 1]


@pytest.mark.parametrize("attempt", ["prepare_only", "split_chain", "extra_execution"])
def test_hbg_three_run_chain_requires_one_executed_middle_invocation(hbg_suite, tmp_path, attempt):
    worker = SimpleNamespace(
        _chip_pids=[4242], _config={"device_ids": [2], "platform": "a5", "runtime": "host_build_graph"}
    )
    trace = hbg_suite._RunTrace(worker, tmp_path)
    first = "".join(_execution_rows(1))
    wall, core, root = _execution_rows(2)
    last = "".join(_execution_rows(3)).replace("inv=102", "inv=103")
    last_receipt = _receipt(3).replace("inv=102", "inv=103")
    retry = root if attempt == "prepare_only" else wall + core + root
    if attempt == "split_chain":
        # A100 -> B101 and B102 -> C103 each look ordered, but B101 overlaps C103.
        wall = wall.replace("dev_end_cycle=290", "dev_end_cycle=350")
        last_receipt = last_receipt.replace("p_inv=101", "p_inv=102")
    (tmp_path / "host.4242.log").write_text(
        _receipt(2) + last_receipt + first + wall + core + root + retry.replace("inv=101", "inv=102") + last
    )
    keys = (*_PAIR, (3, 2))
    if attempt == "prepare_only":
        trace.assert_ordered(keys, 0)
    else:
        with pytest.raises(AssertionError, match="multiple executed invocations"):
            trace.assert_ordered(keys, 0)


@pytest.mark.parametrize("last_start", [3000, 2900, 2899, None], ids=["ordered", "touching", "overlap", "missing"])
def test_hbg_three_run_wait_drains_late_core_work_and_rejects_overlap(hbg_suite, tmp_path, monkeypatch, last_start):
    worker = SimpleNamespace(
        _chip_pids=[4242], _config={"device_ids": [2], "platform": "a5", "runtime": "host_build_graph"}
    )
    trace = hbg_suite._RunTrace(worker, tmp_path)
    path = tmp_path / "host.4242.log"
    wall, core, root = _execution_rows(3, core_begin=last_start)
    path.write_text(_receipt(2) + _receipt(3) + "".join(_execution_rows(1) + _execution_rows(2)) + wall + root)
    now = 0.0

    def advance(seconds):
        nonlocal now
        assert seconds > 0
        now += seconds
        if last_start is not None:
            with path.open("a") as stream:
                stream.write(core)

    monkeypatch.setattr(evidence, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    keys = (*_PAIR, (3, 2))
    if last_start is None:
        with pytest.raises(AssertionError, match="missing joined execution evidence"):
            trace.assert_ordered(keys, 1.0)
        assert now >= 1.0
        return
    if last_start < 2900:
        with pytest.raises(AssertionError, match="AICore work out of order"):
            trace.assert_ordered(keys, 1.0)
    else:
        trace.assert_ordered(keys, 1.0)
    assert 0 < now < 1.0, "the reader must drain late AICore evidence and finish once both pairs are known"


@pytest.mark.parametrize("name", sorted(_REFILL_SUITES))
def test_dfx_failure_keeps_initial_timing_outside_log_tail(name):
    scene = _refill_scene_body(_REFILL_SUITES[name][0])
    spans = [
        SimpleNamespace(pid=42, inv=inv, name="chip.run.prepare_execution", ts=inv * 100, dur=10, attrs="")
        for inv in (7, 8, 9)
    ]
    spans.append(
        SimpleNamespace(pid=42, inv=8, name="chip.run.joined_launch", ts=999, dur=0, attrs="observed=1 unfired=0 rc=0")
    )
    trace = SimpleNamespace(_iter_spans=lambda: iter(spans), window_text=lambda: "tail omits first pair")
    result = scene["_ChildTrace"].safe_window_text(trace)
    assert "inv=7 name=chip.run.prepare_execution ts=700 dur=10" in result, result
    assert "inv=8 name=chip.run.joined_launch ts=999 dur=0 observed=1 unfired=0 rc=0" in result
    assert "inv=9" not in result
    assert result.endswith("tail omits first pair")


@pytest.mark.parametrize("name", sorted(_REFILL_SUITES))
def test_dfx_failure_streams_only_the_opened_window(name, tmp_path, monkeypatch):
    scene = _refill_scene_body(_REFILL_SUITES[name][0])
    scene.update(os=os, parse_spans=parse_spans)
    path = tmp_path / "host.42.log"
    path.write_bytes(b"old history\n" * 10000)
    opened_at = path.stat().st_size
    with path.open("ab") as handle:
        for inv in range(7, 1007):
            handle.write(
                f"[STRACE] v=1 pid=42 tid=1 inv={inv} hid=ab depth=0 "
                f"name=chip.run.prepare_execution ts={inv * 100} dur=10\n".encode()
            )
        handle.write(b"refusal: current failure\n")
        handle.write(b"[STRACE] v=1 pid=42 tid=1 inv=7 hid=ab depth=0 name=chip.run ts=999 dur=1")
    trace = scene["_ChildTrace"].__new__(scene["_ChildTrace"])
    trace._paths = {42: path}
    trace._offsets = {42: opened_at}
    original_open = Path.open

    class WindowReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            assert self.handle.tell() >= opened_at, "must not read history before the window"
            assert 0 <= size <= 16384, "failure collection must use bounded reads"
            return self.handle.read(size)

        def __iter__(self):
            assert self.handle.tell() >= opened_at
            return iter(self.handle)

    def guarded_open(target, *args, **kwargs):
        handle = original_open(target, *args, **kwargs)
        return WindowReader(handle) if target == path else handle

    monkeypatch.setattr(Path, "open", guarded_open)
    result = trace.safe_window_text()
    assert "inv=7 name=chip.run.prepare_execution ts=700 dur=10" in result, result
    assert "inv=8 name=chip.run.prepare_execution ts=800 dur=10" in result
    timing = result.split("--- child", 1)[0]
    assert "inv=9 " not in timing
    assert "ts=999 " not in timing, "partial final records are not evidence"
    assert "refusal: current failure" in result


def test_reuse_evidence_distinguishes_physical_end_from_retained_result():
    from simpler.worker import _TASK_ACCEPTED, _TASK_ENDED, _TASK_LAUNCHED  # noqa: PLC0415

    def row(dispatch, slot, generation, state=_TASK_LAUNCHED):
        return ((dispatch, slot, generation, dispatch, 0, 0, 1), state, _TASK_ACCEPTED)

    evidence = ReuseEvidence(grant=11)
    initial = [row(i + 1, i, 1) for i in range(8)]
    evidence.observe(initial)
    with pytest.raises(AssertionError):
        evidence.assert_refilled()
    evidence.observe([row(1, 0, 1, _TASK_ENDED), *initial[1:], row(9, 0, 2)])
    evidence.assert_refilled()
    assert evidence.peak_held == evidence.peak_launched == 8
    assert evidence.histories[0] == [(1, 1), (9, 2)]


@pytest.mark.parametrize(
    "invalid",
    [
        [(9, 1, 2), (10, 1, 3)],  # simultaneous lease
        [(9, 1, 2), (9, 2, 1)],  # duplicate dispatch
        [(9, 8, 1)],  # outside grant
        [(9, 1, 1)],  # stale generation
        [(6, 1, 2)],  # reordered dispatch
    ],
)
def test_reuse_evidence_refuses_invalid_leases(invalid):
    from simpler.worker import _TASK_ACCEPTED, _TASK_LAUNCHED  # noqa: PLC0415

    def row(dispatch, slot, generation):
        return ((dispatch, slot, generation, dispatch, 0, 0, 1), _TASK_LAUNCHED, _TASK_ACCEPTED)

    evidence = ReuseEvidence(grant=8)
    evidence.observe([row(7, 1, 1)])
    with pytest.raises(AssertionError):
        evidence.observe([row(*entry) for entry in invalid])
