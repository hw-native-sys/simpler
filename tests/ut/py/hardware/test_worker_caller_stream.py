# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dependent public Worker calls cross caller streams through events and D2D."""

import ctypes
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
from simpler import WorkerSpec

from tests.ut.py.hardware.storage_owner import StorageOwner, build_storage_owner
from tests.ut.py.hardware.test_kernel_caller_stream import _callable
from tests.ut.py.hardware.test_kernel_mode_c_api import (
    _CallerContexts,
    _load,
    _require_assertions_enabled,
    _reset_caller_device,
)


@contextmanager
def _hold_caller(lib, stream, context):
    """Keep the predecessor incomplete through the successor's native callback."""
    control, notify = ctypes.c_void_p(), ctypes.c_void_p()
    submitted = threading.Event()

    def release():
        assert lib.aclrtSetCurrentContext(context) == 0
        # A serial regression must be able to drain, even while submit blocks.
        on_time = submitted.wait(5)
        assert lib.aclrtRecordNotify(notify, control) == 0
        assert lib.aclrtSynchronizeStreamWithTimeout(control, 30000) == 0
        return on_time

    assert lib.aclrtCreateStream(ctypes.byref(control)) == 0
    try:
        assert lib.aclrtCreateNotify(ctypes.byref(notify), 0) == 0
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                released = executor.submit(release)
                try:
                    assert lib.aclrtWaitAndResetNotify(notify, stream, 15000) == 0
                    yield
                finally:
                    submitted.set()
                    on_time = released.result()
                    assert lib.aclrtSynchronizeStreamWithTimeout(stream, 30000) == 0
                    assert on_time, "The watchdog released the predecessor before the successor was submitted"
        finally:
            assert lib.aclrtDestroyNotify(notify) == 0
    finally:
        assert lib.aclrtDestroyStream(control) == 0


def _run(arch, runtime, device, borrowed, storage=None, image=None):  # noqa: PLR0912, PLR0915 -- one subprocess owns caller resources through retirement
    from simpler.buffer import Buffer  # noqa: PLC0415
    from simpler.task_interface import (  # noqa: PLC0415
        CallConfig,
        DataType,
        ExecutionContextRefused,
        TaskArgs,
        Tensor,
        TensorArgType,
    )
    from simpler.worker import Worker  # noqa: PLC0415

    lib = _load(arch, "onboard", runtime)
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
    lib.aclrtFree.argtypes = [ctypes.c_void_p]
    lib.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
    lib.aclrtSynchronizeStreamWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]
    lib.aclrtMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.aclrtCreateEventExWithFlag.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.aclrtDestroyEvent.argtypes = [ctypes.c_void_p]
    lib.aclrtRecordEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.aclrtStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gate = ExitStack()
    device_acquired = False
    contexts = None
    owner = None
    worker_init_attempted = False
    streams = [ctypes.c_void_p(), ctypes.c_void_p()]
    handoffs = [ctypes.c_void_p(), ctypes.c_void_p()]
    device_buffers, host_buffers, sources, runs, outputs = [], [], [], [], []
    size = 128 * 128
    nbytes = size * ctypes.sizeof(ctypes.c_float)
    try:
        if borrowed:
            assert lib.rtSetDevice(device) == 0
            device_acquired = True
            contexts = _CallerContexts(lib, device)
            contexts.open_alternate()
        owner = Worker(WorkerSpec(2, device_id=device), platform=arch, runtime=runtime)
        handle = owner.register(_callable(arch, runtime) if image is None else image)
        worker_init_attempted = True
        owner.init(borrowed_context_generation=77 if borrowed else None)
        for stream in streams:
            assert lib.aclrtCreateStream(ctypes.byref(stream)) == 0
        for event in handoffs:
            assert lib.aclrtCreateEventExWithFlag(ctypes.byref(event), 1) == 0  # ACL_EVENT_SYNC
        previous_output, previous_expected = None, 0.0
        # Three calls keep every integer golden result exactly representable in float32.
        for invocation in range(3):
            stream = streams[invocation % 2]
            if invocation:
                assert lib.aclrtStreamWaitEvent(stream, handoffs[invocation - 1]) == 0
            args = TaskArgs()
            device_views, host_views = [], []
            for index in range(3):
                allocation, host = ctypes.c_void_p(), ctypes.c_void_p()
                assert lib.aclrtMalloc(ctypes.byref(allocation), nbytes, 0) == 0
                assert allocation.value is not None
                device_buffers.append(allocation)
                device_views.append(allocation)
                assert lib.aclrtMallocHost(ctypes.byref(host), nbytes) == 0
                assert host.value is not None
                host_buffers.append(host)
                host_views.append((ctypes.c_float * size).from_address(host.value))
                backing = (
                    storage.register(owner, allocation.value, nbytes)
                    if storage
                    else Buffer.wrap(address=allocation.value, nbytes=nbytes, location=owner.device_location)
                )
                sources.append(backing)
                args.add_tensor(
                    Tensor(backing, shapes=(size,), dtype=DataType.FLOAT32),
                    TensorArgType.INPUT if index < 2 else TensorArgType.OUTPUT_EXISTING,
                )
            for index in range(2):
                value = -31.0 if invocation and index == 0 else float(invocation + index + 1)
                host_views[index][:] = [value] * size
                assert (
                    lib.aclrtMemcpyAsync(device_views[index], nbytes, host_buffers[-3 + index], nbytes, 1, stream) == 0
                )
            if invocation:
                assert lib.aclrtMemcpyAsync(device_views[0], nbytes, previous_output, nbytes, 3, stream) == 0
            if storage and invocation == 1:
                assert contexts is not None
                runs[0].wait()
                gate.enter_context(_hold_caller(lib, stream, contexts.owner))
            run_cfg = CallConfig()
            run_cfg.outer_calendar_hash = 0
            if storage and invocation == 2:
                assert stream.value is not None
                run = owner.prepare_submission(handle, args, config=run_cfg, caller_stream=stream.value)
                try:
                    storage.submit(run)
                except BaseException:
                    run.cancel()
                    raise
            else:
                run = owner.submit(handle, args, config=run_cfg, caller_stream=stream.value)
            runs.append(run)
            if storage and invocation == 2:
                gate.close()
            with pytest.raises(RuntimeError, match="in-flight or unproven"):
                sources[-1].close()
            assert lib.aclrtMemcpyAsync(host_buffers[-1], nbytes, device_views[2], nbytes, 2, stream) == 0
            if invocation < len(handoffs):
                assert lib.aclrtRecordEvent(handoffs[invocation], stream) == 0
            total = previous_expected + invocation + 2 if invocation else 3.0
            expected = (total + 1) * (total + 2) + (total if runtime == "tensormap_and_ringbuffer" else 0)
            outputs.append((host_views[2], expected))
            previous_output, previous_expected = device_views[2], expected
        if contexts is not None:
            with contexts.other():
                for operation in (
                    runs[-1].wait,
                    runs[-1].result,
                    lambda: owner.submit(handle, config=run_cfg, caller_stream=streams[0].value),
                    owner.close,
                ):
                    with pytest.raises(ExecutionContextRefused):
                        operation()
        # No successful RunHandle query precedes the caller's read.
        for stream in streams:
            assert lib.aclrtSynchronizeStreamWithTimeout(stream, 60000) == 0
        for values, expected in outputs:
            assert all(value == expected for value in values), (list(values[:8]), expected)
        for run in runs:
            run.wait()
            assert run.done
    finally:
        body_error = sys.exc_info()[1]
        try:
            gate.close()
            # A failed drain stops cleanup before caller allocations can be released.
            for run in runs:
                run.wait()
            # Caller copies and event waits outlive the kernel completion fence.
            for stream in streams:
                if stream.value:
                    assert lib.aclrtSynchronizeStreamWithTimeout(stream, 60000) == 0
            for event in handoffs:
                if event.value:
                    assert lib.aclrtDestroyEvent(event) == 0
            if storage:
                assert storage.references == len(sources)
            for backing in sources:
                backing.close()
            if storage:
                assert storage.references == 0
            for pointers, free in ((device_buffers, lib.aclrtFree), (host_buffers, lib.aclrtFreeHost)):
                for ptr in pointers:
                    assert free(ptr) == 0
            if borrowed and owner is not None and worker_init_attempted:
                assert contexts is not None
                owner.close()
                for stream in streams:
                    if stream.value:
                        assert lib.aclrtSynchronizeStreamWithTimeout(stream, 60000) == 0
                current = ctypes.c_void_p()
                assert lib.aclrtGetCurrentContext(ctypes.byref(current)) == 0
                assert current.value == contexts.owner.value
            for stream in streams:
                if stream.value:
                    assert lib.aclrtDestroyStream(stream) == 0
            if not borrowed and owner is not None and worker_init_attempted:
                owner.close()
            if contexts is not None:
                contexts.close()
            if device_acquired:
                _reset_caller_device(lib, device)
        except Exception as cleanup_error:
            if body_error is None:
                raise
            print(f"caller-stream cleanup failed: {cleanup_error}", file=sys.stderr)


def _run_owned(arch, runtime, device, image):
    """Hold the caller-stream predecessor while a direct successor reads its result."""
    from simpler.task_interface import CallConfig, DataType, TaskArgs, Tensor, TensorArgType  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    lib = _load(arch, "onboard", runtime)
    lib.aclrtGetCurrentContext.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aclrtSetCurrentContext.argtypes = [ctypes.c_void_p]
    lib.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
    lib.aclrtSynchronizeStreamWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int]
    context, stream = ctypes.c_void_p(), ctypes.c_void_p()
    count = 128 * 128
    vector = ctypes.c_float * count
    buffers, runs = [], []
    with Worker(WorkerSpec(2, device_id=device), platform=arch, runtime=runtime) as worker:
        handle = worker.register(image)
        worker.init()
        memory = worker.device_memory()
        assert lib.aclrtGetCurrentContext(ctypes.byref(context)) == 0 and context.value
        try:
            assert lib.aclrtCreateStream(ctypes.byref(stream)) == 0
            for _ in range(4):
                buffers.append(memory.malloc(ctypes.sizeof(vector)))
            worker.copy_to(buffers[0], vector(*([1.0] * count)))
            worker.copy_to(buffers[1], vector(*([2.0] * count)))
            calls = []
            for indices in ((0, 1, 2), (2, 1, 3)):
                args = TaskArgs()
                for index, slot in enumerate(indices):
                    args.add_tensor(
                        Tensor(buffers[slot], shapes=(count,), dtype=DataType.FLOAT32),
                        TensorArgType.INPUT if index < 2 else TensorArgType.OUTPUT_EXISTING,
                    )
                calls.append(args)

            # Establish a reusable slot. Poison its output to make a stale read visible.
            run_cfg = CallConfig()
            run_cfg.outer_calendar_hash = 0
            worker.submit(handle, calls[0], config=run_cfg).wait()
            worker.copy_to(buffers[2], vector(*([-31.0] * count)))
            with _hold_caller(lib, stream, context):
                runs.append(worker.submit(handle, calls[0], config=run_cfg, caller_stream=stream.value))
                runs.append(worker.submit(handle, calls[1], config=run_cfg))
            for run in runs:
                run.wait()
                assert run.done
            expected = 1.0
            for output in buffers[2:]:
                total = expected + 2.0
                expected = (total + 1) * (total + 2) + (total if runtime == "tensormap_and_ringbuffer" else 0)
                values = vector()
                worker.copy_from(values, output)
                assert all(value == expected for value in values), (values[:8], expected)
        finally:
            for run in runs:
                run.wait()
            if stream.value:
                assert lib.aclrtSynchronizeStreamWithTimeout(stream, 60000) == 0
                assert lib.aclrtDestroyStream(stream) == 0
            for buffer in buffers:
                memory.free(buffer)


_ARCH_RUNTIME = [
    pytest.param(arch, runtime, marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])])
    for arch in ("a2a3", "a5")
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer")
]


@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize("task_queue", ["0", "1"])
@pytest.mark.parametrize(("arch", "runtime"), _ARCH_RUNTIME)
def test_public_worker_orders_caller_work(arch, runtime, borrowed, task_queue, request):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    environment = {**os.environ, "TASK_QUEUE_ENABLE": task_queue}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.ut.py.hardware.test_worker_caller_stream",
            arch,
            runtime,
            device,
            str(int(borrowed)),
        ],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_joined_launch(output):
    from simpler_setup.tools.strace_timing import parse_spans  # noqa: PLC0415

    boundaries, joins = {}, []
    for span in parse_spans(output.splitlines()):
        if span.name not in {"chip.run.runner_run.device_boundaries", "chip.run.joined_launch"}:
            continue
        fields = dict(pair.split("=", 1) for pair in span.attrs.split() if "=" in pair)
        if span.name == "chip.run.joined_launch":
            joins.append((span.pid, span.inv, fields))
        else:
            boundaries[span.pid, span.inv] = fields

    assert len(joins) == 1, output
    pid, invocation, joined = joins[0]
    assert (joined["observed"], joined["unfired"], joined["rc"]) == ("1", "1", "0"), joined
    assert 0 < int(joined["p_inv"]) < invocation
    first = boundaries[pid, int(joined["p_inv"])]
    second = boundaries[pid, invocation]
    assert first["dev_id"] == second["dev_id"] and int(first["ts_hz"]) == int(second["ts_hz"]) > 0
    assert first["wo_rc"] == second["aic_rc"] == "0"
    assert 0 < int(first["wo_end"]) <= int(second["aic_start"])


def _check_successor(arch, runtime, request, tmp_path, *, borrowed):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    image = tmp_path / "callable.bin"
    target = _callable(arch, runtime)
    image.write_bytes(ctypes.string_at(target.buffer_ptr(), target.buffer_size()))
    args = [arch, runtime, device, str(int(borrowed))]
    if borrowed:
        helper = tmp_path / "storage.so"
        build_storage_owner(helper)
        args.append(str(helper))
    result = subprocess.run(
        [sys.executable, "-m", "tests.ut.py.hardware.test_worker_caller_stream", *args, str(image)],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
        env={**os.environ, "SIMPLER_DEVICE_STRACE_ENABLE": "1"},
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    _check_joined_launch(output)


@pytest.mark.requires_hardware
@pytest.mark.platforms(["a2a3"])
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_borrowed_worker_enqueues_registered_successor(runtime, request, tmp_path):
    _check_successor("a2a3", runtime, request, tmp_path, borrowed=True)


@pytest.mark.parametrize(("arch", "runtime"), _ARCH_RUNTIME)
def test_owned_worker_enqueues_direct_successor(arch, runtime, request, tmp_path):
    _check_successor(arch, runtime, request, tmp_path, borrowed=False)


def _mock_borrowed_env(monkeypatch, *, init_error=None, close_error=None, compile_error=None):
    import simpler.worker as worker_mod  # noqa: PLC0415

    events = {"init": 0, "close": 0, "contexts_closed": 0, "resets": []}

    fake_lib = Mock()
    fake_lib.rtSetDevice.return_value = 0
    fake_lib.aclrtSetCurrentContext.return_value = 0

    def get_context(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1234
        return 0

    def create_context(ptr, _device):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 0x5678
        return 0

    def destroy_context(ptr):
        assert ptr.value == 0x5678
        events["contexts_closed"] += 1
        return 0

    fake_lib.aclrtGetCurrentContext.side_effect = get_context
    fake_lib.aclrtCreateContext.side_effect = create_context
    fake_lib.aclrtDestroyContext.side_effect = destroy_context

    class FakeWorker:
        def __init__(self, spec, **_kwargs):
            pass

        def register(self, _callable_obj):
            return object()

        def init(self, **_kwargs):
            events["init"] += 1
            if init_error is not None:
                raise init_error

        def close(self):
            events["close"] += 1
            if close_error is not None:
                raise close_error

    def fake_callable(_arch, _runtime):
        if compile_error is not None:
            raise compile_error
        return object()

    monkeypatch.setattr(sys.modules[__name__], "_load", lambda *_args: fake_lib)
    monkeypatch.setattr(sys.modules[__name__], "_callable", fake_callable)
    monkeypatch.setattr(
        sys.modules[__name__],
        "_reset_caller_device",
        lambda lib, device: events["resets"].append((lib, device)),
    )
    monkeypatch.setattr(worker_mod, "Worker", FakeWorker)
    return fake_lib, events


def test_borrowed_preparation_failure_closes_contexts_and_resets_device(monkeypatch):
    fake_lib, events = _mock_borrowed_env(monkeypatch, compile_error=RuntimeError("compile failed"))
    with pytest.raises(RuntimeError, match="compile failed"):
        _run("a5", "host_build_graph", 0, borrowed=True)
    assert events["init"] == 0
    assert events["close"] == 0
    assert events["contexts_closed"] == 1
    assert events["resets"] == [(fake_lib, 0)]


@pytest.mark.parametrize("destroy_rc", [0, 1])
def test_borrowed_context_setup_failure_releases_only_confirmed_device(monkeypatch, destroy_rc):
    lib, events = _mock_borrowed_env(monkeypatch)
    lib.aclrtSetCurrentContext.side_effect = [1, 0]
    lib.aclrtDestroyContext.side_effect = lambda _ctx: destroy_rc
    with pytest.raises(AssertionError):
        _run("a5", "host_build_graph", 0, borrowed=True)
    lib.aclrtDestroyContext.assert_called_once()
    assert lib.aclrtDestroyContext.call_args.args[0].value == 0x5678
    assert events["init"] == 0
    assert events["resets"] == ([(lib, 0)] if destroy_rc == 0 else [])


def test_borrowed_init_close_failure_skips_device_reset(monkeypatch, capsys):
    _fake_lib, events = _mock_borrowed_env(
        monkeypatch,
        init_error=RuntimeError("init failed"),
        close_error=RuntimeError("close failed"),
    )
    with pytest.raises(RuntimeError, match="init failed"):
        _run("a5", "host_build_graph", 0, borrowed=True)
    assert events["init"] == 1
    assert events["close"] == 1
    assert events["resets"] == []
    assert "close failed" in capsys.readouterr().err


if __name__ == "__main__":
    _require_assertions_enabled()
    arch_name, runtime_name, device_arg, borrowed_arg, *artifacts = sys.argv[1:]
    device_id = int(device_arg)
    use_borrowed = bool(int(borrowed_arg))
    if not artifacts:
        _run(arch_name, runtime_name, device_id, use_borrowed)
    else:
        from simpler.task_interface import ChipCallable

        target_image = ChipCallable.from_bytes(Path(artifacts[-1]).read_bytes())
        if use_borrowed:
            registered_storage = StorageOwner(Path(artifacts[0]), device_id, 77)
            _run(arch_name, runtime_name, device_id, True, registered_storage, target_image)
        else:
            _run_owned(arch_name, runtime_name, device_id, target_image)
