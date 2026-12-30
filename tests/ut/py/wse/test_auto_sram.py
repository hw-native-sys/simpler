# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Local allocations and per-run temporary storage on a single WSE Device."""

import ctypes
import inspect
import json
import os
import weakref
from types import SimpleNamespace

import pytest
from simpler import Worker, WorkerSpec
from simpler.device_memory import _LocalProgram
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    RunPreparationRefused,
    TaskArgs,
    TensorArgType,
)
from simpler.wse import SramBinding
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler


@pytest.fixture
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


def _allocate(memory, core, nbytes):
    return memory.alloc_local([core], shape=(nbytes,), dtype=DataType.UINT8)[0]


def test_local_allocation_contract(worker):
    memory = worker.device_memory()
    assert tuple(inspect.signature(memory.alloc_local).parameters) == ("cores", "shape", "dtype")
    root = memory.get_base_addr(coreid=72)
    first = _allocate(memory, 72, 73)
    middle = _allocate(memory, 72, 3080)
    last = _allocate(memory, 72, 1)
    assert first.base == root.base and first.nbytes == 73
    assert middle.base == root.base + 128 and middle.nbytes == 3080
    assert last.base == middle.base + 3200
    address = middle.base
    memory.free_local([middle])
    replacement = _allocate(memory, 72, 3080)
    assert replacement.base == address
    memory.free_local([first, last, replacement])


def test_local_intervals_track_cores_and_bound_input(worker):
    memory = worker.device_memory()
    a, b = (memory.get_base_addr(coreid=i) for i in (0, 72))
    memory.bind_input((a + 128).tensor((64,), DataType.UINT8), shape=(64,), dtype=DataType.UINT8)
    first = memory.alloc_local([0, 72], shape=(1,), dtype=DataType.UINT8)
    second = memory.alloc_local([0, 72], shape=(129,), dtype=DataType.UINT8)
    assert second[0].base == a.base + 256
    assert second[1].base == b.base + 128
    memory.free_local(first)
    replacement = _allocate(memory, 72, 1)
    assert replacement.base == b.base
    memory.free_local([replacement, *second])
    assert worker._fixed_intervals(a) == [(128, 192)]
    assert not worker._fixed_intervals(b)
    assert not worker._fixed_by_window


def test_local_index_rolls_back_partial_publication(worker, monkeypatch):
    memory = worker.device_memory()
    roots = [memory.get_base_addr(coreid=i) for i in (0, 72)]

    class Interrupted(dict):
        def __setitem__(self, key, value):
            if self:
                raise RuntimeError("second allocation failed")
            super().__setitem__(key, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_fixed_allocations", Interrupted())
        with pytest.raises(RuntimeError, match="second allocation failed"):
            memory.alloc_local([0, 72], shape=(33,), dtype=DataType.UINT8)
        assert not worker._fixed_allocations
        assert not worker._fixed_by_window
    blocks = memory.alloc_local([0, 72], shape=(33,), dtype=DataType.UINT8)
    assert [block.base for block in blocks] == [root.base for root in roots]
    memory.free_local(blocks)


def test_local_index_recovers_after_interrupted_release(worker, monkeypatch):
    memory = worker.device_memory()

    class Interrupted(dict):
        def pop(self, key, *default):
            record = super().pop(key, *default)
            if key == block.identity:
                raise KeyboardInterrupt
            return record

    monkeypatch.setattr(worker, "_fixed_allocations", Interrupted())
    block = _allocate(memory, 72, 128)
    base = block.base
    with pytest.raises(KeyboardInterrupt):
        memory.free_local([block])
    replacement = _allocate(memory, 72, 128)
    assert replacement.base == base
    memory.free_local([replacement])
    assert not worker._fixed_by_window


def test_local_batch_rolls_back(worker):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=36)
    held = _allocate(memory, 36, 1)
    with pytest.raises(MemoryError, match="Core 36"):
        memory.alloc_local([0, 36], shape=(root.nbytes,), dtype=DataType.UINT8)
    memory.free_local([held])
    both = memory.alloc_local([0, 36], shape=(root.nbytes,), dtype=DataType.UINT8)
    memory.free_local(both)


@pytest.fixture(scope="module")
def pool_program(tmp_path_factory):
    directory = tmp_path_factory.mktemp("pool")
    source = directory / "consume_pool.cpp"
    source.write_text(r"""
#include "orchestration_api.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    if (args.scalar_count()) {
        CoreTaskArgs task;
        task.add_scalar(args.scalar<int32_t>(0));
        rt_submit_wse_task(0, task, {.placement = {{72}}});
    }
}
""")
    # Block the PE after submission, so a zero-deadline wait cannot race completion.
    kernel = directory / "gate.cpp"
    kernel.write_text(r"""
#include <cstdint>
#include <poll.h>
#include <stdexcept>
extern "C" void kernel_entry(int64_t *args) {
    pollfd gate{static_cast<int>(args[0]), POLLIN, 0};
    if (poll(&gate, 1, 30000) != 1) throw std::runtime_error("pool gate timed out");
}
""")
    compiler = KernelCompiler("wsesim")
    child = CoreCallable.build(
        signature=[ArgDirection.SCALAR], binary=compiler.compile_incore(str(kernel), core_type="")
    )
    return compiler.compile_orchestration("host_build_graph", str(source)), child


def _pool_handle(worker, pool_program, *, gated=False, bind=None):
    binary, child = pool_program
    program = ChipCallable.build(
        signature=[ArgDirection.INOUT, ArgDirection.SCALAR] if gated else [ArgDirection.INOUT],
        func_name="aicpu_orchestration_entry",
        binary=binary,
        children=[(0, child)],
    )
    if bind is None:
        return worker.register(program)
    return worker.register(_LocalProgram(program, bind))


@pytest.fixture(scope="module")
def scalar_writer(tmp_path_factory):
    directory = tmp_path_factory.mktemp("scalar_writer")
    source = directory / "orchestration.cpp"
    source.write_text(r"""
#include "orchestration_api.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 0};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_scalar(args.scalar<uint64_t>(0));
    rt_submit_wse_task(0, task, {.placement = {{72}}});
}
""")
    kernel = directory / "write.cpp"
    kernel.write_text(r"""
#include <cstdint>
extern "C" void kernel_entry(int64_t *args) {
    *reinterpret_cast<uint8_t *>(args[0]) = 42;
}
""")
    compiler = KernelCompiler("wsesim")
    child = CoreCallable.build(
        signature=[ArgDirection.SCALAR], binary=compiler.compile_incore(str(kernel), core_type="")
    )
    return ChipCallable.build(
        signature=[ArgDirection.SCALAR],
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(source)),
        children=[(0, child)],
    )


@pytest.mark.parametrize("failure", ["submit", "wait", "refused"])
def test_scalar_only_retry_after_failure(worker, pool_program, scalar_writer, monkeypatch, failure):
    handle = _pool_handle(worker, pool_program)
    writer = worker.register(scalar_writer)
    memory = worker.device_memory()
    block = _allocate(memory, 72, 512)
    retry = TaskArgs()
    retry.add_scalar(block.base)
    memory_address = block.base
    memory_input = TaskArgs()
    memory_input.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
    worker.copy_to(block, bytearray([5]))
    error = RunPreparationRefused if failure == "refused" else RuntimeError

    def fail(*_args, **_kwargs):
        raise error("native failure")

    with monkeypatch.context() as patch:
        native = SimpleNamespace(wait=fail, _owner_recovery_required=True, lane_poisoned=False)
        submit = (lambda *_: native) if failure == "wait" else fail
        patch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", submit)
        with pytest.raises(error, match="native failure"):
            worker.submit(handle, memory_input).wait(timeout=30)

    # The retry is a real PE write with no Tensor arguments. Inspect the simulated
    # byte through the native test boundary since ordinary copies are now fenced.
    try:
        if failure == "refused":
            worker.submit(writer, retry).wait(timeout=30)
        else:
            with pytest.raises(RuntimeError, match="unconfirmed"):
                worker.submit(writer, retry).wait(timeout=30)
    finally:
        value = ctypes.c_uint8()
        worker._chip_worker.copy_from(ctypes.addressof(value), memory_address, 1)
        assert value.value == (42 if failure == "refused" else 5)
    if failure == "refused":
        memory.free_local([block])


@pytest.mark.parametrize("window_view", [False, True], ids=["allocated", "window"])
def test_run_local_shares_core_with_bound_input(worker, pool_program, window_view):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=72)
    if window_view:
        source = root + 1024
    else:
        gap = _allocate(memory, 72, 1024)
        source = _allocate(memory, 72, 128)
        memory.free_local([gap])
    assert source.base == root.base + 1024
    view = source.tensor((128,), DataType.UINT8)
    args = TaskArgs()
    args.add_tensor(memory.bind_input(view, shape=(128,), dtype=DataType.UINT8), TensorArgType.INPUT)
    offsets = []

    def bind(run, snapshot, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        offsets.append(block.base - root.base)
        snapshot.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        return snapshot

    binary, child = pool_program
    program = ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.INOUT],
        func_name="aicpu_orchestration_entry",
        binary=binary,
        children=[(0, child)],
    )
    handle = worker.register(_LocalProgram(program, bind))
    first = worker.submit(handle, args)
    try:
        second = worker.submit(handle, args)
        try:
            assert offsets == [0, 512]
            assert args.tensor_count() == 1
        finally:
            second.wait(timeout=30)
    finally:
        first.wait(timeout=30)
    assert not worker._chip_window_ranges
    if not window_view:
        memory.free_local([source])


@pytest.mark.parametrize("start, size, stride", [(480, 64, 1), (511, 1, 1), (384, 2, 128)])
def test_run_local_rejects_overlapping_inflight_window(worker, pool_program, start, size, stride):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=72)
    # For the strided view only its second byte touches the candidate [512, 1024).
    prefix = _allocate(memory, 72, 512) if stride > 1 else None
    raw = TaskArgs()
    raw.add_tensor((root + start).tensor((size,), DataType.UINT8, strides=(stride,)), TensorArgType.INOUT)
    direct = _pool_handle(worker, pool_program)

    def bind(run, args, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        args.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        return args

    private = _pool_handle(worker, pool_program, bind=bind)
    first = worker.submit(direct, raw)
    try:
        with pytest.raises(RuntimeError, match="in-flight"):
            worker.submit(private, TaskArgs())
        assert not worker._run_local_allocations
    finally:
        first.wait(timeout=30)
    worker.submit(private, TaskArgs()).wait(timeout=30)
    if prefix is not None:
        memory.free_local([prefix])


def test_bindings_belong_to_individual_registrations(worker, pool_program):
    memory = worker.device_memory()
    external = _allocate(memory, 72, 128)
    args = TaskArgs()
    args.add_tensor(external.tensor((128,), DataType.UINT8), TensorArgType.INOUT)
    seen = []

    def binding(core):
        def bind(run, snapshot, _config):
            (block,) = run.alloc_local([core], shape=(128,), dtype=DataType.UINT8)
            seen.append(core)
            snapshot.add_tensor(block.tensor((128,), DataType.UINT8), TensorArgType.INOUT)
            return snapshot

        return bind

    direct = _pool_handle(worker, pool_program)
    first_bind = binding(36)
    bound = weakref.ref(first_bind)
    left = _pool_handle(worker, pool_program, bind=first_bind)
    del first_bind
    right = _pool_handle(worker, pool_program, bind=binding(72))
    assert direct.hashid == left.hashid == right.hashid
    assert not hasattr(left, "_local_bind")
    worker.submit(left, TaskArgs()).wait(timeout=30)
    worker.submit(direct, args).wait(timeout=30)
    worker.submit(right, TaskArgs()).wait(timeout=30)
    worker.unregister(left)
    assert bound() is None
    with pytest.raises(KeyError):
        worker.submit(left, TaskArgs())
    worker.submit(right, TaskArgs()).wait(timeout=30)
    worker.unregister(right)
    worker.submit(direct, args).wait(timeout=30)
    assert seen == [36, 72, 72]
    worker.unregister(direct)
    memory.free_local([external])


def test_binding_cleanup_before_init_and_on_registration_failure(pool_program, monkeypatch):
    def bind(_run, args, _config):
        return args

    def refuse(*_):
        raise RuntimeError("prewarm failed")

    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.unregister(_pool_handle(worker, pool_program, bind=bind))
        assert not worker._local_programs
        worker.init()
        with monkeypatch.context() as patch:
            patch.setattr(type(worker._chip_worker), "register_callable", refuse)
            with pytest.raises(RuntimeError, match="prewarm failed"):
                _pool_handle(worker, pool_program, bind=bind)
        assert not worker._local_programs
        _pool_handle(worker, pool_program, bind=bind)
        assert len(worker._local_programs) == 1
    assert not worker._local_programs


def test_prepared_submission_rejects_wse_caller_stream(worker, pool_program):
    handle = _pool_handle(worker, pool_program)
    with pytest.raises(NotImplementedError, match="wsesim.*caller_stream"):
        worker.prepare_submission(handle, TaskArgs(), caller_stream=1)
    worker.unregister(handle)


def test_prepared_submission_rejects_run_local_binding(worker, pool_program):
    def unexpected_binding(*_):
        pytest.fail("prepare_submission must reject the program before binding any storage")

    handle = _pool_handle(worker, pool_program, bind=unexpected_binding)
    with pytest.raises(ValueError, match="run-local storage requires direct submit"):
        worker.prepare_submission(handle, TaskArgs(), caller_stream=1)
    assert not worker._run_local_allocations


def test_run_local_lifetime_and_aliases(worker, pool_program):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=72)
    seen, reports = [], []

    def bind(run, args, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        seen.append(block)
        run.on_success = lambda: reports.append(block.base)
        args.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        return args

    handle = _pool_handle(worker, pool_program, bind=bind)
    original = TaskArgs()
    first = worker.submit(handle, original)
    left = seen[0].base
    try:
        assert original.tensor_count() == 0
        with pytest.raises(ValueError, match="overlap"):
            worker.copy_to(root, bytearray(1))
        with pytest.raises(ValueError, match="overlap"):
            memory.bind_input(root.tensor((1,), DataType.UINT8), shape=(1,), dtype=DataType.UINT8)
        with pytest.raises(RuntimeError, match="in-flight"):
            memory.free_local([seen[0]])
        with pytest.raises(RuntimeError, match="in-flight"):
            worker.copy_to(seen[0], bytearray(1))
        alias = TaskArgs()
        alias.add_tensor(root.tensor((1,), DataType.UINT8), TensorArgType.INOUT)
        direct = _pool_handle(worker, pool_program)
        with pytest.raises(ValueError, match="overlap"):
            worker.submit(direct, alias)
        second = worker.submit(handle, original)
        right = seen[1].base
        assert right >= left + 512
        second.wait(timeout=30)
        assert reports == [right]
        assert seen[0].base == left
    finally:
        first.wait(timeout=30)
    assert reports == [right, left]
    for block in seen:
        with pytest.raises(ValueError, match="closed"):
            _ = block.base
    replacement = _allocate(memory, 72, 512)
    assert replacement.base == memory.get_base_addr(coreid=72).base
    memory.free_local([replacement])


def test_run_local_wait_timeout(worker, pool_program):
    memory = worker.device_memory()
    hold, release = os.pipe()
    seen = []

    def bind(run, args, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        seen.append(block)
        args.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        args.add_scalar(hold)
        return args

    handle = _pool_handle(worker, pool_program, gated=True, bind=bind)
    outstanding = None
    try:
        outstanding = worker.submit(handle, TaskArgs())
        with pytest.raises(TimeoutError, match="timed out"):
            outstanding.wait(timeout=0)
        later = _allocate(memory, 72, 512)
        assert later.base == seen[0].base + 512
        memory.free_local([later])
    finally:
        os.close(release)
        try:
            if outstanding is not None:
                outstanding.wait(timeout=30)
        finally:
            os.close(hold)
    with pytest.raises(ValueError, match="closed"):
        _ = seen[0].base
    replacement = _allocate(memory, 72, 512)
    assert replacement.base == memory.get_base_addr(coreid=72).base
    memory.free_local([replacement])


@pytest.mark.parametrize("failure", ["bind", "refused", "unknown", "wait", "report"])
def test_run_local_submission_rollback(worker, pool_program, monkeypatch, failure):
    seen = []

    def fail(*_):
        if failure == "refused":
            raise RunPreparationRefused("injected failure")
        raise RuntimeError("injected failure")

    def bind(run, args, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        seen.append(block)
        if failure == "bind":
            fail()
        args.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        if failure == "report":
            run.on_success = fail
        return args

    handle = _pool_handle(worker, pool_program, bind=bind)
    if failure in ("unknown", "refused"):
        monkeypatch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", fail)
    if failure == "wait":
        native = SimpleNamespace(wait=fail, _owner_recovery_required=True, lane_poisoned=False)
        monkeypatch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", lambda *_: native)
    with pytest.raises((RuntimeError, RunPreparationRefused), match="injected failure"):
        worker.submit(handle, TaskArgs()).wait(timeout=30)
    if failure in ("unknown", "wait"):
        assert seen[0].identity in worker._fixed_allocations
        assert worker._fixed_by_window
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.device_memory().free_local(seen)
    else:
        with pytest.raises(ValueError, match="closed"):
            _ = seen[0].base
        assert not worker._fixed_allocations
        assert not worker._fixed_by_window


@pytest.mark.parametrize("refused", [False, True])
def test_local_allocation_after_native_submit_error(worker, pool_program, monkeypatch, refused):
    handle = _pool_handle(worker, pool_program)
    memory = worker.device_memory()
    fixed = _allocate(memory, 72, 128)
    ordinary = memory.alloc_local([36], shape=(128,), dtype=DataType.UINT8)[0]
    args = TaskArgs()
    args.add_tensor(fixed.tensor((128,), DataType.UINT8), TensorArgType.INOUT)
    error = RunPreparationRefused if refused else RuntimeError

    def fail(*_args, **_kwargs):
        raise error("native submit failed")

    monkeypatch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", fail)
    with pytest.raises(error, match="native submit failed"):
        worker.submit(handle, args)
    if refused:
        memory.free_local([fixed, ordinary])
        replacement = _allocate(memory, 72, 128)
        memory.free_local([replacement])
        return
    for allocation in (fixed, ordinary):
        with pytest.raises(RuntimeError, match="unconfirmed"):
            memory.free_local([allocation])
    with pytest.raises(RuntimeError, match="unconfirmed"):
        memory.alloc_local([0], shape=(128,), dtype=DataType.UINT8)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.copy_to(fixed, bytearray(1))
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.copy_from(bytearray(1), fixed)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.submit(handle, args)


def test_completion_lost_before_fixed_publication(worker, pool_program, monkeypatch):
    handle = _pool_handle(worker, pool_program)
    memory = worker.device_memory()
    held = _allocate(memory, 36, 128)
    args = TaskArgs()
    args.add_tensor(held.tensor((128,), DataType.UINT8), TensorArgType.INOUT)

    def fail_wait(_timeout):
        raise RuntimeError("native completion lost")

    native = SimpleNamespace(wait=fail_wait, _owner_recovery_required=True, lane_poisoned=False)
    monkeypatch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", lambda *_: native)
    previous = worker.submit(handle, args)
    for core in (0, 72):
        memory.get_base_addr(coreid=core)
    burn = worker._burn_buffer_identity
    calls = 0

    def lose_completion():
        nonlocal calls
        calls += 1
        identity = burn()
        if calls == 2:
            # Retire the other Core's run after placement but before publication.
            with pytest.raises(RuntimeError, match="native completion lost"):
                previous.wait(timeout=0)
        return identity

    monkeypatch.setattr(worker, "_burn_buffer_identity", lose_completion)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        memory.alloc_local([0, 72], shape=(512,), dtype=DataType.UINT8)
    assert calls == 2
    assert set(worker._fixed_allocations) == {held.identity}
    assert not worker._run_local_allocations


def _hbg_handle(worker, pool_program, pools):
    binary, child = pool_program
    return worker.register(
        build_hbg_callable(
            signature=[],
            pools=pools,
            func_name="aicpu_orchestration_entry",
            binary=binary,
            children=[(0, child)],
        )
    )


@pytest.mark.parametrize("failure", ["duplicate", "size", "capacity"])
def test_hbg_partial_binding_rollback(worker, pool_program, failure):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=36)
    (block,) = memory.alloc_local([36], shape=(128,), dtype=DataType.UINT8)
    last = {"duplicate": (72, 512), "size": (36, 5), "capacity": (36, root.nbytes)}
    handle = _hbg_handle(worker, pool_program, ((72, 4096), last[failure]))
    events = []
    with SramBinding(worker) as batch:
        batch.callback(events.append, "release")
    with pytest.raises(MemoryError if failure == "capacity" else ValueError):
        batch.launch(handle, TaskArgs(), before_submit=lambda: events.append("write"))
    assert events == ["release"]
    with SramBinding(worker) as retry:
        pass
    retry.close()
    reused = memory.alloc_local([72], shape=(4096,), dtype=DataType.UINT8)
    assert reused[0].base == memory.get_base_addr(coreid=72).base
    memory.free_local([block, *reused])


def test_hbg_dynamic_core_alias_rolls_back(worker, pool_program):
    class CoreIndex:
        def __index__(self):
            return 72

    handle = _hbg_handle(worker, pool_program, ((72, 4096), (lambda _: CoreIndex(), 512)))
    with pytest.raises(ValueError, match="distinct non-negative Core IDs"):
        worker.submit(handle, TaskArgs()).wait(timeout=30)
    assert not worker._run_local_allocations


@pytest.mark.parametrize("corrupt", [None, "device", "window", "pool", "counter"])
def test_hbg_completion_report(worker, pool_program, tmp_path, monkeypatch, corrupt):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=72)
    memory.bind_input(root.tensor((32,), DataType.UINT8), shape=(32,), dtype=DataType.UINT8)
    fixed = _allocate(memory, 72, 64)
    (scratch,) = memory.alloc_local([72], shape=(73,), dtype=DataType.UINT8)
    handle = _hbg_handle(worker, pool_program, ((72, 4096),))
    config = CallConfig()
    config.output_prefix = str(tmp_path)
    path = tmp_path / "wse_sram.json"
    # A native completion time and a per-run report are independent of the user's wait.
    native = SimpleNamespace(wait=lambda _: True, lane_poisoned=False)
    monkeypatch.setattr(type(worker._chip_worker), "_submit_chip_run_direct", lambda *_: native)
    run = worker.submit(handle, TaskArgs(), config)
    late = _allocate(memory, 72, 512)
    pool = {"core": 72, "base": root.base + 384, "bytes": 4096, "counter_bytes": 8}
    region = {"owner": 72, "base": root.base, "capacity": root.nbytes, "reserve": 0}
    report = {"device_id": 0, "cores": [region], "hbg_pools": [pool]}
    if corrupt == "device":
        report["device_id"] += 1
    elif corrupt == "window":
        region["base"] += 1
    elif corrupt == "pool":
        pool["bytes"] += 1
    elif corrupt == "counter":
        pool["counter_bytes"] += 1
    original = json.dumps(report)
    path.write_text(original)
    if corrupt:
        with pytest.raises(ValueError):
            run.wait(timeout=30)
        assert path.read_text() == original
    else:
        run.wait(timeout=30)
        saved = json.loads(path.read_text())
        (layout,) = saved.pop("hbg_layout")
        assert saved == report
        assert (layout["pool_base"], layout["pool_bytes"], layout["counter_bytes"]) == (pool["base"], 4096, 8)
        assert [(r["kind"], r["offset"], r["reserved"]) for r in layout["fixed_ranges"]] == [
            ("bound_input", 0, 32),
            ("allocation", 128, 128),
            ("allocation", 256, 128),
        ]
    # Both success and a reporting error follow confirmed native completion.
    recycled = _allocate(memory, 72, 4096)
    assert recycled.base == root.base + 384
    memory.free_local([late, fixed, scratch, recycled])


@pytest.mark.parametrize(
    "start, size, stride, expected",
    [
        (0, 1, 1, 128),
        (0, 511, 1, 512),
        (0, 512, 1, 512),
        (0, 513, 1, 640),
        (384, 2, 128, 640),  # Protect both endpoints and the stride gap.
        (512, 1, 1, 0),  # The entire pool fits before this view.
    ],
)
def test_run_local_excludes_own_window_view(worker, pool_program, start, size, stride, expected):
    memory = worker.device_memory()
    root = memory.get_base_addr(coreid=72)
    offsets = []

    def bind(run, snapshot, _config):
        (block,) = run.alloc_local([72], shape=(512,), dtype=DataType.UINT8)
        offsets.append(block.base - root.base)
        snapshot.add_tensor(block.tensor((512,), DataType.UINT8), TensorArgType.INOUT)
        return snapshot

    binary, child = pool_program
    program = ChipCallable.build(
        signature=[ArgDirection.INOUT, ArgDirection.INOUT],
        func_name="aicpu_orchestration_entry",
        binary=binary,
        children=[(0, child)],
    )
    handle = worker.register(_LocalProgram(program, bind))
    view = (root + start).tensor((size,), DataType.UINT8, strides=(stride,))
    for tensor in (view, root.tensor((root.nbytes,), DataType.UINT8), root.tensor((128,), DataType.UINT8)):
        args = TaskArgs()
        args.add_tensor(tensor, TensorArgType.INOUT)
        if tensor.shapes[0] == root.nbytes:
            with pytest.raises(MemoryError, match="Core 72"):
                worker.submit(handle, args)
        else:
            worker.submit(handle, args).wait(timeout=30)
        assert not worker._run_local_allocations
    assert offsets == [expected, 128]
