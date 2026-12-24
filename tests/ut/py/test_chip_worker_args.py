# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared Tensor arguments at the synchronous ChipWorker boundary."""

import ctypes
import gc
import threading
import weakref
from unittest.mock import MagicMock

import pytest
from simpler import WorkerSpec, buffer_export
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    ImportRegistry,
    TensorTransfer,
    create_host_shared_buffer,
    mint_owner_instance_id,
    wrap_device_malloc,
)
from simpler.orchestrator import Orchestrator
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipWorker,
    CoreSwimlaneCaptureFailed,
    DataType,
    RunPreparationRefused,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import Worker, _Lifecycle

from simpler_setup.runtime_builder import RuntimeBuilder


@pytest.mark.parametrize("disable_pgo", [None, 1, "true"])
def test_worker_rejects_non_boolean_disable_pgo(disable_pgo):
    with pytest.raises(TypeError, match="disable_pgo must be a bool"):
        Worker(level=2, platform="a5sim", runtime="host_build_graph", disable_pgo=disable_pgo)
    with pytest.raises(TypeError, match="disable_pgo must be a bool"):
        ChipWorker().init(device_id=0, bins=None, disable_pgo=disable_pgo)


@pytest.mark.parametrize(
    ("level", "platform", "runtime"),
    [
        (1, "a5sim", "host_build_graph"),
        (2, "a2a3sim", "host_build_graph"),
        (3, "a5sim", "tensormap_and_ringbuffer"),
    ],
)
def test_worker_rejects_disabling_pgo_outside_a5_hbg(level, platform, runtime):
    with pytest.raises(ValueError, match="requires an A5 host_build_graph Worker at level 2 or 3"):
        Worker(level=level, platform=platform, runtime=runtime, disable_pgo=True)


@pytest.mark.parametrize("profile", [{}, {"comm_profile": None}], ids=["omitted", "none"])
def test_a6_single_device_worker_constructors(profile):
    Worker(level=2, device_id=0, platform="a6", runtime="host_build_graph", **profile).close()
    Worker(WorkerSpec(2, device_id=0), platform="a6", runtime="host_build_graph", **profile).close()


def test_a6_worker_requires_single_device_hbg():
    chip = WorkerSpec(2, device_id=0)
    group = WorkerSpec(3, children=[chip, WorkerSpec(2, device_id=1)])
    with pytest.raises(ValueError, match="single-device"):
        Worker(group, platform="a6", runtime="host_build_graph")
    with pytest.raises(ValueError, match="single-device"):
        Worker(chip, platform="a6", runtime="host_build_graph", comm_profile="sim")
    with pytest.raises(ValueError, match="host_build_graph"):
        Worker(chip, platform="a6", runtime="tensormap_and_ringbuffer")
    with pytest.raises(ValueError, match="single-device"):
        Worker(level=3, platform="a6", runtime="host_build_graph", device_ids=[0, 1])
    with pytest.raises(ValueError, match="single-device"):
        Worker(level=2, platform="a6", runtime="host_build_graph", comm_profile="sim")
    with pytest.raises(ValueError, match="host_build_graph"):
        Worker(level=2, platform="a6", runtime="tensormap_and_ringbuffer")


def test_a6_worker_release_does_not_require_cyclic_gc():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        worker = Worker(level=2, platform="a6", runtime="host_build_graph", device_id=0)
        ref = weakref.ref(worker)
        worker.close()
        del worker
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_a6_calendar_submission_contract():
    target = ChipCallable.build(signature=[], func_name="test", binary=b"x", children=[])
    worker = Worker(level=2, platform="a6", runtime="host_build_graph", device_id=0)
    try:
        with pytest.raises(NotImplementedError, match="VMM"):
            worker._vmm_request(0, buffer_export._ControlOp.ALLOCATE, 64)
        handle = worker.register(target)
        state = worker._resolve_handle(handle, expected_namespace="LOCAL_CHIP")
        cfg = CallConfig()
        with pytest.raises(ValueError, match="outer_calendar_hash"):
            worker._validate_chip_submit_config(state, cfg)
        cfg.outer_calendar_hash = 0
        worker._validate_chip_submit_config(state, cfg)
        for flag, message in (
            ("enable_core_swimlane", "Core Swimlane"),
            ("enable_chip_swimlane", "Chip Swimlane"),
            ("enable_pmu", "PMU"),
        ):
            setattr(cfg, flag, True)
            with pytest.raises(ValueError, match=message):
                worker._validate_chip_submit_config(state, cfg)
            setattr(cfg, flag, False)
    finally:
        worker.close()


def test_register_validates_callable_pgo_option():
    target = ChipCallable.build(signature=[], func_name="test", binary=b"x", children=[])
    worker = Worker(level=2, platform="a2a3sim", runtime="host_build_graph")
    try:
        with pytest.raises(TypeError, match="disable_pgo must be a bool"):
            worker.register(target, disable_pgo=1)  # pyright: ignore[reportArgumentType] -- exercise runtime validation
        with pytest.raises(ValueError, match="requires a ChipCallable on an A5 host_build_graph"):
            worker.register(target, disable_pgo=True)
        assert worker.register(target).hashid
    finally:
        worker.close()


def test_a5_hbg_submission_entry_requires_outer_calendar_hash(monkeypatch):
    target = ChipCallable.build(signature=[], func_name="test", binary=b"x", children=[])

    l2 = Worker(level=2, platform="a5sim", runtime="host_build_graph")
    try:
        l2._chip_worker = MagicMock()
        l2._lifecycle = _Lifecycle.READY
        default_handle = l2.register(target)
        no_pgo_handle = l2.register(target, disable_pgo=True)

        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            l2.run(default_handle)
        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            l2.submit(default_handle)
        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            l2.prepare_submission(default_handle, caller_stream=1)

        state_no_pgo = l2._resolve_handle(no_pgo_handle, expected_namespace="LOCAL_CHIP")
        state_default = l2._resolve_handle(default_handle, expected_namespace="LOCAL_CHIP")
        for mode in ("default", "graph_only", "disabled"):
            cfg = CallConfig()
            cfg.calendar_pgo_mode = mode
            with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
                l2.submit(default_handle, config=cfg)
            l2._validate_outer_calendar_hash_for_chip_submit(state_no_pgo, cfg)
            for bucket in (0, 7, (1 << 64) - 1):
                cfg.outer_calendar_hash = bucket
                l2._validate_outer_calendar_hash_for_chip_submit(state_default, cfg)
    finally:
        l2._lifecycle = _Lifecycle.NEW
        l2._chip_worker = None
        l2.close()

    # Workers with Calendar caching disabled or unavailable do not require outer_calendar_hash.
    for platform, runtime, disable_pgo in (
        ("a5sim", "host_build_graph", True),
        ("a6", "host_build_graph", True),
        ("a5sim", "tensormap_and_ringbuffer", False),
        ("a2a3sim", "host_build_graph", False),
        ("wsesim", "host_build_graph", False),
    ):
        other = Worker(level=2, platform=platform, runtime=runtime, disable_pgo=disable_pgo)
        try:
            handle = other.register(target)
            state = other._resolve_handle(handle, expected_namespace="LOCAL_CHIP")
            other._validate_chip_submit_config(state, CallConfig())
        finally:
            other.close()

    # L3 Orchestrator.submit_next_level and submit_next_level_group enforce the same rule on LOCAL_CHIP.
    l3 = Worker(level=3, platform="a5sim", runtime="host_build_graph", device_ids=[0, 1], num_sub_workers=0)
    try:
        l3_handle = l3.register(target)
        l3_no_pgo = l3.register(target, disable_pgo=True)
        fake_cpp_orch = MagicMock()
        orch = Orchestrator(fake_cpp_orch, worker=l3)
        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            orch.submit_next_level(l3_handle, TaskArgs(), worker=0)
        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            orch.submit_next_level_group(l3_handle, [TaskArgs(), TaskArgs()], workers=[0, 1])
        assert fake_cpp_orch.submit_next_level.call_count == 0
        assert fake_cpp_orch.submit_next_level_group.call_count == 0

        orch.submit_next_level(l3_no_pgo, TaskArgs(), worker=0)
        explicit_zero = CallConfig()
        explicit_zero.outer_calendar_hash = 0
        orch.submit_next_level(l3_handle, TaskArgs(), explicit_zero, worker=0)
        orch.submit_next_level_group(l3_handle, [TaskArgs(), TaskArgs()], explicit_zero, workers=[0, 1])
        assert fake_cpp_orch.submit_next_level.call_count == 2
        assert fake_cpp_orch.submit_next_level_group.call_count == 1
    finally:
        l3.close()


@pytest.mark.parametrize(
    ("platform", "runtime"),
    [
        pytest.param("a2a3sim", "host_build_graph", marks=pytest.mark.ut_arches("a2a3")),
        pytest.param("a5sim", "tensormap_and_ringbuffer", marks=pytest.mark.ut_arches("a5")),
    ],
)
def test_chip_worker_rejects_disabling_pgo_on_unsupported_runtime(platform, runtime):
    bins = RuntimeBuilder(platform).get_binaries(runtime)
    worker = ChipWorker()
    try:
        with pytest.raises(RuntimeError, match="this runtime module cannot disable Calendar PGO"):
            worker.init(device_id=0, bins=bins, disable_pgo=True)
        assert not worker.initialized
        worker.init(device_id=0, bins=bins)
        assert worker.initialized
    finally:
        worker.finalize()
    assert not worker.initialized


@pytest.mark.ut_arches("a5")
def test_calendar_pgo_c_api_rejects_late_changes():
    bins = RuntimeBuilder("a5sim").get_binaries("host_build_graph")
    ctypes.CDLL(str(bins.sim_context_path), mode=ctypes.RTLD_GLOBAL)
    runtime = ctypes.CDLL(str(bins.host_path), mode=ctypes.RTLD_LOCAL)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    runtime.create_device_context.argtypes = []
    runtime.create_device_context.restype = pointer
    runtime.destroy_device_context.argtypes = [pointer]
    runtime.destroy_device_context.restype = None
    runtime.simpler_disable_calendar_pgo_ctx.argtypes = [pointer]
    runtime.simpler_disable_calendar_pgo_ctx.restype = ctypes.c_int
    runtime.simpler_init.argtypes = [
        pointer,
        ctypes.c_int,
        pointer,
        size,
        pointer,
        size,
        pointer,
        size,
        pointer,
        pointer,
        ctypes.c_uint64,
    ]
    runtime.simpler_init.restype = ctypes.c_int
    runtime.finalize_device.argtypes = [pointer]
    runtime.finalize_device.restype = ctypes.c_int
    ctx = runtime.create_device_context()
    assert ctx
    try:
        assert runtime.simpler_disable_calendar_pgo_ctx(ctx) == 0
        assert runtime.simpler_init(ctx, 0, None, 0, None, 0, None, 0, None, None, 0) == 0
        try:
            assert runtime.simpler_disable_calendar_pgo_ctx(ctx) == -1003  # PTO_RUNTIME_ERR_INVALID_STATE
        finally:
            assert runtime.finalize_device(ctx) == 0
    finally:
        runtime.destroy_device_context(ctx)


@pytest.fixture
def backing():
    buffer = create_host_shared_buffer(32, mint_owner_instance_id(), 1)
    ctypes.c_float.from_address(buffer.base + 4).value = 7.0
    yield buffer
    buffer.close()


@pytest.fixture
def chip():
    class Native:
        initialized = True
        device_id = 0

        def __init__(self):
            self.runs = []
            self.fail_run = False
            self.fail_finalize = False

        def _validate_execution_context(self):
            pass

        def register_callable(self, *_):
            pass

        def run(self, slot, args, config):
            # A native boundary accepts only the materialized POD.
            assert isinstance(args, ChipStorageTaskArgs)
            self.runs.append(args)
            if self.fail_run:
                raise RuntimeError("unproven completion")
            if args.tensor_count():
                tensor = args.tensor(0)
                assert tensor.address_space == AddressSpace.HOST
                assert args.transfer(0) in (TensorTransfer.H2D, TensorTransfer.NONE)
                ctypes.c_float.from_address(tensor.data).value += 5.0

        def finalize(self):
            if self.fail_finalize:
                raise RuntimeError("teardown failed")
            self.initialized = False

    worker = ChipWorker()
    worker._impl = Native()
    handle = worker.register_callable(
        ChipCallable.build(signature=[ArgDirection.INOUT], func_name="test", binary=b"x", children=[])
    )
    yield worker, handle
    worker._impl.fail_finalize = False
    worker.finalize()


def args_for(buffer, *, scalar=True):
    args = TaskArgs()
    args.add_tensor(Tensor(buffer, shapes=(2,), dtype=DataType.FLOAT32, byte_offset=4), TensorArgType.INOUT)
    if scalar:
        args.add_scalar(0x8000000000000001)
    return args


def test_chip_materialization_requires_a_view_within_chip_rank(chip, backing):
    worker, handle = chip
    x = backing.tensor((2, 1, 1, 1, 1, 4), DataType.FLOAT32)
    args = TaskArgs()
    args.add_tensor(x, TensorArgType.INOUT)
    with pytest.raises(ValueError, match="ChipTensor supports at most 5 dimensions, got 6"):
        worker.run(handle, args)
    assert not worker._impl.runs

    args.clear()
    args.add_tensor(x[1], TensorArgType.INOUT)
    worker.run(handle, args)
    assert worker._impl.runs[0].tensor(0).shapes == (1, 1, 1, 1, 4)
    assert ctypes.c_float.from_address(backing.base + 16).value == 5.0


def test_h2d_preserves_singleton_stride(chip, backing):
    worker, handle = chip
    args = TaskArgs()
    args.add_tensor(Tensor(backing, shapes=(4, 1), strides=(1, 9), dtype=DataType.FLOAT32), TensorArgType.INOUT)
    worker.run(handle, args)
    submitted = worker._impl.runs[0].tensor(0)
    assert tuple(submitted.strides) == (1, 9)


def test_host_view_uses_common_materializer_and_closes_import(chip, backing, monkeypatch):
    worker, handle = chip
    args = args_for(backing)
    imports = []
    original = ImportRegistry._materialize_locked

    def materialize(registry, descriptor):
        result = original(registry, descriptor)
        imports.append(result)
        # Accepted views and scalar bits are independent of the source container.
        args.clear()
        return result

    monkeypatch.setattr(ImportRegistry, "_materialize_locked", materialize)
    worker.run(handle, args)
    assert ctypes.c_float.from_address(backing.base + 4).value == 12.0
    native = worker._impl.runs[0]
    assert native.tensor(0).shapes == (2,)
    assert native.scalar(0) == 0x8000000000000001
    assert imports[0].shm._mmap is None


@pytest.mark.parametrize("reason", ["device", "grant", "strided"])
def test_whole_call_rejection_precedes_any_import(chip, backing, monkeypatch, reason):
    worker, handle = chip
    args = args_for(backing, scalar=False)
    if reason == "device":
        buffer = wrap_device_malloc(1, 8, mint_owner_instance_id(), 2)
        args.add_tensor(Tensor(buffer, shapes=(2,), dtype=DataType.FLOAT32))
    elif reason == "grant":
        backing.access = AccessMode.READ
        args.add_tensor(Tensor(backing, shapes=(1,), dtype=DataType.FLOAT32))
        args.set_tag(1, TensorArgType.OUTPUT_EXISTING)
    else:
        args = TaskArgs()
        args.add_tensor(Tensor(backing, shapes=(1,), dtype=DataType.FLOAT32))
        args.add_tensor(Tensor(backing, shapes=(2,), strides=(2,), dtype=DataType.FLOAT32))

    def forbidden(*_):
        raise AssertionError("invalid call reached import")

    monkeypatch.setattr(ImportRegistry, "_materialize_locked", forbidden)
    with pytest.raises((ValueError, RuntimeError), match="DEVICE|grant|READ|HOST|transfer|contiguous"):
        worker.run(handle, args)
    assert worker._impl.runs == []


def test_partial_bind_failure_closes_import_and_allows_retry(chip, backing, monkeypatch):
    worker, handle = chip
    args = args_for(backing, scalar=False)
    original = ImportRegistry._materialize_locked
    imports = []

    def materialize(registry, descriptor):
        if imports:
            raise RuntimeError("bind failed")
        result = original(registry, descriptor)
        imports.append(result)
        return result

    second = create_host_shared_buffer(32, mint_owner_instance_id(), 2)
    try:
        args.add_tensor(Tensor(second, shapes=(1,), dtype=DataType.FLOAT32))
        with monkeypatch.context() as patch:
            patch.setattr(ImportRegistry, "_materialize_locked", materialize)
            with pytest.raises(RuntimeError, match="bind failed"):
                worker.run(handle, args)
    finally:
        second.close()
    assert imports[0].shm._mmap is None
    assert worker._impl.runs == []
    worker.run(handle, args_for(backing))
    assert len(worker._impl.runs) == 1


def test_unproven_run_keeps_import_through_failed_teardown(chip, backing, monkeypatch):
    worker, handle = chip
    original = ImportRegistry._materialize_locked
    imports = []

    def materialize(registry, descriptor):
        result = original(registry, descriptor)
        imports.append(result)
        return result

    monkeypatch.setattr(ImportRegistry, "_materialize_locked", materialize)
    worker._impl.fail_run = True
    with pytest.raises(RuntimeError, match="unproven completion"):
        worker.run(handle, args_for(backing))
    assert imports[0].shm._mmap is not None
    worker._impl.fail_run = False
    with pytest.raises(RuntimeError, match="finalize"):
        worker.run(handle, args_for(backing))
    assert len(worker._impl.runs) == 1
    worker._impl.fail_finalize = True
    with pytest.raises(RuntimeError, match="teardown failed"):
        worker.finalize()
    assert imports[0].shm._mmap is not None
    worker._impl.fail_finalize = False
    worker.finalize()
    assert imports[0].shm._mmap is None


def test_scalar_only_call_preserves_exact_bits(chip):
    worker, handle = chip
    args = TaskArgs()
    args.add_scalar(0xFFFFFFFFFFFFFFFF)
    args.add_scalar(0x80000000)
    worker.run(handle, args)
    assert worker._impl.runs[0].tensor_count() == 0
    assert [worker._impl.runs[0].scalar(i) for i in range(2)] == [0xFFFFFFFFFFFFFFFF, 0x80000000]


def test_finalize_waits_until_the_public_run_releases_its_imports(chip, backing, monkeypatch):
    worker, handle = chip
    run_entered = threading.Event()
    finish_run = threading.Event()
    finalize_attempted = threading.Event()
    native_finalized = threading.Event()
    errors = []
    original_run = worker._impl.run
    original_finalize = worker._impl.finalize
    lock = threading.Lock()

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == "finalizer":
                finalize_attempted.set()
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def run(*args):
        original_run(*args)
        run_entered.set()
        assert finish_run.wait(5)

    def finalize():
        native_finalized.set()
        original_finalize()

    def checked(fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    monkeypatch.setattr(worker, "_run_lock", ObservedLock())
    monkeypatch.setattr(worker._impl, "run", run)
    monkeypatch.setattr(worker._impl, "finalize", finalize)
    runner = threading.Thread(target=checked, args=(lambda: worker.run(handle, args_for(backing)),))
    finalizer = threading.Thread(target=checked, args=(worker.finalize,), name="finalizer")
    runner.start()
    try:
        assert run_entered.wait(5)
        finalizer.start()
        assert finalize_attempted.wait(5)
        assert not native_finalized.is_set()
        assert worker._argument_imports.require(backing.identity).shm._mmap is not None
    finally:
        finish_run.set()
        runner.join(5)
        if finalizer.ident is not None:
            finalizer.join(5)
    assert not runner.is_alive() and not finalizer.is_alive()
    assert not errors
    assert native_finalized.is_set()
    assert worker._argument_imports is None


def test_invalid_config_does_not_retain_imports(chip, backing):
    worker, handle = chip
    with pytest.raises(AttributeError):
        worker.run(handle, args_for(backing), no_such_config_field=1)
    assert worker._argument_imports is None
    assert worker._impl.runs == []
    worker.run(handle, args_for(backing))
    assert len(worker._impl.runs) == 1


def test_host_none_request_survives_public_binding(chip, backing):
    worker, handle = chip
    args = TaskArgs()
    args.add_tensor(Tensor(backing, shapes=(2,), dtype=DataType.FLOAT32), transfer=TensorTransfer.NONE)
    worker.run(handle, args)
    assert worker._impl.runs[0].transfer(0) == TensorTransfer.NONE


@pytest.mark.parametrize("direction", [ArgDirection.OUT, ArgDirection.INOUT])
def test_host_control_grant_checked_against_callable_before_import(chip, backing, monkeypatch, direction):
    worker, _ = chip
    handle = worker.register_callable(
        ChipCallable.build(signature=[direction], func_name="write", binary=b"y", children=[])
    )
    backing.access = AccessMode.READ
    args = TaskArgs()
    args.add_tensor(
        Tensor(backing, shapes=(2,), dtype=DataType.FLOAT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
    )

    def forbidden(*_):
        raise AssertionError("readonly host control reached import")

    monkeypatch.setattr(ImportRegistry, "_materialize_chip_args", forbidden)
    with pytest.raises(ValueError, match="HOST/NONE.*grant"):
        worker.run(handle, args)
    assert worker._impl.runs == []
    assert worker._argument_imports is None


@pytest.mark.parametrize(
    "failure",
    [
        RunPreparationRefused("prepare_native_run failed with code -1000"),
        CoreSwimlaneCaptureFailed("Core Swimlane capture failed"),
    ],
    ids=["prepare_refused", "core_swimlane_capture_failed"],
)
def test_safe_native_failure_releases_imports_and_allows_retry(chip, backing, monkeypatch, failure):
    worker, handle = chip
    args = args_for(backing)
    imports = []
    original = ImportRegistry._materialize_locked

    def materialize(registry, descriptor):
        result = original(registry, descriptor)
        imports.append(result)
        return result

    def fail_run(*_):
        raise failure

    monkeypatch.setattr(ImportRegistry, "_materialize_locked", materialize)
    with monkeypatch.context() as patch:
        patch.setattr(worker._impl, "run", fail_run)
        with pytest.raises(type(failure)) as error:
            worker.run(handle, args)
        assert error.value is failure
    assert imports[0].shm._mmap is None
    assert worker._argument_imports is None
    worker.run(handle, args)
    assert len(worker._impl.runs) == 1
