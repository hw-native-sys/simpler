# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415, E402
"""Unit tests for Worker (Python L3 wrapper over _Worker).

Tests use SubWorker (fork/shm) as the only worker type — no NPU device required.
Each test verifies a distinct aspect of the L3 scheduling pipeline.
"""

import _thread
import contextlib
import ctypes
import dis
import gc
import inspect
import multiprocessing.shared_memory as shared_memory_mod
import signal
import struct
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import Any, Optional, cast
from unittest.mock import call, patch

import pytest
import simpler.orchestrator as orch_mod
import simpler.worker as worker_mod
from _task_interface import MAX_REGISTERED_CALLABLE_IDS  # pyright: ignore[reportMissingImports]
from simpler import WorkerSpec
from simpler.callable_identity import (
    CallableHandle,
    build_chip_callable_descriptor,
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
)
from simpler.comm_domain import DomainConfig
from simpler.task_interface import (
    MAILBOX_ERROR_MSG_SIZE,
    MAILBOX_OFF_ERROR_MSG,
    CallConfig,
    ChipCallable,
    CommMarkerCleanupError,
    DataType,
    GroupTaskArgs,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
    WorkerType,
    _Worker,
    mailbox_run_entry_count,
)
from simpler.worker import (
    _CONTROL_REQUEST,
    _CTRL_PY_REGISTER,
    _CTRL_PY_UNREGISTER,
    _CTRL_UNREGISTER,
    _IDLE,
    _OFF_STATE,
    RunHandle,
    Worker,
    _buffer_field_addr,
    _mailbox_addr,
    _mailbox_extent,
    _mailbox_load_i32,
    _mailbox_load_u64,
    _mailbox_store_i32,
    _mailbox_store_u64,
    _pack_py_callable_payload,
)
from simpler.worker_level import WorkerLevel


def _native_control_payload(recorder, worker_id, payload, *, fail=None):
    from simpler.comm_provider import ProviderReleaseResult, ProviderReleaseStatus
    from simpler.comm_provider_control import (
        DelegatedRegionOperation,
        DelegatedReleaseReply,
        DelegatedReleaseReplyTag,
        encode_reply,
        parse_request,
        publish_reply,
    )

    staged = bytearray(payload)
    envelope = parse_request(staged)
    if envelope.operation is not DelegatedRegionOperation.DELEGATED_RELEASE:
        raise AssertionError("native fake expected a delegated release")
    recorder.append((worker_id, int(envelope.transaction_id)))
    committed = encode_reply(
        DelegatedReleaseReply(
            tag=DelegatedReleaseReplyTag.RELEASED,
            session_instance_id=envelope.session_instance_id,
            transaction_id=envelope.transaction_id,
            result=ProviderReleaseResult(
                provider_resource_id=int(envelope.transaction_id),
                status=ProviderReleaseStatus.RELEASED,
            ),
        )
    )
    publish_reply(memoryview(staged), committed)
    if fail is not None:
        raise fail
    return bytes(staged)


from ._harness import (
    TEST_WALL_BUDGET_S,
    ObservedCondition,
    chip_callable,
    fake_chip_l3,
    install_fake_chip,
    requires_sim_binaries,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TEST_WALL_BUDGET_S = TEST_WALL_BUDGET_S


def _wait_for_observed_state(predicate, failure_message: str) -> None:
    deadline = time.monotonic() + _TEST_WALL_BUDGET_S
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(failure_message)
        time.sleep(0.001)


def _make_shared_counter():
    """Allocate a 4-byte shared counter accessible from forked subprocesses."""
    shm = SharedMemory(create=True, size=4)
    buf = shm.buf
    assert buf is not None
    struct.pack_into("i", buf, 0, 0)
    return shm, buf


def _read_counter(buf) -> int:
    return struct.unpack_from("i", buf, 0)[0]


def _increment_counter(buf) -> None:
    v = struct.unpack_from("i", buf, 0)[0]
    struct.pack_into("i", buf, 0, v + 1)


def _add_counter(buf, delta: int) -> None:
    v = struct.unpack_from("i", buf, 0)[0]
    struct.pack_into("i", buf, 0, v + delta)


def _set_flag(buf, offset: int, value: int) -> None:
    struct.pack_into("i", buf, offset, value)


def _get_flag(buf, offset: int) -> int:
    return struct.unpack_from("i", buf, offset)[0]


class _ObservedLock:
    def __init__(self, lock, blocked_attempt: threading.Event) -> None:
        self._lock = lock
        self._blocked_attempt = blocked_attempt
        self._attempts = 0
        self._attempts_lock = threading.Lock()

    def __enter__(self):
        with self._attempts_lock:
            self._attempts += 1
            if self._attempts == 2:
                self._blocked_attempt.set()
        self._lock.acquire()
        return self

    def __exit__(self, *_exc_info):
        self._lock.release()


def _slot_for(worker: Worker, handle: CallableHandle) -> int:
    return worker._identity_registry[handle.digest].slot_id


class _FakeControlResult:
    def __init__(self, worker_type: str, worker_id: int = 0, ok: bool = True, error_message: str = ""):
        self.worker_type = worker_type
        self.worker_id = worker_id
        self.ok = ok
        self.error_message = error_message


def _chip_payload_shm(callable_obj: ChipCallable) -> SharedMemory:
    payload = ctypes.string_at(int(callable_obj.buffer_ptr()), int(callable_obj.buffer_size()))
    shm = SharedMemory(create=True, size=len(payload))
    assert shm.buf is not None
    shm.buf[: len(payload)] = payload
    return shm


@pytest.mark.parametrize("grant", [2, 0, 1024])
def test_chip_process_loop_inits_runs_and_finalizes(monkeypatch, grant):
    events: list[tuple] = []

    class FakeChipWorker:
        _run_slot_grant = grant

        def init(self, *args):
            events.append(("init", *args))

        def finalize(self) -> None:
            events.append(("finalize",))

    def fake_run_chip_main_loop(
        cw, *_args, chip_platform, chip_runtime, prepared=None, granted_sets=1, chip_rank=None, **_kwargs
    ):
        assert chip_rank is None
        assert worker_mod._CHIP_STARTUP_FMT.unpack_from(_args[0], worker_mod._OFF_PIPELINE_LEASE) == (granted_sets, 0)
        assert granted_sets == grant
        events.append(("main_loop", cw, chip_platform, chip_runtime))

    monkeypatch.setattr(worker_mod, "_ChipWorker", FakeChipWorker)
    monkeypatch.setattr(worker_mod, "_run_chip_main_loop", fake_run_chip_main_loop)

    bins = SimpleNamespace(host_path="host.so", aicpu_path="aicpu.so", aicore_path="aicore.bin")
    shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
    try:
        assert shm.buf is not None
        worker_mod._chip_process_loop(
            shm.buf,
            bins,
            7,
            worker_mod.mint_owner_instance_id(),
            worker_mod.mint_owner_instance_id(),
            worker_mod.mint_owner_instance_id(),
            platform="a2a3",
            runtime="tensormap_and_ringbuffer",
        )
        if grant != 2:
            assert worker_mod._mailbox_load_i32(_mailbox_addr(shm) + _OFF_STATE) == worker_mod._INIT_FAILED
            assert f"invalid chip run-slot grant {grant}" in worker_mod._read_error_msg(shm.buf)
            assert [event[0] for event in events] == ["init", "finalize"]
            return
    finally:
        shm.close()
        shm.unlink()

    # Without a measuring parent, zero selects the native bootstrap grant.
    assert events[0] == ("init", "host.so", "aicpu.so", "aicore.bin", "", 7, None, "", "", False, 0, False, 0)
    assert events[1][0] == "main_loop"
    assert events[1][2:] == ("a2a3", "tensormap_and_ringbuffer")
    assert events[2] == ("finalize",)


@pytest.mark.parametrize("measured", [False, True])
def test_chip_child_publishes_native_grant_and_reporting_capability(monkeypatch, measured):
    """Only the initialized backend can tell the parent whether it measures capacity."""
    published_grants: list[int] = []

    class FakeChipWorker:
        _run_slot_grant = 2
        automatic_admission = measured
        has_fixed_memory_windows = True

        def init(self, *args):
            assert args[11] == worker_mod._AUTOMATIC_IDENTITY_DIRECTORY_SETS

        def finalize(self) -> None:
            pass

    def fake_run_chip_main_loop(cw, *_args, granted_sets=1, **_kwargs):
        assert _kwargs["reports_admissible_sets"] is measured
        grant, flags = worker_mod._CHIP_STARTUP_FMT.unpack_from(_args[0], worker_mod._OFF_PIPELINE_LEASE)
        assert granted_sets == grant
        assert flags == worker_mod._CHIP_FIXED_MEMORY_WINDOWS
        published_grants.append(grant)

    monkeypatch.setattr(worker_mod, "_ChipWorker", FakeChipWorker)
    monkeypatch.setattr(worker_mod, "_run_chip_main_loop", fake_run_chip_main_loop)

    shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
    try:
        assert shm.buf is not None
        worker_mod._chip_process_loop(
            shm.buf,
            SimpleNamespace(host_path="host.so", aicpu_path="aicpu.so", aicore_path="aicore.bin"),
            0,
            worker_mod.mint_owner_instance_id(),
            worker_mod.mint_owner_instance_id(),
            worker_mod.mint_owner_instance_id(),
            platform="a5",
            runtime="tensormap_and_ringbuffer",
            automatic_admission=True,
        )
    finally:
        shm.close()
        shm.unlink()

    assert published_grants == [FakeChipWorker._run_slot_grant]


def _dummy_l2_domain(domain_id: int, profile=worker_mod.GLOBAL_DOMAIN_PROFILE_A3_FABRIC, *, handle=None):
    return worker_mod._L2GlobalDomain(
        domain_id=domain_id,
        generation=1,
        domain_rank=0,
        rank_count=1,
        descriptor=worker_mod.GlobalDomainDescriptor(
            version=worker_mod.GLOBAL_DOMAIN_VERSION,
            profile_id=worker_mod.GLOBAL_DOMAIN_PROFILE_IDS[profile],
            domain_rank=0,
            rank_count=1,
            mapping_size=8,
            handle=handle if handle is not None else f"/local-{domain_id}".encode(),
        ),
        local_window_base=0,
        mapping_size=8,
        requested_window_size=8,
    )


class _RecordingImportRegistry:
    def __init__(self) -> None:
        self.close_calls = 0
        self.error: Optional[BaseException] = None

    def close(self) -> None:
        self.close_calls += 1
        if self.error is not None:
            raise self.error


class _RecordingDomainImpl:
    def __init__(self) -> None:
        self.released: list[int] = []
        self.errors: dict[int, BaseException] = {}

    def comm_global_domain_release(self, domain_id: int) -> None:
        self.released.append(int(domain_id))
        error = self.errors.get(int(domain_id))
        if error is not None:
            raise error


def _teardown_identity_allocator():
    from simpler.buffer import LocalEndpointBufferIdentityAllocator

    return LocalEndpointBufferIdentityAllocator(b"\x11\x22\x33\x44\x55\x66\x77\x88")


def _chip_loop_provider_region_store(*, device_id: int = 0, chip_platform: str = ""):
    from simpler.buffer import LocalEndpointBufferIdentityAllocator
    from simpler.comm_provider import (
        DeviceAllocationTarget,
        ProviderRegionStore,
        RegionAllocationContext,
        RegionEnvironmentKind,
    )

    environment = RegionEnvironmentKind.SIM if str(chip_platform).endswith("sim") else RegionEnvironmentKind.ONBOARD
    return ProviderRegionStore(
        RegionAllocationContext(
            environment_kind=environment,
            target=DeviceAllocationTarget(int(device_id)),
        ),
        identity_allocator=LocalEndpointBufferIdentityAllocator(worker_mod.mint_owner_instance_id()),
    )


class _TeardownPartShell:
    def __init__(self, part, spec) -> None:
        self.part = part
        self.spec = spec
        self.release_count = 0
        self.release_step_failures = []
        self._local_base = 0x1000 if part.name == "PAYLOAD" else 0x2000

    def materialize(self, identity, diagnostics=None):
        from _task_interface import AccessMode, AddressSpace, BackendKind
        from simpler.buffer import Buffer, intern_worker_path

        del diagnostics
        token = f"smp_{self.part.name.lower()}{id(self):016x}"[:32]
        return Buffer(
            identity=identity,
            owner_worker_path_id=intern_worker_path(""),
            address_space=AddressSpace.HOST,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.POSIX_SHM,
            nbytes=int(self.spec.logical_bytes),
            body=token.encode("ascii"),
            shm=None,
            base=int(self._local_base),
        )

    def zero_bytes(self, offset: int, nbytes: int) -> None:
        del offset, nbytes

    def release_once(self):
        self.release_count += 1
        if self.release_step_failures:
            return self.release_step_failures[0]
        return None


class _TeardownShellFactory:
    def __init__(self) -> None:
        self.payloads: list[_TeardownPartShell] = []
        self.counters: list[_TeardownPartShell] = []

    def __call__(self, context, part, spec):
        del context
        shell = _TeardownPartShell(part, spec)
        if part.name == "PAYLOAD":
            self.payloads.append(shell)
        else:
            self.counters.append(shell)
        return shell


def test_sweep_l2_global_domains_preserves_windows_until_coordinated_release():
    impl = _RecordingDomainImpl()
    impl.errors[7] = RuntimeError("domain 7 failed")
    impl.errors[3] = RuntimeError("domain 3 failed")
    store = worker_mod._L2GlobalDomainStore(
        domains={
            7: _dummy_l2_domain(7),
            3: _dummy_l2_domain(3),
            5: _dummy_l2_domain(5),
        }
    )
    with pytest.raises(RuntimeError, match="requires coordinated unmap/release"):
        worker_mod._sweep_l2_global_domains(cast(Any, impl), store)
    assert impl.released == []
    assert sorted(store.domains) == [3, 5, 7]


def test_exiting_chip_unlinks_only_local_sim_names_and_preserves_release_error(monkeypatch):
    posixshmem = pytest.importorskip("_posixshmem")
    impl = _RecordingDomainImpl()
    sim = worker_mod.GLOBAL_DOMAIN_PROFILE_SIM
    store = worker_mod._L2GlobalDomainStore(
        domains={
            1: _dummy_l2_domain(1, sim, handle=b"/bad-\xff"),
            2: _dummy_l2_domain(2),
            3: _dummy_l2_domain(3, sim),
            4: _dummy_l2_domain(4, sim),
            5: _dummy_l2_domain(5, sim),
        }
    )
    attempted = []

    def unlink(name):
        attempted.append(name)
        if name == "/local-3":
            raise PermissionError("unlink denied")
        if name == "/local-4":
            raise ValueError("invalid name")
        raise FileNotFoundError(name)

    monkeypatch.setattr(posixshmem, "shm_unlink", unlink)
    with pytest.raises(RuntimeError, match="requires coordinated unmap/release") as exc_info:
        worker_mod._sweep_l2_global_domains(cast(Any, impl), store)
    message = str(exc_info.value)
    assert r"/bad-\xff" in message
    assert "unlink denied" in message
    assert "invalid name" in message
    assert attempted == ["/local-3", "/local-4", "/local-5"]
    assert impl.released == []
    assert sorted(store.domains) == [1, 2, 3, 4, 5]


def test_teardown_chip_process_resources_continues_and_aggregates_in_order():
    from simpler.buffer import BackendKind
    from simpler.comm_provider import (
        DeviceAllocationTarget,
        ProviderCleanupFailure,
        ProviderRegionStore,
        RegionAllocationContext,
        RegionAllocationSpec,
        RegionCleanupCause,
        RegionEnvironmentKind,
        RegionOperationKind,
        RegionPartAllocationSpec,
        RegionPartKind,
    )

    registry = _RecordingImportRegistry()
    registry.error = RuntimeError("import close failed")
    impl = _RecordingDomainImpl()
    impl.errors[4] = RuntimeError("domain 4 failed")
    domains = worker_mod._L2GlobalDomainStore(domains={4: _dummy_l2_domain(4)})
    factory = _TeardownShellFactory()
    store = ProviderRegionStore(
        RegionAllocationContext(
            environment_kind=RegionEnvironmentKind.SIM,
            target=DeviceAllocationTarget(device_id=0),
        ),
        _teardown_identity_allocator(),
        _shell_factory=factory,
    )
    result = store.allocate_and_export(
        RegionAllocationSpec(
            payload=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=64),
            counter=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=8),
        )
    )
    factory.payloads[0].release_step_failures = [
        ProviderCleanupFailure(
            part=RegionPartKind.PAYLOAD,
            backend_operation=RegionOperationKind.RELEASE,
            typed_cause=RegionCleanupCause.BACKEND_ERROR,
        )
    ]

    with pytest.raises(RuntimeError, match="chip process resource teardown failed") as exc_info:
        worker_mod._teardown_chip_process_resources(
            cast(Any, registry),
            cast(Any, impl),
            domains,
            store,
        )
    assert registry.close_calls == 1
    assert impl.released == []
    assert sorted(domains.domains) == [4]
    assert factory.payloads[0].release_count == 1
    message = str(exc_info.value)
    assert message.index("import close failed") < message.index("requires coordinated unmap/release")
    assert message.index("requires coordinated unmap/release") < message.index(
        f"provider resource {result.provider_resource_id}"
    )
    assert "PAYLOAD" in message
    assert "RELEASE" in message
    assert "BACKEND_ERROR" in message
    assert exc_info.value.__cause__ is registry.error


def test_teardown_chip_process_resources_lists_every_retained_resource():
    from simpler.buffer import BackendKind
    from simpler.comm_provider import (
        DeviceAllocationTarget,
        ProviderCleanupFailure,
        ProviderRegionStore,
        RegionAllocationContext,
        RegionAllocationSpec,
        RegionCleanupCause,
        RegionEnvironmentKind,
        RegionOperationKind,
        RegionPartAllocationSpec,
        RegionPartKind,
    )

    factory = _TeardownShellFactory()
    store = ProviderRegionStore(
        RegionAllocationContext(
            environment_kind=RegionEnvironmentKind.SIM,
            target=DeviceAllocationTarget(device_id=0),
        ),
        _teardown_identity_allocator(),
        _shell_factory=factory,
    )
    spec = RegionAllocationSpec(
        payload=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=64),
        counter=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=8),
    )
    first = store.allocate_and_export(spec)
    second = store.allocate_and_export(spec)
    factory.payloads[0].release_step_failures = [
        ProviderCleanupFailure(
            part=RegionPartKind.PAYLOAD,
            backend_operation=RegionOperationKind.RELEASE,
            typed_cause=RegionCleanupCause.BACKEND_ERROR,
        )
    ]
    factory.counters[1].release_step_failures = [
        ProviderCleanupFailure(
            part=RegionPartKind.COUNTER,
            backend_operation=RegionOperationKind.RELEASE,
            typed_cause=RegionCleanupCause.INTERRUPTED,
        )
    ]
    with pytest.raises(RuntimeError, match="chip process resource teardown failed") as exc_info:
        worker_mod._teardown_chip_process_resources(
            cast(Any, _RecordingImportRegistry()),
            cast(Any, _RecordingDomainImpl()),
            worker_mod._L2GlobalDomainStore(),
            store,
        )
    message = str(exc_info.value)
    assert f"provider resource {first.provider_resource_id}" in message
    assert f"provider resource {second.provider_resource_id}" in message
    assert "PAYLOAD RELEASE BACKEND_ERROR" in message
    assert "COUNTER RELEASE INTERRUPTED" in message
    assert factory.payloads[0].release_count == 1
    assert factory.counters[0].release_count == 1
    assert factory.payloads[1].release_count == 1
    assert factory.counters[1].release_count == 1


def test_teardown_chip_process_resources_ignores_released_and_keeps_each_step_once():
    from simpler.buffer import BackendKind
    from simpler.comm_provider import (
        DeviceAllocationTarget,
        ProviderRegionStore,
        ProviderRegionStoreState,
        RegionAllocationContext,
        RegionAllocationSpec,
        RegionEnvironmentKind,
        RegionPartAllocationSpec,
    )

    registry = _RecordingImportRegistry()
    impl = _RecordingDomainImpl()
    domains = worker_mod._L2GlobalDomainStore()
    factory = _TeardownShellFactory()
    store = ProviderRegionStore(
        RegionAllocationContext(
            environment_kind=RegionEnvironmentKind.SIM,
            target=DeviceAllocationTarget(device_id=0),
        ),
        _teardown_identity_allocator(),
        _shell_factory=factory,
    )
    store.allocate_and_export(
        RegionAllocationSpec(
            payload=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=64),
            counter=RegionPartAllocationSpec(planned_backing_kind=BackendKind.VMM_SHAREABLE, logical_bytes=8),
        )
    )
    worker_mod._teardown_chip_process_resources(
        cast(Any, registry),
        cast(Any, impl),
        domains,
        store,
    )
    assert registry.close_calls == 1
    assert impl.released == []
    assert factory.payloads[0].release_count == 1
    assert factory.counters[0].release_count == 1
    assert store.state is ProviderRegionStoreState.CLOSED


def test_the_unobserved_completed_backlog_reads_zero_without_an_l2_chip_worker():
    """The backlog belongs to a bound L2 worker, so every other shape reports none.

    A level-3 worker owns no native run table, and a level-2 one reports nothing
    before `init` binds a ChipWorker. Both answer rather than raising: these are
    diagnostic reads a caller may make at any point in a worker's life, including
    while deciding whether that life has started.
    """
    hierarchical = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), platform="a5", runtime="host_build_graph"
    )
    assert hierarchical.unobserved_completed_run_count == 0
    assert hierarchical.unobserved_completed_run_high_water == 0

    unbound = Worker(WorkerSpec(2, device_id=0), platform="a5", runtime="host_build_graph")
    assert unbound._chip_worker is None
    assert unbound.unobserved_completed_run_count == 0
    assert unbound.unobserved_completed_run_high_water == 0


def test_the_unobserved_completed_backlog_forwards_each_value_from_the_chip_worker():
    """Each property reports its own native value, so neither is stubbed or swapped.

    The zero-return case above never reaches the forwarding return, so on its own
    it would pass against a property hardcoded to 0. The two values here differ,
    which also fails if the pair is transposed.
    """

    class StubChipWorker:
        unobserved_completed_run_count = 2
        unobserved_completed_run_high_water = 7

    worker = Worker(WorkerSpec(2, device_id=0), platform="a5", runtime="host_build_graph")
    worker._chip_worker = StubChipWorker()
    assert worker.unobserved_completed_run_count == 2
    assert worker.unobserved_completed_run_high_water == 7


@pytest.mark.parametrize("onboard", [False, True])
def test_start_hierarchical_passes_each_chip_its_published_resource_grant(monkeypatch, onboard):
    class FakeParentWorker:
        def __init__(self) -> None:
            self.configured_depths: list[int] = []
            self.next_level_calls: list[tuple[int, int, int, int]] = []
            self.initialized = False

        def configure_pipeline_depth(self, depth: int) -> None:
            assert not self.initialized
            self.configured_depths.append(int(depth))

        def _map_mailbox(self, fd: int, extent: int) -> int:
            shm = next(shm for shm in worker._chip_shms if shm._fd == fd)
            assert _mailbox_extent(shm) == extent
            return _mailbox_addr(shm)

        def add_next_level_worker(
            self,
            mailbox_addr: int,
            mailbox_bytes: int,
            pid: int,
            granted_sets: int,
            is_direct_chip: bool,
            platform: str,
        ) -> None:
            assert is_direct_chip is True
            assert platform == ("a2a3" if onboard else "a2a3sim")
            self.next_level_calls.append((int(mailbox_addr), int(mailbox_bytes), int(pid), int(granted_sets)))

        def init(self) -> None:
            self.initialized = True

        def get_orchestrator(self):
            return object()

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3" if onboard else "a2a3sim",
        runtime="host_build_graph",
    )
    directory = worker_mod._AUTOMATIC_IDENTITY_DIRECTORY_SETS
    grants = (4, 3) if onboard else (2, 1)
    # _init_hierarchical resolves this before creating mailboxes; this fixture
    # enters _start_hierarchical directly after replacing those resources.
    worker._mailbox_granted_sets = worker._chip_directory_size()
    worker._chip_shms = [
        SharedMemory(create=True, size=worker_mod.mailbox_size(directory if onboard else 2)) for _ in range(2)
    ]
    worker._l3_bins = "bins"
    fake_parent = FakeParentWorker()
    worker._worker = cast(Any, fake_parent)
    worker._startup_deadline = time.monotonic() + 5.0
    fork_pids = iter((12001, 12002))
    startup_events: list[tuple] = []

    def fake_await_children_ready(shms, _pids, kind: str, _deadline: float) -> None:
        if kind != "chip":
            return
        for index, (shm, grant) in enumerate(zip(shms, grants)):
            assert shm.buf is not None
            flags = worker_mod._CHIP_FIXED_MEMORY_WINDOWS if index == 1 else 0
            worker_mod._CHIP_STARTUP_FMT.pack_into(shm.buf, worker_mod._OFF_PIPELINE_LEASE, grant, flags)

    def fake_launch(index, device_id, log_level, deadline) -> int:
        assert deadline == worker._startup_deadline
        startup_events.append(("launch", index, device_id, log_level))
        return next(fork_pids)

    monkeypatch.setattr(worker, "_launch_chip_process", fake_launch)
    monkeypatch.setattr(worker_mod._simpler_log, "get_current_config", lambda: 60)
    monkeypatch.setattr(
        worker_mod,
        "_initialize_host_log",
        lambda level, *, defer_writer=False: startup_events.append(("log", level, defer_writer)),
        raising=False,
    )
    monkeypatch.setattr(worker_mod, "_start_host_log_writer", lambda: startup_events.append(("writer",)))
    monkeypatch.setattr(worker, "_await_children_ready", fake_await_children_ready)
    monkeypatch.setattr(worker_mod, "Orchestrator", lambda native, owner: (native, owner))
    # Read before the teardown below unmaps them: this is what each registration has to declare,
    # and it is not the size that was asked for — macOS rounds a POSIX shm mapping up to a page.
    mapped_extents = [shm.buf.nbytes for shm in worker._chip_shms if shm.buf is not None]
    try:
        worker._start_hierarchical()
    finally:
        for shm in worker._chip_shms:
            shm.close()
            shm.unlink()

    assert worker._fixed_memory_chips == {1}
    assert fake_parent.configured_depths == [min(grants)]
    assert [call[2:] for call in fake_parent.next_level_calls] == list(zip((12001, 12002), grants))
    # Each registration carries the extent of the region this process actually mapped, not the one
    # the grant it publishes would imply: the C++ side checks the second against the first, so a
    # child that granted two sets is still registered against the whole mapping.
    assert [call[1] for call in fake_parent.next_level_calls] == mapped_extents
    assert all(extent >= worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS) for extent in mapped_extents)
    assert fake_parent.initialized
    assert startup_events[0] == ("log", 60, True)
    assert startup_events[1:] == [("launch", 0, 0, 60), ("launch", 1, 1, 60), ("writer",)]


def test_start_hierarchical_seeds_the_logger_when_the_process_owns_no_chips(monkeypatch):
    """A chipless hierarchical process still runs a scheduler that emits host spans.

    `init()` rejects `device_ids` above L3, so gating the seeding on them would
    leave exactly the network1 processes unseeded — and their `HostLogger` would keep
    its constructor default however the `simpler` logger is configured.
    """

    class FakeParentWorker:
        def __init__(self) -> None:
            self.initialized = False
            self.sub_workers: list[int] = []
            self.configured = None

        def configure_pipeline_depth(self, depth: int) -> None:
            self.configured = depth

        def _map_mailbox(self, fd: int, extent: int) -> int:
            shm = next(shm for shm in worker._sub_shms if shm._fd == fd)
            assert _mailbox_extent(shm) == extent
            return _mailbox_addr(shm)

        def add_sub_worker(self, _mailbox_addr: int, _mailbox_bytes: int, pid: int) -> None:
            self.sub_workers.append(pid)

        def init(self) -> None:
            self.initialized = True

        def get_orchestrator(self):
            return object()

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(kind="sub")]),
        transport="mailbox",
        platform="a2a3",
        runtime="host_build_graph",
    )
    worker._sub_shms = [SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))]
    worker._worker = cast(Any, FakeParentWorker())
    worker._startup_deadline = time.monotonic() + 5.0
    startup_events: list[tuple] = []

    def fake_fork() -> int:
        startup_events.append(("fork",))
        return 13001

    monkeypatch.setattr(worker_mod.os, "fork", fake_fork)
    monkeypatch.setattr(worker_mod._simpler_log, "get_current_config", lambda: 60)
    monkeypatch.setattr(
        worker_mod,
        "_initialize_host_log",
        lambda level, *, defer_writer=False: startup_events.append(("log", level, defer_writer)),
        raising=False,
    )
    monkeypatch.setattr(worker_mod, "_start_host_log_writer", lambda: startup_events.append(("writer",)))
    monkeypatch.setattr(worker, "_await_children_ready", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker_mod, "Orchestrator", lambda native, owner: (native, owner))
    try:
        worker._start_hierarchical()
    finally:
        for shm in worker._sub_shms:
            shm.close()
            shm.unlink()

    assert worker._worker is not None
    assert worker._worker.initialized
    assert worker._worker.configured == worker_mod._BOOTSTRAP_SETS
    assert worker._worker.sub_workers == [13001]
    assert startup_events[0] == ("log", 60, True)
    assert startup_events[1:] == [("fork",), ("writer",)]


class _FakeChipRun:
    def __init__(self, lane, submission) -> None:
        self._lane = lane
        self.submission = submission
        self.token = None
        self.activated = False
        self._launched = False
        self.terminal = False
        self.error: Optional[BaseException] = None
        self._disposition = worker_mod._VALIDATED_ONLY

    @property
    def launched(self) -> bool:
        return self._launched

    @property
    def lane_poisoned(self) -> bool:
        return self._lane._lane_poisoned

    @property
    def execution_ended(self) -> bool:
        # This collaborator completes observation atomically in _progress;
        # real ENDED/result-pending behavior is covered by native fork tests.
        return False

    def wait(self, timeout: float = -1.0) -> bool:
        deadline = time.monotonic() + (5.0 if timeout < 0 else timeout)
        while not self.done():
            if time.monotonic() >= deadline:
                return False
            self._lane.completed[self.submission.slot_id].wait(0.001)
        self._raise_if_failed()
        return True

    @property
    def preparation_disposition(self):
        return SimpleNamespace(value=self._disposition)

    def _prepare_front(self) -> None:
        self.prepare_at_front = True
        self._lane._launch_front()
        if self.terminal and self.error is not None:
            raise self.error

    def activate(self) -> None:
        self.activated = True
        self._lane._launch_front()
        self._lane._prepare_successor()

    def bind_peer_cancel(self, address: int) -> None:
        self.peer_cancel_address = address

    @property
    def _owner_recovery_required(self) -> bool:
        return not self.terminal

    def abandon(self) -> None:
        if self.terminal:
            return
        if self._launched:
            raise RuntimeError("cannot abandon a launched fake ChipRun")
        self._lane._finish(self)

    def done(self) -> bool:
        return self._lane._progress(self)

    @staticmethod
    def _progress_mailbox(requests):
        progress = []
        for run, observe, published in requests:
            complete = (not run.launched or published) and (run.observe() if observe else run.done())
            ended = complete and run.execution_ended
            prepared = run._disposition == worker_mod._NATIVE_PREPARED
            progress.append((prepared, run.launched, ended, complete and not ended, None))
        return progress

    def observe(self) -> bool:
        return self.done()

    def _raise_if_failed(self) -> None:
        assert self.terminal
        if self.error is not None:
            raise self.error


class _FakeNativeRunImpl:
    def __init__(self, *, granted_sets: int, supports_concurrent_native_prepare: bool = False) -> None:
        self.supports_concurrent_native_prepare = supports_concurrent_native_prepare
        # Reached only when the control loop could not establish resource ownership.
        self.admission_stopped = False
        self.events: list[tuple] = []
        self.completed = [threading.Event() for _ in range(granted_sets)]
        self.prepared = [threading.Event() for _ in range(granted_sets)]
        self.launched = [threading.Event() for _ in range(granted_sets)]
        self._non_head_progress_cv = threading.Condition()
        self._non_head_progress_counts = [0] * granted_sets
        self.finalized = [threading.Event() for _ in range(granted_sets)]
        self.launch_errors: dict[tuple[int, int], BaseException] = {}
        self.prepare_errors: dict[tuple[int, int], BaseException] = {}
        self.poll_errors: dict[tuple[int, int], BaseException] = {}
        self.finalize_errors: dict[tuple[int, int], BaseException] = {}
        self.prepare_identities: list[tuple[int, int, int, int]] = []
        self.poll_states: list[tuple[int, int]] = []
        self.register_calls: list[tuple[int, int]] = []
        self.register_called = threading.Event()
        self._finalized_runs: set[tuple[int, int]] = set()
        self._polled_slots: set[int] = set()
        self._runs: list[_FakeChipRun] = []
        self._lane_poisoned = False

    def _fence_chip_run_lane(self) -> None:
        self.admission_stopped = True

    def _stop_chip_run_lane_admission(self) -> None:
        """The control loop reaches this through the native chip entry when ownership is unknown.

        Stopping admission is not a recovery: whatever poisoned the lane stays poisoned, so a
        `close` that follows still reports it.
        """
        self.admission_stopped = True

    def register_callable_from_blob(self, cid: int, blob_addr: int) -> None:
        self.register_calls.append((int(cid), int(blob_addr)))
        self.register_called.set()

    def wait_for_non_head_progress(self, slot: int, rounds: int = 2) -> bool:
        with self._non_head_progress_cv:
            return self._non_head_progress_cv.wait_for(
                lambda: self._non_head_progress_counts[slot] >= rounds,
                timeout=5.0,
            )

    def _prepare_native_run_materialized(
        self,
        _cid,
        _args,
        _cfg,
        slot_id,
        generation,
        _run_id=0,
        _dispatch_id=0,
        accepted_addr=0,
        accepted_value=0,
    ):
        slot = int(slot_id)
        prepare_error = self.prepare_errors.get((slot, int(generation)))
        if prepare_error is not None:
            raise prepare_error
        self.prepare_identities.append((slot, int(generation), int(_run_id), int(_dispatch_id)))
        token = SimpleNamespace(
            slot_id=slot,
            generation=int(generation),
            accepted_addr=int(accepted_addr),
            accepted_value=int(accepted_value),
        )
        self.events.append(("prepare", slot))
        self.prepared[slot].set()
        return token

    def _launch_native_run(self, token) -> None:
        slot = int(token.slot_id)
        accepted_addr = int(token.accepted_addr)
        accepted_value = int(token.accepted_value)
        state_addr = int(accepted_addr) - worker_mod._OFF_ENTRY_ACCEPTED + worker_mod._OFF_ENTRY_STATE
        self.events.append(
            (
                "launch_enter",
                slot,
                _mailbox_load_i32(int(accepted_addr)),
                _mailbox_load_i32(state_addr),
            )
        )
        launch_error = self.launch_errors.get((slot, int(token.generation)))
        if launch_error is not None:
            raise launch_error
        _mailbox_store_i32(int(accepted_addr), int(accepted_value))
        self.events.append(("launch", slot))
        self.launched[slot].set()

    def _poll_native_run(self, token) -> bool:
        slot = int(token.slot_id)
        state_addr = int(token.accepted_addr) - worker_mod._OFF_ENTRY_ACCEPTED + worker_mod._OFF_ENTRY_STATE
        self.poll_states.append((slot, _mailbox_load_i32(state_addr)))
        error = self.poll_errors.get((slot, int(token.generation)))
        if error is not None:
            raise error
        if slot not in self._polled_slots:
            self._polled_slots.add(slot)
            self.events.append(("poll", slot))
        return self.completed[slot].is_set()

    def _finalize_native_run(self, token) -> None:
        slot = int(token.slot_id)
        run_key = (slot, int(token.generation))
        assert run_key not in self._finalized_runs
        self._finalized_runs.add(run_key)
        self.events.append(("finalize", slot))
        self.finalized[slot].set()
        error = self.finalize_errors.get(run_key)
        if error is not None:
            raise error

    @staticmethod
    def _has_diagnostics(config) -> bool:
        return bool(
            config.enable_chip_swimlane
            or config.enable_dump_args
            or config.enable_pmu
            or config.enable_dep_gen
            or config.enable_scope_stats
        )

    def _prepare(self, run: _FakeChipRun) -> None:
        s = run.submission
        run.token = self._prepare_native_run_materialized(
            s.cid,
            s.args,
            s.config,
            s.slot_id,
            s.generation,
            s.run_id,
            s.dispatch_id,
            s.accepted_addr,
            s.accepted_value,
        )
        run._disposition = worker_mod._NATIVE_PREPARED

    def _finish(self, run: _FakeChipRun) -> None:
        try:
            if run.token is not None:
                self._finalize_native_run(run.token)
        except BaseException as error:  # noqa: BLE001
            run.error = run.error or error
            self._lane_poisoned = True
        run.terminal = True
        if run in self._runs:
            self._runs.remove(run)

    def _launch_front(self) -> None:
        if not self._runs:
            return
        run = self._runs[0]
        if self._lane_poisoned:
            run.error = run.error or RuntimeError("fake chip run lane is poisoned")
            self._finish(run)
            return
        prepare_front = getattr(run, "prepare_at_front", False)
        if (not run.activated and not prepare_front) or run._launched or run.terminal:
            return
        if run.token is None:
            try:
                self._prepare(run)
            except BaseException as error:  # noqa: BLE001
                run.error = error
                run.terminal = True
                self._runs.remove(run)
                return
        if not run.activated:
            return
        try:
            self._launch_native_run(run.token)
            run._launched = True
        except BaseException as error:  # noqa: BLE001
            run.error = error
            self._finish(run)

    def _prepare_successor(self) -> None:
        if len(self._runs) != 2:
            return
        predecessor, successor = self._runs
        if (
            predecessor._launched
            and successor.token is None
            and self.supports_concurrent_native_prepare
            and not self._has_diagnostics(predecessor.submission.config)
            and not self._has_diagnostics(successor.submission.config)
        ):
            try:
                self._prepare(successor)
            except BaseException as error:  # noqa: BLE001
                successor.error = error
                successor.terminal = True
                self._runs.remove(successor)

    def _progress(self, target: _FakeChipRun) -> bool:
        if target.terminal:
            return True
        if not self._runs or self._runs[0] is not target:
            if target.activated:
                slot = target.submission.slot_id
                with self._non_head_progress_cv:
                    self._non_head_progress_counts[slot] += 1
                    self._non_head_progress_cv.notify_all()
            return False
        self._launch_front()
        self._prepare_successor()
        if target.terminal:
            self._launch_front()
            return True
        if not target._launched:
            return False
        try:
            if not self._poll_native_run(target.token):
                return False
        except BaseException as error:  # noqa: BLE001
            target.error = error
            self._lane_poisoned = True
        self._finish(target)
        self._launch_front()
        self._prepare_successor()
        return True

    def _submit_chip_run_materialized(  # noqa: PLR0913 -- mirrors the production binding
        self,
        cid,
        args,
        config,
        slot_id,
        generation,
        run_id,
        dispatch_id,
        accepted_addr,
        accepted_value,
        activated,
        owner_instance_id=b"",
        chip_rank=0,
        capture_index=0,
        task_slot=0,
        group_index=0,
        group_size=0,
        input_pack_offset=-1,
    ):
        submission = SimpleNamespace(
            input_pack_offset=input_pack_offset,
            cid=cid,
            args=args,
            config=config,
            slot_id=int(slot_id),
            generation=int(generation),
            run_id=int(run_id),
            dispatch_id=int(dispatch_id),
            accepted_addr=int(accepted_addr),
            accepted_value=int(accepted_value),
            # The native entry takes the nonce as bytes, so the fake refuses
            # anything else rather than accepting a spelling the binding cannot.
            owner_instance_id=bytes(owner_instance_id),
            chip_rank=int(chip_rank),
            capture_index=int(capture_index),
            task_slot=int(task_slot),
            group_index=int(group_index),
            group_size=int(group_size),
        )
        self.events.append(("submit", submission.dispatch_id))
        run = _FakeChipRun(self, submission)
        run.activated = bool(activated)
        self._runs.append(run)
        self._runs.sort(key=lambda candidate: candidate.submission.dispatch_id)
        self._launch_front()
        self._prepare_successor()
        return run

    def _close_chip_run_lane(self) -> None:
        while self._runs:
            run = self._runs[0]
            if run._launched:
                self.completed[run.submission.slot_id].set()
            self._finish(run)
        if self._lane_poisoned:
            raise RuntimeError("fake chip run lane is poisoned")


class _FakeTwoFrameChipWorker(_FakeNativeRunImpl):
    """Collaborator double handed straight to ``_run_chip_main_loop`` in-process.

    Distinct from ``_harness._FakeChipImpl``, which stands in for the class the
    forked chip child instantiates: this one is never bound as
    ``worker._ChipWorker`` and never init'd or finalized, so it implements only
    the two-frame native-run surface the loop drives.
    """

    def __init__(self, *, granted_sets: int, supports_concurrent_native_prepare: bool = False) -> None:
        super().__init__(
            granted_sets=granted_sets, supports_concurrent_native_prepare=supports_concurrent_native_prepare
        )
        self.malloc_called = threading.Event()
        self.unregister_calls: list[int] = []
        self.unregister_called = threading.Event()
        self.unregister_error: Optional[BaseException] = None
        self.exported_device_regions_live: Optional[bool] = None

    # The loop synchronizes exported-region ownership after every control
    # command, including a failed one: a command that failed can still have
    # left a region live, and a stale flag would say otherwise.
    def set_exported_device_regions_live(self, live: bool) -> None:
        self.exported_device_regions_live = bool(live)

    def malloc(self, size: int) -> int:
        self.events.append(("malloc", int(size)))
        self.malloc_called.set()
        return 0xCAFE

    def unregister_callable(self, cid: int) -> None:
        self.unregister_calls.append(int(cid))
        self.unregister_called.set()
        if self.unregister_error is not None:
            raise self.unregister_error


@pytest.mark.parametrize(
    ("runtime", "fatal_code", "shared_resource"),
    [
        ("host_build_graph", 507015, None),
        ("tensormap_and_ringbuffer", 507015, None),
        ("tensormap_and_ringbuffer", 507015, "mapping"),
        ("host_build_graph", 507015, "domain"),
        ("host_build_graph", 0, None),
    ],
)
@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_isolated_program_reaps_failed_child_before_rebuilding(
    monkeypatch, platform, runtime, fatal_code, shared_resource
):
    """Run the real scheduler, fork, mailbox, parent wait and teardown with a device double."""
    from simpler.task_interface import ArgDirection, TensorTransfer

    from simpler_setup import runtime_builder

    # The device double must be inherited by fork, even after an unrelated direct L2 test.
    monkeypatch.setattr(worker_mod, "_initialized_chip_backends", set())
    direct_exit = fatal_code != 0 and shared_resource is None
    mapped = shared_resource == "mapping"

    class Chip(_FakeTwoFrameChipWorker):
        _run_slot_grant = 1
        automatic_admission = True
        _admissible_run_resource_sets = 1
        _host_ddr_mapping_supported = True
        fail = True

        def __init__(self):
            super().__init__(granted_sets=1)

        def init(self, *args):
            pass

        def _validate_execution_context(self):
            pass

        def _map_host_ddr(self, addr, size):
            self.mapped = addr
            return addr

        def _quiesce_host_uses(self):
            return True

        def _unmap_host_ddr(self, addr):
            assert self.mapped == addr
            self.mapped = None

        def _poll_native_run(self, token):
            if self.fail and token.generation == 2:
                raise RuntimeError("failure from the first Event (507015)")
            return True

        def _register_program_input_pool(self, address, size):
            return True

        def _program_fatal_code(self):
            return fatal_code if self._lane_poisoned else 0

        def finalize(self):
            assert not (self.fail and direct_exit), "fatal exit must skip finalize"
            if mapped and self.fail:
                assert self.mapped is None
            if shared_resource == "domain" and self.fail:
                assert self.domain_imports[1] == "borrowed"

    def allocate_domain(cw, buf, *, base_comm_handle, domain_imports):
        domain_imports[1] = "borrowed"
        cw.domain_imports = domain_imports

    bins = SimpleNamespace(host_path="host.so", aicpu_path="aicpu.so", aicore_path="aicore.bin")
    builder = SimpleNamespace(get_binaries=lambda name: bins)
    monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda platform: builder)
    monkeypatch.setattr(worker_mod, "_ChipWorker", Chip)
    monkeypatch.setattr(worker_mod, "_handle_ctrl_alloc_domain", allocate_domain)

    def start():
        worker = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
            transport="mailbox",
            platform=platform,
            runtime=runtime,
        )
        target = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="read", binary=b"x", children=[])
        )
        graph = worker.register(
            lambda orch, args, cfg: orch.submit_next_level(target, args, cfg, worker=0), kind="orch"
        )
        worker.init()
        return worker, graph

    def inputs(worker, *, use_mapping=False):
        storage = worker.create_buffer(16)
        args = TaskArgs()
        transfer = TensorTransfer.MAP if use_mapping else TensorTransfer.H2D
        args.add_tensor(storage.tensor((4,), DataType.FLOAT32), TensorArgType.INPUT, transfer=transfer)
        return storage, args

    worker, graph = start()
    with worker:
        pid = worker._chip_pids[0]
        name = worker._chip_shms[0].name
        before, args = inputs(worker)
        worker.submit(graph, args).wait(5)
        before.close()
        if shared_resource == "domain":
            assert worker._worker is not None
            worker._worker.control_alloc_domain(0, "request", "reply")
        retained, args = inputs(worker, use_mapping=mapped)
        expected = "code=507015" if direct_exit else "code=1"
        with pytest.raises(RuntimeError, match=expected + ".*failure from the first Event"):
            worker.submit(graph, args).wait(5)
        assert not retained.closed
        if direct_exit:
            with pytest.raises(RuntimeError):
                worker.submit(graph, args)
    assert retained.closed
    assert worker._cleanup_journal.empty
    assert worker.teardown_reports()[pid].teardown_rc == (fatal_code if direct_exit else 0)
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)
    Chip.fail = False
    fresh, graph = start()
    with fresh:
        assert fresh._chip_pids[0] != pid
        after, args = inputs(fresh)
        fresh.submit(graph, args).wait(5)
        after.close()


class _TwoFrameLoopHarness:
    def __init__(
        self,
        *,
        supports_concurrent_native_prepare: bool = False,
        reports_admissible_sets: bool = False,
        on_task_done_success=None,
        chip_runtime: str = "",
        chip_platform: str = "a2a3",
        owner_instance_id: Optional[bytes] = None,
        granted_sets: int = 2,
    ) -> None:
        self.shm = SharedMemory(create=True, size=worker_mod.mailbox_size(granted_sets))
        self.buf = cast(memoryview, self.shm.buf)
        assert self.buf is not None
        self.mailbox_addr = _mailbox_addr(self.shm)
        self._control_cv = threading.Condition()
        self._control_reads = 0
        self._control_payloads: list[SharedMemory] = []
        self._mailbox_load_i32 = worker_mod._mailbox_load_i32

        def observed_mailbox_load(addr: int) -> int:
            value = self._mailbox_load_i32(addr)
            if addr == self.mailbox_addr + _OFF_STATE and value == worker_mod._CONTROL_REQUEST:
                with self._control_cv:
                    self._control_reads += 1
                    self._control_cv.notify_all()
            return value

        self.digest = bytes([0x42]) * worker_mod.CALLABLE_HASH_DIGEST_BYTES
        self._frame_generation = 0
        self._entry_generations: dict[int, int] = {}
        self.cw = _FakeTwoFrameChipWorker(
            granted_sets=granted_sets, supports_concurrent_native_prepare=supports_concurrent_native_prepare
        )
        self.registry = {7: ChipCallable.build(signature=[], func_name="entry", binary=b"host", children=[])}
        self.identity_table = {self.digest: 7}
        self.identity_refs = {self.digest: 1}
        self.prepared = {7}
        self.thread = threading.Thread(
            target=worker_mod._run_chip_main_loop,
            args=(
                self.cw,
                self.buf,
                self.mailbox_addr,
                self.mailbox_addr + _OFF_STATE,
                0,
                self.registry,
                self.identity_table,
                self.identity_refs,
                worker_mod.mint_owner_instance_id() if owner_instance_id is None else owner_instance_id,
            ),
            kwargs={
                "chip_platform": chip_platform,
                "chip_runtime": chip_runtime,
                "chip_rank": 0 if chip_platform == "a5" else None,
                "chip_count": 1 if chip_platform == "a5" else 0,
                "prepared": self.prepared,
                "reports_admissible_sets": reports_admissible_sets,
                "on_task_done_success": on_task_done_success,
                "granted_sets": granted_sets,
                "provider_region_store": _chip_loop_provider_region_store(chip_platform=chip_platform),
            },
        )
        self._mailbox_load_patch = patch.object(worker_mod, "_mailbox_load_i32", observed_mailbox_load)
        self._mailbox_load_patch.start()

    def _frame_offset(self, frame_index: int) -> int:
        return (1 + frame_index) * worker_mod.MAILBOX_FRAME_SIZE

    def _entry_offset(self, index: int) -> int:
        return worker_mod.MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * worker_mod.MAILBOX_RUN_ENTRY_STRIDE

    def state_addr(self, index: int) -> int:
        """A run's state lives in its entry; `index` names the entry, not a frame."""
        return self.mailbox_addr + self._entry_offset(index) + worker_mod._OFF_ENTRY_STATE

    def frame_state_addr(self, frame_index: int) -> int:
        return self.mailbox_addr + self._frame_offset(frame_index) + _OFF_STATE

    def accepted_addr(self, index: int) -> int:
        return self.mailbox_addr + self._entry_offset(index) + worker_mod._OFF_ENTRY_ACCEPTED

    def error_code(self, index: int) -> int:
        return struct.unpack_from("=i", self.buf, self._entry_offset(index) + worker_mod._OFF_ENTRY_ERROR)[0]

    def preparation_disposition(self, index: int) -> int:
        return _mailbox_load_i32(
            self.mailbox_addr + self._entry_offset(index) + worker_mod._OFF_ENTRY_PREPARATION_DISPOSITION
        )

    def admissible_sets(self, index: int) -> int:
        return _mailbox_load_i32(self.mailbox_addr + self._entry_offset(index) + worker_mod._OFF_ENTRY_ADMISSIBLE_SETS)

    def run_id(self, index: int) -> int:
        return _mailbox_load_u64(self.mailbox_addr + self._entry_offset(index) + worker_mod._OFF_ENTRY_RUN_ID)

    def publish(  # noqa: PLR0913 -- the harness sets individual fields of the dispatched frame
        self,
        index: int,
        dispatch_id: int,
        *,
        run_id: int = 5,
        state: int = worker_mod._TASK_READY,
        generation: int = 11,
        diagnostics: bool = False,
        chip_swimlane: int = 0,
        core_swimlane: int = 0,
        task_slot: Optional[int] = None,
        group_index: int = 0,
        group_size: int = 1,
        frame_index: Optional[int] = None,
    ) -> None:
        """Publish one submission exactly as the parent endpoint does.

        The entry first — its identity and its odd generation — then the request frame carrying
        the payload and the header that binds it to that entry, and the frame's state word last,
        which releases every byte written above it. `index` names the run-state entry; the frame
        it travels on defaults to the matching one of the fixed request pool.
        """
        frame_index = index % worker_mod.MAILBOX_REQUEST_FRAMES if frame_index is None else frame_index
        entry_generation = 2 * (index + 1) + 1
        self._entry_generations[index] = entry_generation
        entry_addr = self.mailbox_addr + self._entry_offset(index)
        entry_off = self._entry_offset(index)
        entry = self.buf[entry_off : entry_off + worker_mod.MAILBOX_RUN_ENTRY_STRIDE]
        try:
            worker_mod._write_entry_error(entry, 0)
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_RUN_ID, run_id)
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_SLOT_ID, index)
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_LEASE_GENERATION, generation)
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_DISPATCH_ID, dispatch_id)
            struct.pack_into(
                "=Q", entry, worker_mod._OFF_ENTRY_TASK_SLOT, dispatch_id if task_slot is None else task_slot
            )
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_GROUP_INDEX, group_index)
            struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_GROUP_SIZE, group_size)
            struct.pack_into("=i", entry, worker_mod._OFF_ENTRY_PREPARATION_DISPOSITION, 0)
        finally:
            entry.release()
        _mailbox_store_i32(self.accepted_addr(index), 0)
        _mailbox_store_u64(entry_addr + worker_mod._OFF_ENTRY_FRAME_CONSUMED_GENERATION, 0)
        _mailbox_store_i32(self.state_addr(index), worker_mod._IDLE)
        _mailbox_store_u64(entry_addr + worker_mod._OFF_ENTRY_GENERATION, entry_generation)

        offset = self._frame_offset(frame_index)
        frame = self.buf[offset : offset + worker_mod.MAILBOX_FRAME_SIZE]
        try:
            frame[worker_mod._OFF_TASK_CALLABLE_HASH : worker_mod._OFF_TASK_ARGS_BLOB] = self.digest
            struct.pack_into("=ii", frame, worker_mod._OFF_TASK_ARGS_BLOB, 0, 0)
            cfg_values = [0] * 8
            cfg_values[0] = chip_swimlane
            cfg_values[1] = core_swimlane
            cfg_values[2] = int(diagnostics)
            output_prefix = b"/tmp/simpler-test" if diagnostics or chip_swimlane else b""
            worker_mod._CFG_FMT.pack_into(frame, worker_mod._OFF_CONFIG, *cfg_values, output_prefix)
            worker_mod._PIPELINE_LEASE_FMT.pack_into(frame, worker_mod._OFF_PIPELINE_LEASE, index, 0, generation)
            self._frame_generation += 1
            struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_ENTRY_INDEX, index)
            struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_ENTRY_GENERATION, entry_generation)
            struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_GENERATION, self._frame_generation)
        finally:
            frame.release()
        _mailbox_store_i32(self.frame_state_addr(frame_index), state)

    def wait_state(self, index: int, expected: int) -> None:
        deadline = time.monotonic() + 5.0
        while _mailbox_load_i32(self.state_addr(index)) != expected:
            assert time.monotonic() < deadline
            time.sleep(0.001)

    def wait_control_state(self, expected: int) -> None:
        deadline = time.monotonic() + 5.0
        while _mailbox_load_i32(self.mailbox_addr + _OFF_STATE) != expected:
            assert time.monotonic() < deadline
            time.sleep(0.001)

    def assert_control_stays_pending(self, rounds: int = 2) -> None:
        with self._control_cv:
            target_reads = self._control_reads + rounds
            assert self._control_cv.wait_for(lambda: self._control_reads >= target_reads, timeout=5.0)
        assert _mailbox_load_i32(self.mailbox_addr + _OFF_STATE) == worker_mod._CONTROL_REQUEST

    def publish_unregister(self, digest: Optional[bytes] = None) -> None:
        with self._control_cv:
            self._control_reads = 0
        digest = self.digest if digest is None else digest
        struct.pack_into("Q", self.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_UNREGISTER)
        self.buf[worker_mod._OFF_CONTROL_CALLABLE_HASH : worker_mod._OFF_CONTROL_CALLABLE_HASH + len(digest)] = digest
        _mailbox_store_i32(self.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)

    def publish_register(self, callable_obj: ChipCallable, payload_shm: SharedMemory, digest: bytes) -> None:
        with self._control_cv:
            self._control_reads = 0
        struct.pack_into("Q", self.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_REGISTER)
        struct.pack_into("Q", self.buf, worker_mod._CTRL_OFF_ARG0, int(callable_obj.buffer_size()))
        self.buf[worker_mod._OFF_CONTROL_CALLABLE_HASH : worker_mod._OFF_CONTROL_CALLABLE_HASH + len(digest)] = digest
        encoded_name = payload_shm.name.encode("utf-8")
        assert len(encoded_name) + 1 <= worker_mod._CTRL_SHM_NAME_BYTES
        self.buf[worker_mod._OFF_ARGS : worker_mod._OFF_ARGS + worker_mod._CTRL_SHM_NAME_BYTES] = b"\x00" * (
            worker_mod._CTRL_SHM_NAME_BYTES
        )
        self.buf[worker_mod._OFF_ARGS : worker_mod._OFF_ARGS + len(encoded_name)] = encoded_name
        _mailbox_store_i32(self.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)

    def start(self) -> None:
        self.thread.start()

    def publish_ccu_control(self, payload: bytes) -> SharedMemory:
        staged = SharedMemory(create=True, size=len(payload))
        self._control_payloads.append(staged)
        assert staged.buf is not None
        staged.buf[: len(payload)] = payload
        struct.pack_into("Q", self.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_CCU_DOMAIN)
        struct.pack_into("Q", self.buf, worker_mod._CTRL_OFF_ARG0, len(payload))
        name = staged.name.encode().ljust(worker_mod._CTRL_SHM_NAME_BYTES, b"\0")
        self.buf[worker_mod._OFF_ARGS : worker_mod._OFF_ARGS + worker_mod._CTRL_SHM_NAME_BYTES] = name
        _mailbox_store_i32(self.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
        return staged

    def stop(self) -> None:
        if self.thread.is_alive():
            _mailbox_store_i32(self.mailbox_addr + _OFF_STATE, worker_mod._SHUTDOWN)
            self.thread.join(5.0)
        assert not self.thread.is_alive()

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._mailbox_load_patch.stop()
            self.shm.close()
            self.shm.unlink()
            for payload in self._control_payloads:
                payload.close()
                payload.unlink()


def _publish_template(harness, index, name, size, *, block=0, step=None):
    step = index if step is None else step
    harness.publish(
        index,
        step + 1,
        run_id=5 + step,
        generation=11 + step,
        frame_index=0,
        state=_IDLE,
        group_index=index,
        group_size=2,
    )
    offset = harness._frame_offset(0)
    struct.pack_into("=Q", harness.buf, offset + worker_mod._OFF_CALLABLE, size)
    start = offset + worker_mod._OFF_TASK_ARGS_BLOB
    harness.buf[start : start + worker_mod._CTRL_SHM_NAME_BYTES] = name.encode().ljust(
        worker_mod._CTRL_SHM_NAME_BYTES, b"\0"
    )
    struct.pack_into("=QQ", harness.buf, start + worker_mod._CTRL_SHM_NAME_BYTES, block, step + 1)
    _mailbox_store_i32(harness.frame_state_addr(0), worker_mod._TASK_READY)


def test_chip_feedback_skips_disabled_trace_scopes(monkeypatch):
    from unittest.mock import Mock

    names = []
    scope = worker_mod._worker_scope
    clock = Mock(wraps=time)
    emit = Mock()

    def track(name, *args, **kwargs):
        names.append(name)
        return scope(name, *args, **kwargs)

    monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: False)
    monkeypatch.setattr(worker_mod, "_worker_scope", track)
    monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda run: run.terminal))
    harness = _TwoFrameLoopHarness()
    try:
        harness.start()
        harness.publish(0, 1, task_slot=17)
        assert harness.cw.launched[0].wait(5)
        monkeypatch.setattr(worker_mod, "time", clock)
        monkeypatch.setattr(worker_mod, "_emit_host_span", emit)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()

    clock.monotonic_ns.assert_not_called()
    emit.assert_not_called()
    assert not {"chip.publish_execution_end", "chip.deliver_result", "chip.observe_result"}.intersection(names)


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("physical_end", [False, True])
def test_chip_trace_covers_arguments_and_result_without_tracing_empty_polls(monkeypatch, detail, physical_end):
    records = []
    monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
    monkeypatch.setattr(worker_mod, "_host_trace_detail", lambda: detail)
    monkeypatch.setattr(worker_mod, "_emit_host_span", lambda *args: records.append(args))
    if physical_end:
        monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda run: run.terminal))
    harness = _TwoFrameLoopHarness()
    try:
        harness.start()
        harness.publish(0, 1, task_slot=17)
        assert harness.cw.launched[0].wait(5)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()

    events = {r[0]: r for r in records}
    assert len(events) == len(records)
    key = f"{worker_mod.os.getppid():x}.5.11.0.1"
    assert f"hf=d{key}" in events["chip.read_request"][6]
    assert "dispatch_id=1 task_slot=17 group_index=0" in events["chip.read_request"][6]
    assert all("dispatch_id=1" in record[6] for record in records)
    assert f"ho=c{key}" in events["chip.publish_result"][6]
    assert "hk=i" in events["chip.publish_result"][6]
    assert events["chip.publish_result"][5] == 0

    def contains(parent, child):
        start, duration = events[parent][4:6]
        child_start, child_duration = events[child][4:6]
        assert start <= child_start <= child_start + child_duration <= start + duration

    contains("chip.submit_request", "chip.prepare_arguments")
    assert ("chip.publish_execution_end" in events) == physical_end
    if physical_end:
        assert events["chip.publish_execution_end"][4] <= events["chip.deliver_result"][4]
    contains("chip.deliver_result", "chip.observe_result")
    contains("chip.deliver_result", "chip.publish_result")
    for name in ("chip.check_arguments", "chip.resolve_addresses"):
        assert (name in events) == detail
        if detail:
            contains("chip.prepare_arguments", name)


def test_chip_feedback_keeps_current_dispatch_when_entry_is_reused_after_success(monkeypatch):
    records = []
    monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
    monkeypatch.setattr(worker_mod, "_emit_host_span", lambda *args: records.append(args))
    monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda run: run.terminal))
    harness = _TwoFrameLoopHarness()
    try:
        harness.start()
        harness.publish(0, 1, task_slot=17)
        assert harness.cw.launched[0].wait(5)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        harness.cw.finalize_errors[(0, 12)] = RuntimeError("failed at retirement")
        harness.publish(0, 2, run_id=6, generation=12, task_slot=18)
        harness.wait_state(0, worker_mod._TASK_FAILED)
    finally:
        harness.close()

    for name in ("chip.publish_execution_end", "chip.observe_result", "chip.deliver_result"):
        spans = [(r[1], r[6]) for r in records if r[0] == name]
        assert spans == [(5, "run_id=5 dispatch_id=1"), (6, "run_id=6 dispatch_id=2")]
    parent = worker_mod.os.getppid()
    assert [r[6] for r in records if r[0] == "chip.publish_result"] == [
        f"hk=i ho=c{parent:x}.5.11.0.1 run_id=5 dispatch_id=1 outcome=0",
        f"hk=i ho=c{parent:x}.6.12.0.2 run_id=6 dispatch_id=2 outcome=1",
    ]


def test_chip_trace_links_refused_submission_to_its_dispatch(monkeypatch):
    from unittest.mock import MagicMock

    records = []
    monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
    monkeypatch.setattr(worker_mod, "_emit_host_span", lambda *args: records.append(args))
    monkeypatch.setattr(worker_mod, "_materialize_chip_task_args", MagicMock(side_effect=ValueError("bad args")))
    harness = _TwoFrameLoopHarness()
    try:
        harness.start()
        harness.publish(0, 11, task_slot=17)
        harness.wait_state(0, worker_mod._TASK_FAILED)
    finally:
        harness.close()

    (published,) = [record for record in records if record[0] == "chip.publish_result"]
    assert f"ho=c{worker_mod.os.getppid():x}.5.11.0.b" in published[6]
    assert "outcome=1" in published[6]


@pytest.mark.parametrize("grow", [False, True])
def test_chip_child_reuses_template_mapping_for_new_arguments(monkeypatch, grow):
    harness = _TwoFrameLoopHarness()
    template = SharedMemory(create=True, size=4096)
    opened = []
    attach = worker_mod.SharedMemoryAttachment.from_name

    def track(name):
        mapping = attach(name)
        opened.append(mapping)
        return mapping

    monkeypatch.setattr(worker_mod.SharedMemoryAttachment, "from_name", track)
    try:
        harness.start()
        for index in range(2):
            if index and grow:
                replacement = SharedMemory(create=True, size=8192)
                template.close()
                template.unlink()
                template = replacement
            wire = struct.pack("=4IQI2Q", 0x53504D44, 2, 0, 1, index + 1, 2, 17 + index, 41 + index)
            assert template.buf is not None
            template.buf[: len(wire)] = wire
            _publish_template(harness, index, template.name, len(wire))
            assert harness.cw.launched[index].wait(5.0)
            assert harness.cw._runs[0].submission.args.scalar(0) == (17 if index == 0 else 42)
            harness.cw.completed[index].set()
            harness.wait_state(index, worker_mod._TASK_DONE)
        assert len(opened) == (2 if grow else 1)
        if grow:
            assert opened[0].buf is None
        assert opened[-1].buf is not None
    finally:
        harness.close()
        template.close()
        template.unlink()
    assert opened[-1].buf is None


@pytest.mark.parametrize("fail_first_open", [False, True])
def test_chip_child_limits_template_mappings_and_remaps_evicted_blocks(monkeypatch, fail_first_open):
    harness = _TwoFrameLoopHarness()
    limit = 2 + worker_mod.MAILBOX_REQUEST_FRAMES  # The harness grants two run slots.
    opened = []
    counts = []
    attach = worker_mod.SharedMemoryAttachment.from_name

    def track(name):
        counts.append(sum(mapping.buf is not None for mapping in opened))
        mapping = attach(name)
        opened.append(mapping)
        return mapping

    monkeypatch.setattr(worker_mod.SharedMemoryAttachment, "from_name", track)
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(harness.close)
        templates = []
        for _ in range(limit + 1):
            template = SharedMemory(create=True, size=64)
            cleanup.callback(template.unlink)
            cleanup.callback(template.close)
            templates.append(template)
        harness.start()
        # Touch 0 again, so the next new block evicts 1. Reading 1 must reopen it.
        blocks = [*range(limit), 0, limit, 1]
        if fail_first_open:
            blocks.insert(limit + 1, limit)
        for step, block in enumerate(blocks):
            template = templates[block]
            if fail_first_open and step == limit + 1:
                _publish_template(harness, 0, template.name + "_missing", 64, block=block, step=step)
                harness.wait_state(0, worker_mod._TASK_FAILED)
                assert opened[1].buf is None
                continue
            wire = struct.pack("=4IQI2Q", 0x53504D44, 2, 0, 1, step + 1, 2, step, 99)
            assert template.buf is not None
            template.buf[: len(wire)] = wire
            harness.cw.launched[0].clear()
            harness.cw.completed[0].clear()
            _publish_template(harness, 0, template.name, len(wire), block=block, step=step)
            assert harness.cw.launched[0].wait(5.0)
            assert harness.cw._runs[0].submission.args.scalar(0) == step
            harness.cw.completed[0].set()
            harness.wait_state(0, worker_mod._TASK_DONE)
        assert max(counts) < limit
        assert [item.name for item in opened] == [item.name for item in templates] + [templates[1].name]
        assert opened[0].buf is not None
        assert opened[1].buf is None
    assert all(item.buf is None for item in opened)


@pytest.mark.parametrize("padded", [False, True], ids=["exact", "16KiB"])
@pytest.mark.parametrize("fault", ["missing", "length", "decode", "generation"])
def test_chip_child_returns_failed_group_frame_before_reuse(monkeypatch, fault, padded):
    # One scalar column with distinct values for the two logical ranks.
    wire = struct.pack("=4IQI2Q", 0x53504D44, 2, 0, 1, 1, 2, 17, 41)
    template = SharedMemory(create=True, size=16 * 1024 if padded else len(wire))
    harness = _TwoFrameLoopHarness()
    ack_at_failure = []

    def ack(index):
        return _mailbox_load_u64(
            harness.mailbox_addr + harness._entry_offset(index) + worker_mod._OFF_ENTRY_FRAME_CONSUMED_GENERATION
        )

    def record_terminal(address, value):
        if address == harness.state_addr(0) and value == worker_mod._TASK_FAILED:
            ack_at_failure.append((ack(0), _mailbox_load_i32(harness.frame_state_addr(0))))
        _mailbox_store_i32(address, value)

    try:
        assert template.buf is not None
        template.buf[: len(wire)] = wire
        monkeypatch.setattr(worker_mod, "_mailbox_store_i32", record_terminal)
        if fault == "missing":
            _publish_template(harness, 0, template.name + "_missing", len(wire))
            reason = b"FileNotFoundError"
        elif fault == "length":
            _publish_template(harness, 0, template.name, template.size + 1)
            reason = b"Group template length exceeds shared memory capacity"
        elif fault == "generation":
            struct.pack_into("=Q", template.buf, 16, 77)
            _publish_template(harness, 0, template.name, len(wire))
            reason = b"stale Group template generation"
        else:
            template.buf[0] ^= 1
            _publish_template(harness, 0, template.name, len(wire))
            reason = b"invalid Group template header"
        harness.start()
        harness.wait_state(0, worker_mod._TASK_FAILED)
        assert ack_at_failure == [(1, _IDLE)]
        error = harness._entry_offset(0) + worker_mod._OFF_ENTRY_ERROR_TEXT
        assert reason in bytes(harness.buf[error : error + MAILBOX_ERROR_MSG_SIZE])
        assert not harness.cw.prepare_identities

        template.buf[: len(wire)] = wire
        struct.pack_into("=Q", template.buf, 16, 2)
        _publish_template(harness, 1, template.name, len(wire))
        assert harness.cw.launched[1].wait(5.0)
        assert (ack(0), ack(1)) == (1, 2)
        assert harness.cw._runs[0].submission.args.scalar(0) == 41
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
    finally:
        harness.close()
        template.close()
        template.unlink()


def test_two_frame_stages_b_without_native_prepare_until_a_finalizes():
    harness = _TwoFrameLoopHarness(chip_runtime="tensormap_and_ringbuffer")
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish(1, 2)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.preparation_disposition(1) == worker_mod._VALIDATED_ONLY
        assert not harness.cw.prepared[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0

        harness.cw.completed[0].set()
        assert harness.cw.finalized[0].wait(5.0)
        assert harness.cw.launched[1].wait(5.0)
        assert _mailbox_load_i32(harness.accepted_addr(1)) == worker_mod._TASK_ACCEPTED
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)

        lifecycle = [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}]
        assert lifecycle == [
            ("prepare", 0),
            ("launch", 0),
            ("finalize", 0),
            ("prepare", 1),
            ("launch", 1),
            ("finalize", 1),
        ]
        launch_entries = [event for event in harness.cw.events if event[0] == "launch_enter"]
        assert launch_entries == [
            ("launch_enter", 0, 0, worker_mod._FRAME_STAGED),
            ("launch_enter", 1, 0, worker_mod._FRAME_STAGED),
        ]
    finally:
        harness.close()


def test_two_frame_diagnostic_barrier_is_independent_of_host_log_drain(monkeypatch):
    harness = _TwoFrameLoopHarness()
    calls = []
    monkeypatch.setattr(harness.cw, "flush_diagnostics", lambda ms: calls.append(("device", ms)), raising=False)
    monkeypatch.setattr(worker_mod, "_flush_host_log_or_warn", lambda _context, ms: calls.append(("host", ms)) or False)
    try:
        struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_DFX_FLUSH)
        struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, 1000)
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
        harness.start()
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0
        assert calls == [("device", 1000)]
    finally:
        harness.close()


@pytest.mark.parametrize("chip_swimlane,flushed", [(4, True), (4, False), (0, False)])
def test_two_frame_swimlane_log_flush_before_completion(monkeypatch, chip_swimlane, flushed):
    entered = threading.Event()
    release = threading.Event()

    def flush(context):
        entered.set()
        if chip_swimlane:
            assert release.wait(5.0)
        return flushed

    monkeypatch.setattr(worker_mod, "_flush_host_log_or_warn", flush)
    harness = _TwoFrameLoopHarness(chip_runtime="host_build_graph")
    try:
        harness.publish(0, 1, diagnostics=True, chip_swimlane=chip_swimlane)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        if not chip_swimlane:
            harness.wait_state(0, worker_mod._TASK_DONE)
            assert not entered.is_set(), "PMU-only completion must not flush the Host log"
            return
        assert entered.wait(5.0), "completion did not flush the swimlane Host log"
        assert _mailbox_load_i32(harness.state_addr(0)) == worker_mod._TASK_LAUNCHED
        release.set()
        expected = worker_mod._TASK_DONE if flushed else worker_mod._TASK_FAILED
        harness.wait_state(0, expected)
    finally:
        release.set()
        harness.close()


@pytest.mark.parametrize(
    ("platform", "runtime", "core_swimlane", "expected"),
    [
        ("a5", "tensormap_and_ringbuffer", 1, True),
        ("a5sim", "tensormap_and_ringbuffer", 1, False),
        ("a5", "host_build_graph", 1, True),
        ("a5sim", "host_build_graph", 1, False),
        ("a5", "host_build_graph", 0, False),
        ("a5", "tensormap_and_ringbuffer", 0, False),
    ],
)
def test_chip_dispatch_marks_only_a5_core_swimlane_for_close(platform, runtime, core_swimlane, expected):
    harness = _TwoFrameLoopHarness(chip_platform=platform, chip_runtime=runtime)
    harness.cw._validate_execution_context = lambda: None
    try:
        assert not worker_mod._child_used_core_swimlane(harness.shm)
        harness.publish(0, 1, state=worker_mod._PREPARE_READY, core_swimlane=core_swimlane)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert worker_mod._child_used_core_swimlane(harness.shm) is expected
        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        harness.publish(1, 2)
        assert harness.cw.launched[1].wait(5.0)
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
        assert worker_mod._child_used_core_swimlane(harness.shm) is expected
    finally:
        harness.close()


def test_two_frame_success_survives_successor_poison_during_recursive_progress(monkeypatch):
    harness = _TwoFrameLoopHarness()
    lane = harness.cw
    progress = lane._progress

    def recursive_progress(target):
        # Native progress of a successor may also retire its FIFO predecessor.
        if not target.terminal and target.submission.slot_id == 1 and len(lane._runs) == 2:
            lane.completed[0].set()
            assert progress(lane._runs[0])
            lane.completed[1].set()
        return progress(target)

    monkeypatch.setattr(lane, "_progress", recursive_progress)
    lane.finalize_errors[(1, 11)] = RuntimeError("successor finalize failed")
    try:
        harness.publish(0, 1)
        harness.publish(1, 2)
        harness.start()
        harness.thread.join(5.0)
        assert not harness.thread.is_alive()
        assert _mailbox_load_i32(harness.state_addr(0)) == worker_mod._TASK_DONE
        assert _mailbox_load_i32(harness.state_addr(1)) == worker_mod._TASK_FAILED
        # The terminal report lives on the run-state entry, not the frame: the frame carried only
        # the payload and went back to the parent long before this run finished.
        offset = harness._entry_offset(1) + worker_mod._OFF_ENTRY_ERROR_TEXT
        message = bytes(harness.buf[offset : offset + worker_mod.MAILBOX_ERROR_MSG_SIZE])
        assert b"successor finalize failed" in message
    finally:
        harness.close()


def test_mailbox_preserves_input_pool_offset_through_staging(monkeypatch):
    from unittest.mock import Mock

    harness = _TwoFrameLoopHarness(chip_runtime="host_build_graph", chip_platform="a5")
    submit = Mock(wraps=harness.cw._submit_chip_run_materialized)
    monkeypatch.setattr(harness.cw, "_submit_chip_run_materialized", submit)
    try:
        harness.cw.completed[0].set()
        harness.publish(0, 1)
        _mailbox_store_i32(
            harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_INPUT_PACK_OFFSET, 2048
        )
        harness.start()
        harness.wait_state(0, worker_mod._TASK_DONE)
        assert submit.call_args.kwargs["input_pack_offset"] == 2048
    finally:
        harness.close()


@pytest.mark.parametrize(("code", "message"), [(0, ""), (0, "note"), (7, ""), (7, "rejected")])
def test_two_frame_success_uses_parent_defaults_unless_hook_provides_a_result(code, message):
    harness = _TwoFrameLoopHarness(on_task_done_success=lambda: (code, message))
    try:
        harness.cw.completed[0].set()
        harness.publish(0, 1)
        with patch.object(worker_mod, "_write_entry_error", wraps=worker_mod._write_entry_error) as write:
            harness.start()
            harness.wait_state(0, worker_mod._TASK_FAILED if code else worker_mod._TASK_DONE)
            assert write.call_count == int(bool(code or message))
        offset = harness._entry_offset(0)
        assert struct.unpack_from("=i", harness.buf, offset + worker_mod._OFF_ENTRY_ERROR)[0] == code
        text = offset + worker_mod._OFF_ENTRY_ERROR_TEXT
        assert bytes(harness.buf[text : text + len(message) + 1]) == message.encode() + b"\x00"
    finally:
        harness.close()


@pytest.mark.parametrize("hook_code", [0, 7])
def test_mailbox_completed_program_publishes_once_without_another_native_wait(monkeypatch, hook_code):
    hooks = []

    def hook():
        hooks.append(True)
        return hook_code, ""

    harness = _TwoFrameLoopHarness(on_task_done_success=hook, reports_admissible_sets=True)
    progress = _FakeChipRun._progress_mailbox

    def inline_progress(requests):
        return [
            (prepared, launched, False, ended or terminal, 2 if ended or terminal else None)
            for prepared, launched, ended, terminal, _ in progress(requests)
        ]

    def redundant_wait(run):
        raise AssertionError("program already finalized during mailbox progress")

    monkeypatch.setattr(_FakeChipRun, "_progress_mailbox", staticmethod(inline_progress))
    monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", redundant_wait)
    try:
        harness.cw.completed[0].set()
        harness.publish(0, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_FAILED if hook_code else worker_mod._TASK_DONE)
        assert hooks == [True]
        assert harness.admissible_sets(0) == 2
    finally:
        harness.close()


def _completed_program_mailbox(monkeypatch, capacity):
    from unittest.mock import Mock

    progress = _FakeChipRun._progress_mailbox

    def inline(requests):
        return [
            (prepared, launched, False, ended or terminal, capacity if ended or terminal else None)
            for prepared, launched, ended, terminal, _ in progress(requests)
        ]

    observer = Mock(side_effect=AssertionError("already completed in native progress"))
    monkeypatch.setattr(_FakeChipRun, "_progress_mailbox", staticmethod(inline))
    monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", observer)
    return observer


@pytest.mark.parametrize("capacity", [0, 2])
def test_no_hook_inline_end_precedes_python_tail_without_entry_reuse(monkeypatch, capacity):
    observer = _completed_program_mailbox(monkeypatch, capacity)
    entered, release = threading.Event(), threading.Event()
    imports = worker_mod.ImportRegistry

    def finish_use(_identity):
        entered.set()
        assert release.wait(5)

    def with_mapping(context):
        registry = imports(context)
        registry.host_mappings = SimpleNamespace(
            acquire=lambda *_: None, release=finish_use, require_closed=lambda: None
        )
        return registry

    monkeypatch.setattr(worker_mod, "ImportRegistry", with_mapping)
    harness = _TwoFrameLoopHarness(reports_admissible_sets=True)
    try:
        harness.publish(0, 1)
        generation_addr = harness.state_addr(0) - worker_mod._OFF_ENTRY_STATE + worker_mod._OFF_ENTRY_GENERATION
        generation = worker_mod._mailbox_load_u64(generation_addr)
        harness.cw.completed[0].set()
        harness.start()
        assert entered.wait(5)
        assert worker_mod._mailbox_load_i32(harness.state_addr(0)) == worker_mod._TASK_ENDED
        assert worker_mod._mailbox_load_u64(generation_addr) == generation
        assert harness.run_id(0) == 5
        assert harness.admissible_sets(0) == capacity
        assert observer.call_count == 0
        release.set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        assert observer.call_count == 0
    finally:
        release.set()
        harness.close()


@pytest.mark.parametrize(("fail_ccu", "hook_raises"), [(False, False), (False, True), (True, False)])
def test_ccu_proof_precedes_end_and_hook_with_no_native_reobservation(
    monkeypatch, ccu_run_frames, fail_ccu, hook_raises
):
    observer = _completed_program_mailbox(monkeypatch, 2)
    harness = ccu_run_frames
    from unittest.mock import Mock

    harness.cw.reclaim_stopped_ccu_owners = Mock()
    entered, release, hooked, hook_release = (threading.Event() for _ in range(4))
    calls, ended_states, uses = [], [], set()
    imports = worker_mod.ImportRegistry

    def with_mapping(context):
        registry = imports(context)
        registry.host_mappings = SimpleNamespace(
            acquire=lambda identity, _: uses.add(identity), release=uses.discard, require_closed=lambda: None
        )
        return registry

    monkeypatch.setattr(worker_mod, "ImportRegistry", with_mapping)
    store = worker_mod._mailbox_store_i32

    def observe(address, state):
        if address == harness.state_addr(0):
            ended_states.append(state)
        store(address, state)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe)

    def control(_communicator, _run, operation):
        calls.append(operation)
        if operation == 3:
            entered.set()
            assert release.wait(5)
            if fail_ccu:
                raise RuntimeError("test stop unconfirmed")
        return 0

    harness.cw.control_ccu_run_set.side_effect = control

    def hook():
        hooked.set()
        assert hook_release.wait(5)
        if hook_raises:
            raise RuntimeError("late hook failure")
        return 7, "late hook failure"

    harness.thread._kwargs["on_task_done_success"] = hook
    harness.publish(0, 1)
    harness.cw.completed[0].set()
    try:
        harness.start()
        assert entered.wait(5)
        assert worker_mod._TASK_ENDED not in ended_states
        assert not hooked.is_set()
        assert observer.call_count == 0
        release.set()
        if fail_ccu:
            harness.wait_state(0, worker_mod._TASK_FAILED)
            assert worker_mod._TASK_ENDED not in ended_states
            assert not hooked.is_set()
            assert uses, "unconfirmed CCU owner must retain its Host use"
            assert 7 not in calls
        else:
            assert hooked.wait(5)
            assert worker_mod._mailbox_load_i32(harness.state_addr(0)) == worker_mod._TASK_ENDED
            assert calls.count(3) == calls.count(7) == 1
            assert not uses
            hook_release.set()
            harness.wait_state(0, worker_mod._TASK_FAILED)
            assert harness.error_code(0) == (1 if hook_raises else 7)
        assert observer.call_count == 0
    finally:
        release.set()
        hook_release.set()
        worker_mod._mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
        harness.stop()


def test_two_frame_publishes_launch_before_polling_immediate_completion():
    harness = _TwoFrameLoopHarness()
    try:
        harness.cw.completed[0].set()
        harness.publish(0, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_DONE)

        assert harness.cw.poll_states[0] == (0, worker_mod._TASK_LAUNCHED)
    finally:
        harness.close()


@pytest.mark.parametrize("measured", [False, True])
def test_two_frame_publishes_capacity_only_for_a_measuring_endpoint(measured):
    harness = _TwoFrameLoopHarness(reports_admissible_sets=measured)
    harness.cw._admissible_run_resource_sets = 1
    try:
        harness.cw.completed[0].set()
        harness.publish(0, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_DONE)

        assert harness.admissible_sets(0) == (1 if measured else 0)
    finally:
        harness.close()


def test_two_frame_hbg_prepares_b_while_a_runs_but_accepts_only_after_launch():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.preparation_disposition(1) == worker_mod._NATIVE_PREPARED
        assert harness.cw.prepared[1].is_set()
        assert not harness.cw.finalized[0].is_set()
        assert not harness.cw.launched[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0

        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        assert harness.cw.wait_for_non_head_progress(1)
        assert not harness.cw.launched[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0

        harness.cw.completed[0].set()
        assert harness.cw.finalized[0].wait(5.0)
        assert harness.cw.launched[1].wait(5.0)
        assert _mailbox_load_i32(harness.accepted_addr(1)) == worker_mod._TASK_ACCEPTED
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)

        lifecycle = [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}]
        assert lifecycle == [
            ("prepare", 0),
            ("launch", 0),
            ("prepare", 1),
            ("finalize", 0),
            ("launch", 1),
            ("finalize", 1),
        ]
    finally:
        harness.close()


def test_two_frame_hbg_publishes_failure_instead_of_staged_when_prepare_fails():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.cw.prepare_errors[(0, 11)] = RuntimeError("prepare failed")
        harness.publish(0, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_FAILED)
        assert harness.error_code(0) == 1
        assert not harness.cw.prepared[0].is_set()
        assert not harness.cw.launched[0].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
    finally:
        harness.close()


@pytest.mark.parametrize("grant", [worker_mod._OFF_ENTRY_PREPARE_ORDERED, worker_mod._OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS])
def test_staged_preparation_refusal_preserves_the_next_run(grant):
    harness = _TwoFrameLoopHarness(chip_runtime="host_build_graph")
    try:
        harness.cw.prepare_errors[(0, 11)] = worker_mod.RunPreparationRefused("preparation refused")
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        _mailbox_store_i32(harness.mailbox_addr + harness._entry_offset(0) + grant, 1)
        harness.wait_state(0, worker_mod._TASK_FAILED)
        assert not harness.cw.launched[0].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
        assert not harness.cw.admission_stopped

        harness.cw.completed[1].set()
        harness.publish(1, 2, run_id=6)
        harness.wait_state(1, worker_mod._TASK_DONE)
        assert harness.cw.launched[1].is_set()
    finally:
        harness.close()


def test_two_frame_hbg_waits_for_first_token_to_launch_before_preparing_second():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1)
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.start()

        assert harness.cw.launched[0].wait(5.0)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.cw.prepared[1].is_set()
        assert not harness.cw.finalized[0].is_set()
        assert [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch"}] == [
            ("prepare", 0),
            ("launch", 0),
            ("prepare", 1),
        ]

        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.cw.completed[0].set()
        assert harness.cw.launched[1].wait(5.0)
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
    finally:
        harness.close()


def test_two_frame_hbg_prepares_and_launches_reverse_ready_frames_by_dispatch_id():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 2)
        harness.publish(1, 1)
        harness.start()

        assert harness.cw.launched[1].wait(5.0)
        assert not harness.cw.launched[0].is_set()
        assert [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch"}] == [
            ("prepare", 1),
            ("launch", 1),
            ("prepare", 0),
        ]
        assert harness.cw.prepare_identities == [(1, 11, 5, 1), (0, 11, 5, 2)]

        harness.cw.completed[1].set()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


@pytest.mark.parametrize("publish_at", ["empty-read", "frame-return"])
def test_two_frame_hbg_preserves_dispatch_order_during_scan(publish_at):
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True, chip_runtime="host_build_graph", granted_sets=3
    )
    load = worker_mod._mailbox_load_i32
    release = worker_mod._return_request_frame
    published = False

    def publish_successors():
        nonlocal published
        published = True
        harness.publish(1, 14, run_id=14, frame_index=0, state=worker_mod._PREPARE_READY)
        harness.publish(2, 15, run_id=15, frame_index=1, state=worker_mod._PREPARE_READY)

    def read_state(addr):
        state = load(addr)
        if not published and addr == harness.frame_state_addr(0) and state == worker_mod._IDLE:
            publish_successors()
        return state

    def return_frame(frame_addr, entry_addr, generation):
        release(frame_addr, entry_addr, generation)
        if not published:
            publish_successors()

    try:
        harness.publish(0, 13, run_id=13)
        if publish_at == "empty-read":
            hook = patch.object(worker_mod, "_mailbox_load_i32", read_state)
        else:
            hook = patch.object(worker_mod, "_return_request_frame", return_frame)
        with hook:
            harness.start()
            harness.wait_state(1, worker_mod._FRAME_STAGED)
            harness.wait_state(2, worker_mod._FRAME_STAGED)

        assert [event[1] for event in harness.cw.events if event[0] == "submit"] == [13, 14, 15]
        assert harness.cw.launched[0].is_set()
        assert not harness.cw.finalized[0].is_set()
        assert harness.preparation_disposition(1) == worker_mod._NATIVE_PREPARED
        assert not harness.cw.prepared[2].is_set()

        for index in (1, 2):
            _mailbox_store_i32(harness.state_addr(index), worker_mod._ACTIVATE)
            harness.cw.completed[index - 1].set()
            assert harness.cw.launched[index].wait(5.0)
        harness.cw.completed[2].set()
        harness.wait_state(2, worker_mod._TASK_DONE)
        assert [row[3] for row in harness.cw.prepare_identities] == [13, 14, 15]
    finally:
        harness.close()


def test_two_frame_hbg_does_not_prepare_high_dispatch_successor_before_active_frame():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 2, state=worker_mod._PREPARE_READY)
        harness.publish(1, 1)
        harness.start()

        assert harness.cw.launched[1].wait(5.0)
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert harness.cw.prepared[0].is_set()
        assert not harness.cw.launched[0].is_set()
        assert [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch"}] == [
            ("prepare", 1),
            ("launch", 1),
            ("prepare", 0),
        ]

        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        harness.cw.completed[1].set()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


@pytest.mark.parametrize("diagnostic_frame", ["active", "successor"])
def test_two_frame_hbg_defers_diagnostic_native_prepare_until_predecessor_finalizes(diagnostic_frame):
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1, diagnostics=diagnostic_frame == "active")
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish(
            1,
            2,
            state=worker_mod._PREPARE_READY,
            diagnostics=diagnostic_frame == "successor",
        )
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert not harness.cw.prepared[1].is_set()

        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.cw.completed[0].set()
        assert harness.cw.finalized[0].wait(5.0)
        assert harness.cw.launched[1].wait(5.0)
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)

        lifecycle = [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}]
        assert lifecycle == [
            ("prepare", 0),
            ("launch", 0),
            ("finalize", 0),
            ("prepare", 1),
            ("launch", 1),
            ("finalize", 1),
        ]
    finally:
        harness.close()


def test_two_frame_launches_by_dispatch_id_when_frames_are_ready_in_reverse_order():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 2)
        harness.publish(1, 1)
        harness.start()
        assert harness.cw.launched[1].wait(5.0)
        assert not harness.cw.prepared[0].is_set()
        harness.cw.completed[1].set()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        launches = [event for event in harness.cw.events if event[0] == "launch"]
        assert launches == [("launch", 1), ("launch", 0)]
    finally:
        harness.close()


def test_two_frame_prepare_ready_waits_for_sticky_activation():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert harness.preparation_disposition(0) == worker_mod._VALIDATED_ONLY
        assert not harness.cw.prepared[0].is_set()

        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


def test_two_frame_hbg_lone_prepare_ready_stages_before_native_prepare():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert not harness.cw.prepared[0].is_set()

        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        assert harness.cw.launched[0].wait(5.0)
        assert harness.cw.prepared[0].is_set()
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


def test_two_frame_ordered_preparation_at_front_waits_for_activation():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        _mailbox_store_i32(harness.state_addr(0) + worker_mod._OFF_ENTRY_PREPARE_ORDERED, 1)
        _wait_for_observed_state(
            lambda: harness.preparation_disposition(0) == worker_mod._NATIVE_PREPARED,
            "ordered preparation was not published",
        )
        assert harness.cw.prepared[0].is_set()
        assert _mailbox_load_i32(harness.state_addr(0)) == worker_mod._FRAME_STAGED
        assert not harness.cw.launched[0].is_set()

        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


def test_two_frame_hbg_prepares_already_staged_successor_after_active_claim():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert not harness.cw.prepared[1].is_set()

        harness.publish(0, 1)
        assert harness.cw.launched[0].wait(5.0)
        assert harness.cw.prepared[1].wait(5.0)
        assert [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch"}] == [
            ("prepare", 0),
            ("launch", 0),
            ("prepare", 1),
        ]

        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.cw.completed[0].set()
        assert harness.cw.launched[1].wait(5.0)
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
    finally:
        harness.close()


@pytest.mark.parametrize(
    "ended, requested, full, expected_reads, expected_delivery",
    [
        pytest.param(0, False, False, [], [], id="no-end"),
        pytest.param(1, True, False, [], [0], id="requested-while-next-runs"),
        pytest.param(1, False, False, [0, 1, 2], [], id="first-free"),
        pytest.param(2, False, False, [0, 1, 2, 3], [], id="share-free-check"),
        pytest.param(2, False, True, [0, 1, 2, 3, 4], [0, 1], id="share-full-check"),
    ],
)
def test_two_frame_result_delivery_capacity_reads(
    monkeypatch, ended, requested, full, expected_reads, expected_delivery
):
    # One live execution keeps the idle fallback out of this pass.
    count = max(2, ended + 1)
    harness = _TwoFrameLoopHarness(granted_sets=count, chip_runtime="host_build_graph")
    entries = [harness.mailbox_addr + harness._entry_offset(i) for i in range(mailbox_run_entry_count(count))]
    generations = [addr + worker_mod._OFF_ENTRY_GENERATION for addr in entries]
    events = []
    measuring = False
    sampled = threading.Event()
    states = []

    def load(address):
        if measuring and address in generations:
            events.append(("read", generations.index(address)))
        return _mailbox_load_u64(address)

    def progress(requests):
        nonlocal measuring
        # Bound the sample by two native progress calls. Frame admission and
        # shutdown check generations for ownership outside this interval.
        if measuring:
            measuring = False
            states.extend(_mailbox_load_i32(harness.state_addr(i)) for i in range(count))
            sampled.set()
        if not sampled.is_set() and len(requests) == count and all(published for _, _, published in requests):
            measuring = True
            for run, _, _ in requests[:ended]:
                harness.cw._finish(run)
        return [(True, True, measuring and i < ended, False, None) for i in range(len(requests))]

    observe = _FakeChipRun._raise_if_failed

    def deliver(run):
        if measuring:
            events.append(("deliver", run.submission.slot_id))
        observe(run)

    monkeypatch.setattr(worker_mod, "_mailbox_load_u64", load)
    monkeypatch.setattr(_FakeChipRun, "_progress_mailbox", staticmethod(progress))
    monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", deliver)
    try:
        if full:
            for address in generations[count:]:
                _mailbox_store_u64(address, 1)
        harness.publish(0, 1)
        harness.publish(1, 2)
        if requested:
            _mailbox_store_i32(entries[0] + worker_mod._OFF_ENTRY_OBSERVATION_REQUESTED, 1)
        harness.start()
        if count == 3:
            harness.wait_state(0, worker_mod._TASK_LAUNCHED)
            harness.publish(2, 3)
        assert sampled.wait(5.0)
        assert events == [("read", i) for i in expected_reads] + [("deliver", i) for i in expected_delivery]
        end_state = worker_mod._TASK_DONE if expected_delivery else worker_mod._TASK_ENDED
        assert states == [end_state] * ended + [worker_mod._TASK_LAUNCHED] * (count - ended)
    finally:
        harness.close()


def test_two_frame_observation_does_not_preempt_a_published_successor(monkeypatch):
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    launch = harness.cw._launch_native_run

    def publish_during_launch(token):
        launch(token)
        if token.slot_id == 0:
            # The producer publishes the next request after this iteration's
            # frame scan, then requests the first run's strong observation.
            harness.publish(1, 2, state=worker_mod._PREPARE_READY)
            address = harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_OBSERVATION_REQUESTED
            _mailbox_store_i32(address, 1)

    monkeypatch.setattr(harness.cw, "_launch_native_run", publish_during_launch)
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        assert harness.cw.prepared[1].wait(1.0), "published successor must be prepared before blocking observation"
        assert not harness.cw.completed[0].is_set()
        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.cw.completed[0].set()
        assert harness.cw.launched[1].wait(5.0)
        harness.cw.completed[1].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        harness.wait_state(1, worker_mod._TASK_DONE)
    finally:
        harness.cw.completed[0].set()
        harness.cw.completed[1].set()
        harness.close()


def test_two_frame_consumes_new_frame_before_observing_completed_run(monkeypatch):
    harness = _TwoFrameLoopHarness(supports_concurrent_native_prepare=True, chip_runtime="host_build_graph")
    ended = threading.Event()
    frame_at_observation: list[int] = []
    original_progress = _FakeChipRun.observe
    original_raise = _FakeChipRun._raise_if_failed

    def progress(run):
        if run.submission.slot_id != 0:
            return original_progress(run)
        if not ended.is_set():
            harness.publish(1, 2, state=worker_mod._PREPARE_READY)
            ended.set()
        return True

    def finish(run):
        if run.submission.slot_id == 0 and ended.is_set():
            frame_at_observation.append(_mailbox_load_i32(harness.frame_state_addr(1)))
            harness.cw._finish(run)
            return
        original_raise(run)

    monkeypatch.setattr(_FakeChipRun, "observe", progress)
    monkeypatch.setattr(
        _FakeChipRun, "execution_ended", property(lambda run: run.submission.slot_id == 0 and ended.is_set())
    )
    monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", finish)
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        obs_addr = harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_OBSERVATION_REQUESTED
        _mailbox_store_i32(obs_addr, 1)
        harness.wait_state(0, worker_mod._TASK_DONE)
        assert frame_at_observation == [worker_mod._IDLE]
    finally:
        harness.cw.completed[0].set()
        harness.cw.completed[1].set()
        harness.close()


def test_two_frame_processes_control_while_native_run_is_active():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_MALLOC)
        struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, 4096)
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
        assert harness.cw.malloc_called.wait(5.0)
        assert _mailbox_load_i32(harness.mailbox_addr + _OFF_STATE) == worker_mod._CONTROL_DONE
        assert struct.unpack_from("Q", harness.buf, worker_mod._CTRL_OFF_RESULT)[0] == 0xCAFE
        assert not harness.cw.completed[0].is_set()

        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        harness.close()


@pytest.fixture
def ccu_control_loop(monkeypatch):
    import simpler.ccu as ccu_mod

    harness = _TwoFrameLoopHarness()
    cw: Any = harness.cw
    cw.ccu_registrations = []
    cw.ccu_controls = []
    cw.register_ccu_callable = lambda *args: cw.ccu_registrations.append(args) or 17
    cw.control_ccu_run = lambda *args: cw.ccu_controls.append(args) or 0
    monkeypatch.setattr(worker_mod, "_require_base_communicator", lambda _: 1)
    monkeypatch.setattr(ccu_mod, "runtime_build_identity", lambda: (bytes(32), bytes(32)))
    try:
        harness.start()
        registration = worker_mod._CCU_DOMAIN_REQUEST.pack(8, 0, 5, harness.digest, 0)
        registration += struct.pack("<QII2I", 7, 2, 0, 0, 1)
        harness.publish_ccu_control(registration)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0, bytes(
            harness.buf[worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + 256]
        ).split(b"\0")[0]
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
        harness.publish(0, 1)
        assert cw.launched[0].wait(5.0)
        yield harness
    finally:
        harness.close()


def test_two_frame_ccu_association_completes_while_run_is_active(ccu_control_loop):
    harness = ccu_control_loop
    payload = worker_mod._CCU_DOMAIN_REQUEST.pack(9, 0, 6, harness.digest, 0) + struct.pack("<Q", 100)
    for _ in range(2):
        reply = harness.publish_ccu_control(payload)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0, bytes(
            harness.buf[worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + 256]
        ).split(b"\0")[0]
        assert worker_mod._CCU_DOMAIN_REQUEST.unpack_from(reply.buf)[-1] == 17
        assert not harness.cw.completed[0].is_set()
        assert not harness.cw.finalized[0].is_set()
        assert harness.cw.ccu_controls == []
        assert len(harness.cw.ccu_registrations) == 1
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
    harness.cw.completed[0].set()
    harness.wait_state(0, worker_mod._TASK_DONE)


@pytest.mark.parametrize("operation", [1, 3, 4, 5, 7])
def test_two_frame_ccu_hardware_control_waits_for_run_retirement(ccu_control_loop, operation):
    harness = ccu_control_loop
    payload = worker_mod._CCU_DOMAIN_REQUEST.pack(8, 0, operation, harness.digest, 0)
    if operation == 5:
        payload += struct.pack("<QII2I", 7, 2, 0, 0, 1)
    harness.publish_ccu_control(payload)
    harness.assert_control_stays_pending()
    assert harness.cw.ccu_controls == []
    assert len(harness.cw.ccu_registrations) == 1
    harness.cw.completed[0].set()
    assert harness.cw.finalized[0].wait(5.0)
    harness.wait_control_state(worker_mod._CONTROL_DONE)
    assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0, bytes(
        harness.buf[worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + 256]
    ).split(b"\0")[0]
    if operation == 5:
        assert len(harness.cw.ccu_registrations) == 2
    else:
        assert harness.cw.ccu_controls == [(1, 8, operation, 0)]


@pytest.fixture
def ccu_run_frames(monkeypatch):
    from unittest.mock import Mock

    from simpler import ccu

    harness = _TwoFrameLoopHarness()
    cw: Any = harness.cw
    args = TaskArgs().with_ccu_bindings([(8, 17, 0)])
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_: args)
    monkeypatch.setattr(worker_mod, "_require_base_communicator", lambda _: 1)
    monkeypatch.setattr(ccu, "runtime_build_identity", lambda: (bytes(32), bytes(32)))
    cw.register_ccu_callable = Mock(return_value=17)
    cw.prepare_ccu_run_set = Mock(return_value=42)
    cw.control_ccu_run_set = Mock(return_value=0)
    registration = worker_mod._CCU_DOMAIN_REQUEST.pack(8, 0, 9, harness.digest, 0)
    harness.publish_ccu_control(registration + struct.pack("<QIII2I", 7, 2, 0, 0, 0, 1))
    try:
        yield harness
    finally:
        harness.close()


@pytest.mark.parametrize("fail_prepare", [False, True], ids=["access-validation", "binding-preparation"])
def test_ccu_validation_failure_rejects_remaining_frames_before_native_submit(
    ccu_run_frames, monkeypatch, fail_prepare
):
    from unittest.mock import Mock

    harness = ccu_run_frames
    if fail_prepare:
        harness.cw.prepare_ccu_run_set.side_effect = RuntimeError("binding preparation failed")
    validate = Mock(side_effect=[ValueError("invalid host access"), None])
    monkeypatch.setattr(worker_mod, "_validate_chip_directions", validate)
    submit = Mock(wraps=harness.cw._submit_chip_run_materialized)
    monkeypatch.setattr(harness.cw, "_submit_chip_run_materialized", submit)
    harness.publish(0, 1)
    harness.publish(1, 2)
    harness.start()
    for index in (0, 1):
        harness.wait_state(index, worker_mod._TASK_FAILED)
        assert _mailbox_load_i32(harness.accepted_addr(index)) == 0
    assert harness.cw.admission_stopped
    harness.cw.prepare_ccu_run_set.assert_called_once()
    assert validate.call_count == int(not fail_prepare)
    submit.assert_not_called()


def _start_ccu_preparation(harness, path):
    staged = path in ("promoted", "ordered")
    harness.publish(0, 1, state=worker_mod._PREPARE_READY if staged else worker_mod._TASK_READY)
    harness.start()
    if staged:
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        if path == "ordered":
            _mailbox_store_i32(harness.state_addr(0) + worker_mod._OFF_ENTRY_PREPARE_ORDERED, 1)
        else:
            _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)


@pytest.mark.parametrize("path", ["direct", "promoted", "ordered"])
@pytest.mark.parametrize("released", [True, False], ids=["rollback-complete", "rollback-unconfirmed"])
def test_ccu_rejected_prepare_never_starts_missions(ccu_run_frames, monkeypatch, path, released):
    harness = ccu_run_frames
    cw = harness.cw
    reason = "native preparation rejected"
    error = worker_mod.RunPreparationRefused if released else RuntimeError
    cw.prepare_errors[(0, 11)] = error(reason)
    if not released:
        monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", property(lambda _run: True))
    _start_ccu_preparation(harness, path)
    harness.wait_state(0, worker_mod._TASK_FAILED)
    offset = harness._entry_offset(0) + worker_mod._OFF_ENTRY_ERROR_TEXT
    assert reason.encode() in bytes(harness.buf[offset : offset + MAILBOX_ERROR_MSG_SIZE])
    assert not cw.launched[0].is_set()
    assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
    assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == ([7] if released else [])


def _track_ccu_failure(harness, monkeypatch, index, *, fail_release=False):
    from unittest.mock import Mock

    imports = worker_mod.ImportRegistry
    mapped = set()
    terminals = []
    store = worker_mod._mailbox_store_i32

    def release(identity):
        if fail_release:
            raise RuntimeError("mapping failed")
        mapped.remove(identity.slot_id)

    def with_host_mappings(context):
        registry = imports(context)
        registry.host_mappings = SimpleNamespace(
            acquire=lambda identity, _: mapped.add(identity.slot_id),
            release=release,
            require_closed=lambda: None,
        )
        return registry

    def observe(address, value):
        if address == harness.state_addr(index) and value in (worker_mod._TASK_DONE, worker_mod._TASK_FAILED):
            terminals.append((value, harness.cw.admission_stopped, index in mapped))
        store(address, value)

    harness.cw.reclaim_stopped_ccu_owners = Mock()
    monkeypatch.setattr(worker_mod, "ImportRegistry", with_host_mappings)
    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe)
    return terminals


def _check_ccu_recovery(harness, index, terminals, *, mapping_retained=True):
    harness.wait_state(index, worker_mod._TASK_FAILED)
    offset = harness._entry_offset(index) + worker_mod._OFF_ENTRY_ERROR_TEXT
    message = bytes(harness.buf[offset : offset + MAILBOX_ERROR_MSG_SIZE]).split(b"\0", 1)[0].decode()
    assert not harness.cw.launched[index].is_set()
    assert _mailbox_load_i32(harness.accepted_addr(index)) == 0
    harness.cw.reclaim_stopped_ccu_owners.assert_not_called()
    _mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
    harness.stop()
    assert terminals == [(worker_mod._TASK_FAILED, True, mapping_retained)], message
    harness.cw.reclaim_stopped_ccu_owners.assert_called_once_with()
    return message


def _cancel_after_retry(harness, monkeypatch, command, error):
    cw = harness.cw
    terminals = _track_ccu_failure(harness, monkeypatch, 1)
    args = iter([TaskArgs(), TaskArgs().with_ccu_bindings([(8, 17, 0)])])
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_: next(args))
    store = worker_mod._mailbox_store_i32
    observe = _FakeChipRun._raise_if_failed
    waiting = []

    def publish_successor(address, value):
        store(address, value)
        if address == harness.state_addr(0) and value == worker_mod._TASK_ENDED:
            state = worker_mod._TASK_READY if command == "peer" else worker_mod._PREPARE_READY
            harness.publish(1, 2, state=state, run_id=6)
        if command != "peer" and address == harness.state_addr(1) and value == worker_mod._FRAME_STAGED:
            _mailbox_store_i32(address + worker_mod._OFF_ENTRY_PREPARE_ORDERED, 1)

    def observe_predecessor(run):
        if run.submission.slot_id == 0:
            # Strong observation releases the quota and retries the successor before its next poll.
            (successor,) = waiting
            assert cw._runs == [successor]
            successor.error = error
            cw._finish(successor)
            if command == "peer":
                _mailbox_store_i32(successor.peer_cancel_address, 1)
            elif command == "staged":
                _mailbox_store_i32(harness.state_addr(1), worker_mod._CANCEL_STAGED)
            else:
                struct.pack_into("=Q", harness.buf, harness._entry_offset(1) + worker_mod._OFF_ENTRY_RUN_ID, 7)
                _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        observe(run)

    def wait_for_quota(run):
        waiting.append(run)
        request = harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_OBSERVATION_REQUESTED
        _mailbox_store_i32(request, 1)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", publish_successor)
    monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda r: r.submission.slot_id == 0 and r.terminal))
    monkeypatch.setattr(_FakeChipRun, "_prepare_front", wait_for_quota)
    monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", observe_predecessor)
    harness.publish(0, 1)
    cw.completed[0].set()
    harness.start()
    return terminals


@pytest.mark.parametrize("command", ["peer", "staged", "stale"])
@pytest.mark.parametrize("cleanup", ["rollback-unconfirmed", "discard-failed", "released"])
def test_ccu_cancel_after_failed_retry_preserves_error(ccu_run_frames, monkeypatch, command, cleanup):
    harness = ccu_run_frames
    cw = harness.cw
    if cleanup == "rollback-unconfirmed":
        monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", property(lambda r: r.submission.slot_id == 1))
        error = RuntimeError("native rollback unconfirmed")
    else:
        error = worker_mod.RunPreparationRefused("original preparation refusal")
    if cleanup == "discard-failed":
        cw.control_ccu_run_set.side_effect = RuntimeError("CCU discard unconfirmed")

    terminals = _cancel_after_retry(harness, monkeypatch, command, error)
    message = _check_ccu_recovery(harness, 1, terminals, mapping_retained=cleanup != "released")
    assert str(error) in message
    if cleanup == "discard-failed":
        assert "CCU discard unconfirmed" in message.split(str(error), 1)[1]
    operations = [call.args[-1] for call in cw.control_ccu_run_set.call_args_list]
    assert operations == ([] if cleanup == "rollback-unconfirmed" else [7])


def test_ccu_native_peer_cancel_does_not_fence_lane(ccu_run_frames, monkeypatch):
    from _task_interface import _ChipRunCancelledBeforeLaunch

    harness = ccu_run_frames
    terminals = _cancel_after_retry(harness, monkeypatch, "peer", _ChipRunCancelledBeforeLaunch("peer cancelled"))
    harness.wait_state(1, worker_mod._TASK_FAILED)
    harness.stop()
    assert terminals == [(worker_mod._TASK_FAILED, False, False)]
    assert not harness.cw.launched[1].is_set()
    assert [call.args[-1] for call in harness.cw.control_ccu_run_set.call_args_list] == [7]
    harness.cw.reclaim_stopped_ccu_owners.assert_not_called()


@pytest.mark.parametrize("path", ["direct", "ordered", "delayed"])
def test_ccu_prepare_and_discard_errors_reach_parent_once(ccu_run_frames, monkeypatch, path):
    harness = ccu_run_frames
    cw = harness.cw
    terminals = _track_ccu_failure(harness, monkeypatch, 0)
    cw.prepare_errors[(0, 11)] = worker_mod.RunPreparationRefused("original preparation refusal")
    cw.control_ccu_run_set.side_effect = RuntimeError("CCU discard unconfirmed")
    if path == "delayed":
        # A resource wait arms a retry by the progress loop.
        monkeypatch.setattr(_FakeChipRun, "_prepare_front", lambda run: setattr(run, "prepare_at_front", True))
    _start_ccu_preparation(harness, path)
    message = _check_ccu_recovery(harness, 0, terminals)
    assert "original preparation refusal" in message
    assert "CCU discard unconfirmed" in message.split("original preparation refusal", 1)[1]
    assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == [7]


@pytest.mark.parametrize("path", ["direct", "promoted", "ordered", "poll"])
def test_ccu_native_cancel_preserves_ended_predecessor(ccu_run_frames, monkeypatch, path):
    from _task_interface import _ChipRunCancelledBeforeLaunch

    harness = ccu_run_frames
    cw = harness.cw
    terminals = _track_ccu_failure(harness, monkeypatch, 1)
    args = iter([TaskArgs(), TaskArgs().with_ccu_bindings([(8, 17, 0)])])
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_: next(args))
    store = worker_mod._mailbox_store_i32
    prepare = cw._prepare

    def publish_successor(address, value):
        store(address, value)
        if address == harness.state_addr(0) and value == worker_mod._TASK_ENDED:
            # A has returned its execution quota but still owns its result entry.
            state = worker_mod._PREPARE_READY if path in ("ordered", "promoted") else worker_mod._TASK_READY
            harness.publish(1, 2, state=state, run_id=6)
        if address == harness.state_addr(1) and value == worker_mod._FRAME_STAGED:
            if path == "ordered":
                _mailbox_store_i32(address + worker_mod._OFF_ENTRY_PREPARE_ORDERED, 1)
            elif path == "promoted":
                _mailbox_store_i32(address, worker_mod._ACTIVATE)

    def native_prepare(run):
        if run.submission.slot_id == 0:
            return prepare(run)
        assert _mailbox_load_i32(harness.state_addr(0)) == worker_mod._TASK_ENDED
        assert not _mailbox_load_i32(run.peer_cancel_address)
        _mailbox_store_i32(run.peer_cancel_address, 1)
        request = harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_OBSERVATION_REQUESTED
        _mailbox_store_i32(request, 1)
        raise _ChipRunCancelledBeforeLaunch("peer failed before launch")

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", publish_successor)
    monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda r: r.submission.slot_id == 0 and r.terminal))
    monkeypatch.setattr(cw, "_prepare", native_prepare)
    if path == "poll":
        monkeypatch.setattr(_FakeChipRun, "_prepare_front", lambda run: setattr(run, "prepare_at_front", True))
    harness.publish(0, 1)
    cw.completed[0].set()
    harness.start()
    harness.wait_state(1, worker_mod._TASK_FAILED)
    try:
        assert terminals == [(worker_mod._TASK_FAILED, False, False)]
        harness.wait_state(0, worker_mod._TASK_DONE)
    finally:
        _mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
        harness.stop()
    assert not cw.launched[1].is_set()
    assert _mailbox_load_i32(harness.accepted_addr(1)) == 0
    assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == [7]
    cw.reclaim_stopped_ccu_owners.assert_not_called()


@pytest.mark.parametrize("fault", ["rollback", "discard", "mapping", "after-begin"])
def test_ccu_native_cancel_requires_confirmed_cleanup(ccu_run_frames, monkeypatch, fault):
    from _task_interface import _ChipRunCancelledBeforeLaunch

    harness = ccu_run_frames
    cw = harness.cw
    terminals = _track_ccu_failure(harness, monkeypatch, 0, fail_release=fault == "mapping")
    cancellation = _ChipRunCancelledBeforeLaunch("native peer cancellation")
    if fault == "after-begin":

        def cancel_at_activation(run):
            run.error = cancellation
            cw._finish(run)
            raise cancellation

        monkeypatch.setattr(_FakeChipRun, "activate", cancel_at_activation)
    else:
        cw.prepare_errors[(0, 11)] = cancellation
    if fault == "rollback":
        monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", property(lambda _run: True))
    if fault == "discard":
        cw.control_ccu_run_set.side_effect = RuntimeError("discard failed")

    _start_ccu_preparation(harness, "ordered" if fault == "mapping" else "direct")
    message = _check_ccu_recovery(harness, 0, terminals)
    assert "native peer cancellation" in message
    if fault in ("mapping", "discard"):
        assert f"{fault} failed" in message.split("native peer cancellation", 1)[1]
    operations = [call.args[-1] for call in cw.control_ccu_run_set.call_args_list]
    assert operations == {"rollback": [], "discard": [7], "mapping": [7], "after-begin": [1]}[fault]


def test_ccu_mailbox_keeps_both_native_error_codes(ccu_run_frames, monkeypatch):
    harness = ccu_run_frames
    error = worker_mod.RunPreparationRefused(
        "prepare_native_run failed with code -1000 (run_id=6 slot=1 generation=11 dispatch_id=2)"
    )
    harness.cw.control_ccu_run_set.side_effect = RuntimeError("CCU run-set control failed: -6")
    terminals = _cancel_after_retry(harness, monkeypatch, "stale", error)
    message = _check_ccu_recovery(harness, 1, terminals)
    assert "stale activation identity" in message
    assert "-1000" in message
    assert "CCU run-set control failed: -6" in message.split("-1000", 1)[1]


def test_ccu_run_waits_for_native_preparation(ccu_run_frames, monkeypatch):
    harness = ccu_run_frames
    cw = harness.cw
    waiting = threading.Event()
    release = threading.Event()
    launch_front = cw._launch_front

    def held_prepare():
        if cw._runs and not release.is_set():
            run = cw._runs[0]
            if run.activated or getattr(run, "prepare_at_front", False):
                waiting.set()
            return
        launch_front()

    monkeypatch.setattr(cw, "_launch_front", held_prepare)
    cw.control_ccu_run_set.side_effect = lambda _comm, _run, op: cw.events.append(("ccu", op)) or 0
    harness.publish(0, 1)
    harness.start()
    try:
        assert waiting.wait(5)
        assert not cw.launched[0].is_set()
        cw.control_ccu_run_set.assert_not_called()
    finally:
        release.set()
    assert cw.launched[0].wait(5)
    cw.completed[0].set()
    harness.wait_state(0, worker_mod._TASK_DONE)
    phases = [event[0] for event in cw.events if event[0] in ("prepare", "launch_enter") or event == ("ccu", 1)]
    assert phases == ["prepare", "ccu", "launch_enter"]


def test_ccu_cancel_during_prepare_discards_without_launch(ccu_run_frames, monkeypatch):
    harness = ccu_run_frames
    cw = harness.cw
    prepare = cw._prepare

    def cancel_peer(run):
        prepare(run)
        _mailbox_store_i32(run.peer_cancel_address, 1)

    monkeypatch.setattr(cw, "_prepare", cancel_peer)
    harness.publish(0, 1)
    cw.completed[0].set()
    harness.start()
    harness.wait_state(0, worker_mod._TASK_FAILED)
    assert cw.prepared[0].is_set()
    assert cw.finalized[0].is_set()
    assert not cw.launched[0].is_set()
    assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == [7]


@pytest.mark.parametrize("with_successor", [False, True], ids=["poisoned", "pending-successor"])
def test_ccu_late_failure_fences_before_handback(ccu_run_frames, monkeypatch, with_successor):
    harness = ccu_run_frames
    cw = harness.cw
    # Physical END retires the local missions before the strong observer reports the error.
    monkeypatch.setattr(_FakeChipRun, "execution_ended", property(lambda run: run.terminal))
    fenced_at_failure = []
    store = worker_mod._mailbox_store_i32

    def observe_terminal(address, value):
        if address == harness.state_addr(0) and value == worker_mod._TASK_FAILED:
            fenced_at_failure.append(cw.admission_stopped)
        store(address, value)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe_terminal)
    retained_at_reclaim = []
    if with_successor:
        from simpler.ccu import ChipCcuRunSet

        # The successor replaces the loop's local reference to the failed run.
        # Track its finished binding without keeping it alive in the test.
        finished_bindings = []
        finish = ChipCcuRunSet.finish

        def track_finish(binding):
            finished_bindings.append(weakref.ref(binding))
            return finish(binding)

        def reclaim():
            retained_at_reclaim.extend(ref() is not None for ref in finished_bindings)

        monkeypatch.setattr(ChipCcuRunSet, "finish", track_finish)
        cw.reclaim_stopped_ccu_owners = reclaim

        # Report the error without poisoning the lane. No successor may even request CCU launch.
        observe = _FakeChipRun._raise_if_failed

        def late_failure(run):
            if run.submission.slot_id == 0:
                raise RuntimeError("late CCU execution error")
            observe(run)

        monkeypatch.setattr(_FakeChipRun, "_raise_if_failed", late_failure)
    else:
        cw.finalize_errors[(0, 11)] = RuntimeError("native execution failed")

    harness.publish(0, 1)
    if with_successor:
        harness.publish(1, 2)
    harness.start()
    assert cw.launched[0].wait(5)
    if with_successor:
        harness.wait_state(1, worker_mod._FRAME_STAGED)
    cw.completed[0].set()
    harness.wait_state(0, worker_mod._TASK_FAILED)
    assert fenced_at_failure == [True]
    if with_successor:
        harness.wait_state(1, worker_mod._TASK_FAILED)
        assert not cw.launched[1].is_set()
        _mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
        harness.stop()
        assert retained_at_reclaim == [True]
    operations = [call.args[-1] for call in cw.control_ccu_run_set.call_args_list]
    assert operations.count(1) == 1


def test_ccu_execution_failure_defers_abort_until_peer_confirms_producers_stopped(ccu_run_frames):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    harness = ccu_run_frames
    cw = harness.cw
    cw.finalize_errors[(0, 11)] = RuntimeError("native execution failed")
    harness.publish(0, 1)
    harness.start()
    assert cw.launched[0].wait(5)
    cw.completed[0].set()
    harness.wait_state(0, worker_mod._TASK_FAILED)

    local_producers_stopped = threading.Event()
    release_peer = threading.Event()

    def terminal(phase):
        if phase == worker_mod._CCU_STOP_MISSIONS:
            cw.control_ccu_run_set(0, 42, 4)

    cw.control_ccu_terminal = terminal

    def control(_kind, rank, _command, payload, _timeout):
        phase = worker_mod._CCU_DOMAIN_REQUEST.unpack(payload)[2]
        if rank == 0:
            harness.publish_ccu_control(payload)
            harness.wait_control_state(worker_mod._CONTROL_DONE)
            assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0
            _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
            if phase == worker_mod._CCU_CONFIRM_PRODUCERS_STOPPED:
                local_producers_stopped.set()
        elif phase == worker_mod._CCU_CONFIRM_PRODUCERS_STOPPED:
            assert release_peer.wait(5)
        return payload

    parent = Worker.__new__(Worker)
    parent._worker = SimpleNamespace(control_payload=control)
    parent._config = {"device_ids": [0, 1]}
    parent._chip_shms = [harness.shm, SimpleNamespace(buf=bytearray(worker_mod.MAILBOX_FRAME_SIZE))]
    cw.reclaim_stopped_ccu_owners = Mock()
    parent._py_control_timeout_s = 5
    parent._cleanup_journal = worker_mod.CleanupJournal()
    parent._ccu_terminal_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=1) as pool:
        parent._ccu_terminal_error = None
        cleanup = pool.submit(parent._stop_run_ccu_domains, SimpleNamespace(ccu_domains={8: object()}), RuntimeError())
        try:
            assert local_producers_stopped.wait(5)
            assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == [1]
        finally:
            release_peer.set()
        cleanup.result(timeout=5)
    assert [call.args[-1] for call in cw.control_ccu_run_set.call_args_list] == [1, 4]


def test_ccu_terminal_preflight_reaches_unactivated_successor_and_preserves_its_carrier():
    harness = _TwoFrameLoopHarness()
    phases = []

    def reclaim():
        phases.append("reclaim")
        if phases.count("reclaim") == 1:
            raise RuntimeError("owner cleanup failed")

    harness.cw.reclaim_stopped_ccu_owners = reclaim
    harness.cw.control_ccu_terminal = phases.append
    try:
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert not harness.cw.launched[0].is_set()
        for phase in (11, 12):
            payload = worker_mod._CCU_DOMAIN_REQUEST.pack(0, 0, phase, bytes(32), 0)
            harness.publish_ccu_control(payload)
            harness.wait_control_state(worker_mod._CONTROL_DONE)
            assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0
            assert not harness.cw.finalized[0].is_set()
            _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
        assert phases == [11, 12]
        harness.wait_state(0, worker_mod._TASK_FAILED)
        assert harness.thread.is_alive()
        _mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
        harness.publish_unregister()
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] != 0
        assert harness.cw.unregister_calls == []
        assert harness.buf[worker_mod._OFF_CCU_PEERS_STOPPED] == 1
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
        harness.publish_unregister()
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0
        assert phases == [11, 12, "reclaim", "reclaim"]
        assert harness.buf[worker_mod._OFF_CCU_PEERS_STOPPED] == 0
    finally:
        harness.close()


@pytest.mark.parametrize("invalid", ["header", "missing_context", "extra_context", "unknown_callable"])
def test_two_frame_ccu_invalid_association_returns_control_error(ccu_control_loop, invalid):
    harness = ccu_control_loop
    digest = b"x" * 32 if invalid == "unknown_callable" else harness.digest
    payload = worker_mod._CCU_DOMAIN_REQUEST.pack(9, 0, 6, digest, 0)
    if invalid == "header":
        payload = payload[:8]
    elif invalid == "extra_context":
        payload += struct.pack("<QQ", 100, 100)
    elif invalid == "unknown_callable":
        payload += struct.pack("<Q", 100)
    harness.publish_ccu_control(payload)
    harness.wait_control_state(worker_mod._CONTROL_DONE)
    assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] != 0
    assert not harness.cw.completed[0].is_set()
    assert harness.cw.ccu_controls == []
    assert harness.thread.is_alive()
    _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
    harness.cw.completed[0].set()
    harness.wait_state(0, worker_mod._TASK_DONE)


def test_two_frame_defers_unregister_until_active_native_run_finalizes():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish_unregister()
        harness.assert_control_stays_pending()
        assert harness.cw.unregister_calls == []
        assert harness.identity_table == {harness.digest: 7}

        harness.cw.completed[0].set()
        assert harness.cw.finalized[0].wait(5.0)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert harness.cw.unregister_calls == [7]
        assert harness.identity_table == {}
        assert harness.registry == {}
        assert harness.prepared == set()
    finally:
        harness.close()


def test_two_frame_defers_register_until_active_native_run_finalizes():
    harness = _TwoFrameLoopHarness()
    callable_obj = _unique_chip_callable(23)
    digest = _chip_digest(callable_obj, platform="a2a3")
    payload_shm = _chip_payload_shm(callable_obj)
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish_register(callable_obj, payload_shm, digest)
        harness.assert_control_stays_pending()
        assert harness.cw.register_calls == []
        assert digest not in harness.identity_table

        harness.cw.completed[0].set()
        assert harness.cw.finalized[0].wait(5.0)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert len(harness.cw.register_calls) == 1
        cid = harness.identity_table[digest]
        assert harness.cw.register_calls[0][0] == cid
        assert cid in harness.registry
        assert cid in harness.prepared
    finally:
        harness.close()
        payload_shm.close()
        payload_shm.unlink()


def test_two_frame_defers_register_until_backend_prepared_frame_finalizes():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    callable_obj = _unique_chip_callable(29)
    digest = _chip_digest(callable_obj, platform="a2a3", runtime="host_build_graph")
    payload_shm = _chip_payload_shm(callable_obj)
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.cw.prepared[1].is_set()

        harness.publish_register(callable_obj, payload_shm, digest)
        harness.assert_control_stays_pending()
        assert harness.cw.register_calls == []

        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.cw.completed[0].set()
        assert harness.cw.launched[1].wait(5.0)
        harness.assert_control_stays_pending()
        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert len(harness.cw.register_calls) == 1
    finally:
        harness.close()
        payload_shm.close()
        payload_shm.unlink()


def test_two_frame_defers_final_unregister_while_matching_frame_is_staged():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1, state=worker_mod._PREPARE_READY)
        harness.start()
        harness.wait_state(0, worker_mod._FRAME_STAGED)

        harness.publish_unregister()
        harness.assert_control_stays_pending()
        assert harness.cw.unregister_calls == []

        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        assert harness.cw.launched[0].wait(5.0)
        harness.assert_control_stays_pending()
        assert harness.cw.unregister_calls == []

        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        assert harness.cw.unregister_calls == [7]
        assert harness.identity_table == {}
        assert harness.registry == {}
        assert harness.prepared == set()
    finally:
        harness.close()


def test_two_frame_native_unregister_failure_preserves_local_identity_state():
    harness = _TwoFrameLoopHarness()
    original_callable = harness.registry[7]
    harness.cw.unregister_error = RuntimeError("native unregister failed")
    try:
        harness.publish_unregister()
        harness.start()
        harness.wait_control_state(worker_mod._CONTROL_DONE)

        assert harness.cw.unregister_calls == [7]
        assert harness.identity_table == {harness.digest: 7}
        assert harness.identity_refs == {harness.digest: 1}
        assert harness.registry == {7: original_callable}
        assert harness.prepared == {7}
        assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 1
        error = bytes(
            harness.buf[
                worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + worker_mod.MAILBOX_ERROR_MSG_SIZE
            ]
        ).split(b"\x00", 1)[0]
        assert b"native unregister failed" in error
    finally:
        harness.close()


def test_two_frame_shutdown_finalizes_active_and_fails_staged_without_launch():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2)
        harness.wait_state(1, worker_mod._FRAME_STAGED)

        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._SHUTDOWN)
        harness.thread.join(5.0)
        assert not harness.thread.is_alive()
        assert harness.cw.finalized[0].is_set()
        assert not harness.cw.prepared[1].is_set()
        assert _mailbox_load_i32(harness.state_addr(1)) == worker_mod._TASK_FAILED
    finally:
        harness.close()


def test_two_frame_shutdown_finalizes_backend_prepared_successor_once():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.cw.prepared[1].is_set()

        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._SHUTDOWN)
        harness.thread.join(5.0)
        assert not harness.thread.is_alive()
        assert _mailbox_load_i32(harness.state_addr(1)) == worker_mod._TASK_FAILED
        assert not harness.cw.launched[1].is_set()
        assert sum(event == ("finalize", 0) for event in harness.cw.events) == 1
        assert sum(event == ("finalize", 1) for event in harness.cw.events) == 1
    finally:
        harness.close()


def test_two_frame_stale_activation_finalizes_backend_prepared_successor_once():
    harness = _TwoFrameLoopHarness(
        supports_concurrent_native_prepare=True,
        chip_runtime="host_build_graph",
    )
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert harness.cw.prepared[1].is_set()

        # Identity is the entry's, so a stale activation is forged there: the child rechecks the
        # entry it staged under before it activates, and the frame no longer exists to it.
        entry_offset = harness._entry_offset(1)
        struct.pack_into("=Q", harness.buf, entry_offset + worker_mod._OFF_ENTRY_DISPATCH_ID, 99)
        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.wait_state(1, worker_mod._TASK_FAILED)
        assert not harness.cw.launched[1].is_set()
        assert sum(event == ("finalize", 1) for event in harness.cw.events) == 1

        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        assert sum(event == ("finalize", 1) for event in harness.cw.events) == 1
    finally:
        harness.close()


def test_two_frame_reuses_completed_frame_for_next_staged_successor():
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)

        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0

        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.wait_state(1, worker_mod._TASK_LAUNCHED)
        assert _mailbox_load_i32(harness.accepted_addr(1)) == worker_mod._TASK_ACCEPTED

        harness.cw.completed[0].clear()
        harness.publish(0, 3, state=worker_mod._PREPARE_READY, generation=12)
        harness.wait_state(0, worker_mod._FRAME_STAGED)
        assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
        lifecycle_before_c_activation = [
            event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}
        ]
        assert lifecycle_before_c_activation == [
            ("prepare", 0),
            ("launch", 0),
            ("finalize", 0),
            ("prepare", 1),
            ("launch", 1),
        ]

        harness.cw.completed[1].set()
        harness.wait_state(1, worker_mod._TASK_DONE)
        _mailbox_store_i32(harness.state_addr(0), worker_mod._ACTIVATE)
        harness.wait_state(0, worker_mod._TASK_LAUNCHED)
        assert _mailbox_load_i32(harness.accepted_addr(0)) == worker_mod._TASK_ACCEPTED
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)

        lifecycle = [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}]
        assert lifecycle == [
            ("prepare", 0),
            ("launch", 0),
            ("finalize", 0),
            ("prepare", 1),
            ("launch", 1),
            ("finalize", 1),
            ("prepare", 0),
            ("launch", 0),
            ("finalize", 0),
        ]
    finally:
        harness.close()


def test_two_frame_launch_failure_does_not_accept_and_finalizes_once():
    harness = _TwoFrameLoopHarness()
    try:
        harness.cw.launch_errors[(0, 11)] = RuntimeError("launch failed")
        harness.publish(0, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_FAILED)

        assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
        lifecycle = [event[:2] for event in harness.cw.events if event[0] in {"prepare", "launch", "finalize"}]
        assert lifecycle == [("prepare", 0), ("finalize", 0)]
        assert harness.cw.finalized[0].is_set()
        assert sum(event == ("finalize", 0) for event in harness.cw.events) == 1
    finally:
        harness.close()


def test_two_frame_launch_cleanup_failure_terminalizes_staged_successor():
    harness = _TwoFrameLoopHarness()
    try:
        harness.cw.launch_errors[(0, 11)] = RuntimeError("launch failed")
        harness.cw.finalize_errors[(0, 11)] = RuntimeError("launch cleanup failed")
        harness.publish(0, 1)
        harness.publish(1, 2)
        harness.start()

        harness.wait_state(0, worker_mod._TASK_FAILED)
        harness.wait_state(1, worker_mod._TASK_FAILED)
        harness.thread.join(5.0)
        assert not harness.thread.is_alive()
        assert not harness.cw.prepared[1].is_set()
        assert not harness.cw.launched[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0
    finally:
        harness.close()


@pytest.fixture(params=[0, 4096], ids=["exact", "page-rounded"])
def control_payload_padding(request):
    """SharedMemory capacity can exceed the protocol payload length."""
    return request.param


@pytest.mark.parametrize("operation", [1, 3, 4, 5, 6, 7, 11, 12, 13])
def test_poisoned_chip_accepts_only_ccu_cleanup_controls(monkeypatch, operation, control_payload_padding):
    from unittest.mock import Mock

    monkeypatch.setattr(worker_mod, "_require_base_communicator", lambda _handle: 17)
    monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", False, raising=False)
    harness = _TwoFrameLoopHarness(chip_platform="a5", chip_runtime="tensormap_and_ringbuffer")
    harness.cw._validate_execution_context = Mock()
    harness.cw.control_ccu_run = Mock(return_value=0)
    harness.cw.control_ccu_terminal = Mock()
    harness.cw.finalize_errors[(0, 11)] = RuntimeError("native execution failed")
    payload = worker_mod._CCU_DOMAIN_REQUEST.pack(8, 2, operation, bytes(32), 0)
    staged = SharedMemory(create=True, size=len(payload) + control_payload_padding)
    memory = staged.buf
    assert memory is not None
    tail = bytes([0xA5]) * (len(memory) - len(payload))
    memory[len(payload) :] = tail
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_FAILED)
        memory[: len(payload)] = payload
        struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_CCU_DOMAIN)
        struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, len(payload))
        start = worker_mod._OFF_ARGS
        harness.buf[start : start + worker_mod._CTRL_SHM_NAME_BYTES] = staged.name.encode().ljust(
            worker_mod._CTRL_SHM_NAME_BYTES, b"\0"
        )
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
        harness.wait_control_state(worker_mod._CONTROL_DONE)
        code = struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0]
        if operation in (3, 4, 7):
            assert code == 0
            harness.cw.control_ccu_run.assert_called_once_with(17, 8, operation, 2)
        elif operation in (11, 12):
            assert code == 0
            harness.cw.control_ccu_terminal.assert_called_once_with(operation)
        else:
            assert code != 0
            harness.cw.control_ccu_run.assert_not_called()
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
    finally:
        harness.close()
        tail_preserved = bytes(memory[len(payload) :]) == tail
        memory.release()
        staged.close()
        staged.unlink()
        assert tail_preserved


@pytest.mark.parametrize("transfer", ["NONE", "H2D"])
def test_poisoned_chip_acknowledges_retired_host_uses(monkeypatch, transfer, control_payload_padding):
    from unittest.mock import Mock

    from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id
    from simpler.host_ddr_l3 import _Action, _encode
    from simpler.task_interface import ArgDirection, TensorTransfer

    owner = mint_owner_instance_id()
    table = create_host_shared_buffer(128, owner, 1)
    args = TaskArgs()
    args.add_tensor(table.tensor((4,), DataType.INT32), transfer=getattr(TensorTransfer, transfer))
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_args: args)
    # The native use retired safely, but the execution failure poisons admission.
    monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", False, raising=False)
    harness = _TwoFrameLoopHarness(chip_platform="a5", chip_runtime="tensormap_and_ringbuffer", owner_instance_id=owner)
    harness.registry[7] = ChipCallable.build(
        signature=[ArgDirection.IN], func_name="entry", binary=b"host", children=[]
    )
    harness.cw._validate_execution_context = Mock()
    harness.cw._quiesce_host_uses = Mock(return_value=False)
    harness.cw._map_host_ddr = Mock()
    harness.cw._unmap_host_ddr = Mock()
    harness.cw.finalize_errors[(0, 11)] = RuntimeError("execution failed after native retirement")

    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_FAILED)
        for action in (_Action.RECOVER, _Action.QUIESCE, _Action.RELEASE, _Action.FINALIZE_RECOVERY):
            payload = _encode(action, 0, 1, table.to_descriptor())
            staged = SharedMemory(create=True, size=len(payload) + control_payload_padding)
            memory = staged.buf
            assert memory is not None
            tail = bytes([0xA5]) * (len(memory) - len(payload))
            memory[len(payload) :] = tail
            try:
                memory[: len(payload)] = payload
                struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_HOST_DDR)
                struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, len(payload))
                start = worker_mod._OFF_ARGS
                harness.buf[start : start + worker_mod._CTRL_SHM_NAME_BYTES] = staged.name.encode().ljust(
                    worker_mod._CTRL_SHM_NAME_BYTES, b"\0"
                )
                _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
                harness.wait_control_state(worker_mod._CONTROL_DONE)
                assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0, bytes(
                    harness.buf[worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + 256]
                ).split(b"\0")[0]
                assert bytes(memory[: len(payload)]) == payload
                _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
            finally:
                tail_preserved = bytes(memory[len(payload) :]) == tail
                memory.release()
                staged.close()
                staged.unlink()
                assert tail_preserved
        harness.cw._quiesce_host_uses.assert_called_once()
        harness.cw._map_host_ddr.assert_not_called()
        harness.cw._unmap_host_ddr.assert_not_called()
        assert harness.thread.is_alive()
    finally:
        harness.close()
        table.close()


def test_poisoned_chip_keeps_host_cleanup_endpoint_until_parent_shutdown(monkeypatch, control_payload_padding):  # noqa: PLR0915 -- one recovery protocol from poisoned dispatch through acknowledged cleanup and shutdown
    from unittest.mock import Mock

    from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id
    from simpler.host_ddr_l3 import ChildHostMappings, _Action, _encode
    from simpler.task_interface import ArgDirection, TensorTransfer

    owner = mint_owner_instance_id()
    table = create_host_shared_buffer(128, owner, 1)
    args = TaskArgs()
    args.add_tensor(table.tensor((4,), DataType.INT32), transfer=TensorTransfer.MAP)
    mappings = []

    class ObservedMappings(ChildHostMappings):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            mappings.append(self)

    monkeypatch.setattr(worker_mod, "ChildHostMappings", ObservedMappings)
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_args: args)
    monkeypatch.setattr(
        _FakeChipRun, "_owner_recovery_required", property(lambda run: run.lane_poisoned), raising=False
    )
    harness = _TwoFrameLoopHarness(chip_platform="a5", chip_runtime="tensormap_and_ringbuffer", owner_instance_id=owner)
    harness.registry[7] = ChipCallable.build(
        signature=[ArgDirection.IN], func_name="entry", binary=b"host", children=[]
    )
    harness.cw._validate_execution_context = Mock()
    harness.cw._host_ddr_mapping_supported = True
    harness.cw._map_host_ddr = Mock(return_value=0x400000)
    harness.cw._quiesce_host_uses = Mock(side_effect=[RuntimeError("last use unknown"), True])
    harness.cw._unmap_host_ddr = Mock()
    harness.cw.finalize = Mock()
    harness.cw.free = Mock(side_effect=RuntimeError("device allocation still borrowed"))
    harness.cw.finalize_errors[(0, 11)] = RuntimeError("native cleanup unknown")
    terminal = [threading.Event(), threading.Event()]
    control_done = threading.Event()
    store_i32 = worker_mod._mailbox_store_i32

    def observed_store(address, value):
        store_i32(address, value)
        for index, event in enumerate(terminal):
            if address == harness.state_addr(index) and value == worker_mod._TASK_FAILED:
                event.set()
        if address == harness.mailbox_addr + _OFF_STATE and value == worker_mod._CONTROL_DONE:
            control_done.set()

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observed_store)

    def control(action):
        payload = _encode(action, 0, 1, table.to_descriptor())
        staged = SharedMemory(create=True, size=len(payload) + control_payload_padding)
        memory = staged.buf
        assert memory is not None
        tail = bytes([0xA5]) * (len(memory) - len(payload))
        memory[len(payload) :] = tail
        try:
            memory[: len(payload)] = payload
            name = staged.name.encode()
            struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_HOST_DDR)
            struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, len(payload))
            start = worker_mod._OFF_ARGS
            harness.buf[start : start + worker_mod._CTRL_SHM_NAME_BYTES] = name.ljust(
                worker_mod._CTRL_SHM_NAME_BYTES, b"\0"
            )
            control_done.clear()
            _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
            assert control_done.wait(5.0), "poisoned child stopped serving cleanup"
            code = struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0]
            if code == 0:
                assert bytes(memory[: len(payload)]) == payload
            _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
            return code
        finally:
            tail_preserved = bytes(memory[len(payload) :]) == tail
            memory.release()
            staged.close()
            staged.unlink()
            assert tail_preserved

    def free_device_buffer():
        struct.pack_into("Q", harness.buf, worker_mod._OFF_CALLABLE, worker_mod._CTRL_FREE)
        struct.pack_into("Q", harness.buf, worker_mod._CTRL_OFF_ARG0, 0x800000)
        control_done.clear()
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._CONTROL_REQUEST)
        assert control_done.wait(5.0)
        code = struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0]
        _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
        return code

    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.cw.completed[0].set()
        assert terminal[0].wait(5.0)
        assert harness.error_code(0) == worker_mod.MAILBOX_ERROR_EXECUTION_UNCONFIRMED
        assert mappings[0]._uses
        assert control(_Action.RECOVER) != 0
        assert mappings[0]._uses
        harness.cw._unmap_host_ddr.assert_not_called()
        assert control(_Action.RECOVER) == 0, bytes(
            harness.buf[worker_mod.MAILBOX_OFF_ERROR_MSG : worker_mod.MAILBOX_OFF_ERROR_MSG + 256]
        ).split(b"\0")[0]
        assert not mappings[0]._uses
        assert free_device_buffer() != 0
        harness.cw.free.assert_called_once_with(0x800000)
        harness.cw.finalize.assert_not_called()
        assert control(_Action.QUIESCE) == 0
        assert control(_Action.RELEASE) == 0
        harness.cw._unmap_host_ddr.assert_called_once()
        assert not mappings[0].pending_cleanup
        assert control(_Action.FINALIZE_RECOVERY) == 0
        assert control(_Action.FINALIZE_RECOVERY) == 0
        harness.cw.finalize.assert_called_once()
        assert mappings[0].native_finalized
        assert free_device_buffer() == 0
        harness.cw.free.assert_called_once_with(0x800000)

        # A successful release does not retire the endpoint: the parent still
        # owns transport shutdown, and later task publications must be refused.
        harness.publish(1, 2)
        assert terminal[1].wait(5.0)
        assert harness.error_code(1) == 1
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0
        assert (
            _mailbox_load_u64(
                harness.mailbox_addr + harness._entry_offset(1) + worker_mod._OFF_ENTRY_FRAME_CONSUMED_GENERATION
            )
            == harness._frame_generation
        )
        assert not harness.cw.prepared[1].is_set()
        assert not harness.cw.launched[1].is_set()
        assert harness.thread.is_alive()
        harness.stop()
    finally:
        harness.close()
        # Keep a failed regression from leaving real shared-memory imports.
        for child in mappings:
            child._uses.clear()
            child.handle(_encode(_Action.QUIESCE, 0, 1, table.to_descriptor()))
            child.handle(_encode(_Action.RELEASE, 0, 1, table.to_descriptor()))
        table.close()


@pytest.mark.parametrize("failure_point", ["poll", "finalize"])
def test_two_frame_native_progress_failure_terminalizes_staged_successor(failure_point):
    harness = _TwoFrameLoopHarness()
    try:
        harness.publish(0, 1)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2)
        harness.wait_state(1, worker_mod._FRAME_STAGED)

        if failure_point == "poll":
            harness.cw.poll_errors[(0, 11)] = RuntimeError("poll failed")
        else:
            harness.cw.finalize_errors[(0, 11)] = RuntimeError("finalize failed")
            harness.cw.completed[0].set()

        harness.wait_state(0, worker_mod._TASK_FAILED)
        harness.wait_state(1, worker_mod._TASK_FAILED)
        harness.thread.join(5.0)
        assert not harness.thread.is_alive()
        assert not harness.cw.prepared[1].is_set()
        assert not harness.cw.launched[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0
    finally:
        harness.close()


def _chip_digest(callable_obj: ChipCallable, *, platform: str = "", runtime: str = "") -> bytes:
    descriptor = build_chip_callable_descriptor(target=callable_obj, platform=platform, runtime=runtime)
    return hashid_to_digest(compute_callable_hashid(descriptor))


def _py_payload_digest(payload: bytes) -> bytes:
    return hashid_to_digest(compute_callable_hashid(build_python_serialized_descriptor(payload)))


def _unique_py_callable(index: int):
    def fn(args, _index=index):
        return _index

    return fn


def _unique_chip_callable(index: int):
    return ChipCallable.build(signature=[], func_name=f"x{index}", binary=bytes([index & 0xFF]), children=[])


# ---------------------------------------------------------------------------
# Test: lifecycle (init / close without submitting any tasks)
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_init_close_no_workers(self):
        hw = Worker(WorkerSpec(3))
        hw.init()
        hw.close()

    def test_init_close_with_sub_workers(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))
        hw.init()
        hw.close()

    def test_close_reaps_children_before_reporting_run_retirement_error(self, monkeypatch):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]), transport="mailbox")
        failure = worker_mod._RunRetirementError("run retirement failed")
        native_close = _Worker.close

        def close_and_report(native):
            native_close(native)
            raise failure

        hw.init()
        try:
            pids = tuple(hw._sub_pids)
            assert len(pids) == 2
            with monkeypatch.context() as scoped:
                scoped.setattr(_Worker, "close", close_and_report)
                with pytest.raises(worker_mod._RunRetirementError) as caught:
                    hw.close()

            assert caught.value is failure
            assert hw._worker is None and hw._orch is None
            for pid in pids:
                with pytest.raises(ChildProcessError):
                    worker_mod.os.waitpid(pid, worker_mod.os.WNOHANG)
            assert hw._close_framework() is failure
        finally:
            if hw._worker is not None:
                hw.close()

    def test_context_manager(self):
        with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")])) as hw:
            hw.register(lambda args: None, kind="sub")
        # close() called by __exit__, no exception

    def test_l2_rejects_python_callable(self):
        hw = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        with pytest.raises(TypeError, match="L2 Workers require a ChipCallable"):
            hw.register(lambda args: None, kind="chip")

    def test_close_releases_registered_callables(self):
        # close() must drop every Worker-held reference to registered callables.
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw.init()
        handle = hw.register(lambda args: None, kind="sub")
        assert _slot_for(hw, handle) in hw._callable_registry
        assert hw._identity_registry and hw._live_handles
        hw.close()
        assert hw._callable_registry == {}
        assert hw._identity_registry == {}
        assert hw._live_handles == {}

    def test_init_publishes_pending_registrations_once_per_target_pool(self, monkeypatch):
        install_fake_chip(monkeypatch)
        calls = []
        send = worker_mod._Worker.broadcast_control_all

        def record(native, pool, command, payload, digest, **kwargs):
            calls.append((pool, command, digest, kwargs["workers"]))
            return send(native, pool, command, payload, digest, **kwargs)

        monkeypatch.setattr(worker_mod._Worker, "broadcast_control_all", record)
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")])
        with Worker(spec, transport="mailbox", platform="a2a3sim") as hw:
            py_target = _unique_py_callable(1)
            chip_target = _unique_chip_callable(2)
            py_handle = hw.register(py_target, kind="sub")
            py_duplicate = hw.register(py_target, kind="sub")
            chip_handle = hw.register(chip_target)
            chip_duplicate = hw.register(chip_target)
            assert py_duplicate.digest == py_handle.digest
            assert chip_duplicate.digest == chip_handle.digest
            assert not calls

            hw.init()
            # The mailbox assigns slots to chip endpoints before SubWorkers.
            assert calls == [
                (WorkerType.SUB, _CTRL_PY_REGISTER, py_handle.digest, [1]),
                (WorkerType.NEXT_LEVEL, worker_mod._CTRL_REGISTER, chip_handle.digest, [0]),
            ]
            hw.unregister(py_duplicate)
            hw.unregister(chip_duplicate)
            assert len(calls) == 2
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(py_handle), kind="orch"))
            hw.unregister(py_handle)
            hw.unregister(chip_handle)
            assert calls[2:] == [
                (WorkerType.SUB, worker_mod._CTRL_PY_UNREGISTER, py_handle.digest, [1]),
                (WorkerType.NEXT_LEVEL, worker_mod._CTRL_UNREGISTER, chip_handle.digest, [0]),
            ]

    def test_prepare_python_fn_after_start_no_python_children_raises(self):
        with Worker(WorkerSpec(3)) as hw:
            hw.init()
            hw.run(hw.register(lambda orch, args, cfg: None, kind="orch"))
            with pytest.raises(ValueError, match="no matching sub targets"):
                hw.register(lambda args: None, kind="sub")

    @pytest.mark.parametrize("unregister", [False, True])
    def test_registration_waits_for_initialization(self, unregister, monkeypatch):
        spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        with Worker(spec) as hw:
            hw.init()
            handle = hw.register(lambda args: None, kind="sub") if unregister else None
            waiting = threading.Event()
            original_wait = hw._hierarchical_start_cv.wait

            def observe_wait(timeout=None):
                waiting.set()
                return original_wait(timeout)

            monkeypatch.setattr(hw._hierarchical_start_cv, "wait", observe_wait)
            with ThreadPoolExecutor(max_workers=1) as executor:
                with hw._hierarchical_start_cv:
                    hw._lifecycle = worker_mod._Lifecycle.INITIALIZING
                try:
                    if unregister:
                        action = executor.submit(hw.unregister, handle)
                    else:
                        action = executor.submit(hw.register, lambda args: None, kind="sub")
                    assert waiting.wait(2)
                    assert not action.done()
                    assert len(hw._identity_registry) == int(unregister)
                finally:
                    with hw._hierarchical_start_cv:
                        hw._lifecycle = worker_mod._Lifecycle.READY
                        hw._hierarchical_start_cv.notify_all()
                action.result(timeout=2)
                assert len(hw._identity_registry) == int(not unregister)

    @requires_sim_binaries
    def test_prepare_chip_callable_after_init_succeeds(self, monkeypatch):
        # A post-init ChipCallable travels the whole dynamic-prepare path —
        # registry lock, cid allocation, broadcast, chip-child CTRL_REGISTER,
        # native register — and returns a handle bound to a live slot. The
        # chipless counterpart is the opposite claim and lives with the rest of
        # the eligibility rule, in
        # test_startup_readiness.py::TestEligibleTargetPrecheck.
        with fake_chip_l3(monkeypatch) as hw:
            handle = hw.register(chip_callable())
            assert isinstance(handle, CallableHandle)
            assert _slot_for(hw, handle) >= 0

    @requires_sim_binaries
    def test_prepare_chip_callable_surfaces_chip_child_register_failure_on_retry(self, monkeypatch):
        with fake_chip_l3(monkeypatch, register_error="injected chip register failure") as hw:
            target = chip_callable()
            for _ in range(2):
                with pytest.raises(RuntimeError, match="injected chip register failure") as exc:
                    hw.register(target)
                assert "injected chip register failure" in str(exc.value)
                assert hw._callable_registry == {}

    def test_l2_concurrent_callable_opt_out_propagates_native_failure(self, monkeypatch, tmp_path):
        from simpler_setup.runtime_builder import RuntimeBinaries, RuntimeBuilder  # noqa: PLC0415

        install_fake_chip(monkeypatch)
        binaries = RuntimeBinaries(host_path=tmp_path / "host.so", aicpu_path=None, aicore_path=tmp_path / "core.so")
        monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda _builder, _runtime: binaries)
        worker = Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph")
        native_entered = threading.Event()
        release_native = threading.Event()
        second_progress = threading.Event()
        target = chip_callable()
        try:
            worker.init()
            chip = worker._chip_worker
            assert chip is not None
            native_register = chip.register_callable
            transaction_lock = worker._callable_transaction_lock

            def register_native(cid, registered_target):
                if registered_target is target:
                    return native_register(cid, registered_target)
                native_entered.set()
                assert release_native.wait(10)
                raise RuntimeError("runtime does not support callable-level Calendar PGO opt-out")

            def observe_transaction_lock(digest):
                lock = transaction_lock(digest)
                if native_entered.is_set():
                    second_progress.set()
                return lock

            def register_again():
                try:
                    return worker.register(target, disable_pgo=True)
                finally:
                    second_progress.set()

            monkeypatch.setattr(chip, "register_callable", register_native)
            monkeypatch.setattr(worker, "_callable_transaction_lock", observe_transaction_lock)
            with ThreadPoolExecutor(max_workers=2) as executor:
                try:
                    first = executor.submit(worker.register, target, disable_pgo=True)
                    assert native_entered.wait(5)
                    second = executor.submit(register_again)
                    assert second_progress.wait(5)
                finally:
                    release_native.set()
                for attempt in (first, second):
                    with pytest.raises(RuntimeError, match="callable-level Calendar PGO opt-out"):
                        attempt.result(timeout=5)

            assert not worker._identity_registry
            assert not worker._callable_registry
            assert not worker._live_handles
            handle = worker.register(target)
            worker.unregister(handle)
        finally:
            worker.close()

    def test_unregister_rejects_raw_slot_id(self):
        # Public unregister is handle-based. Raw slot ids are internal and
        # should not be accepted as a compatibility alias.
        hw = Worker(WorkerSpec(3))
        hw.init()
        try:
            with pytest.raises(TypeError, match="CallableHandle returned by Worker.register"):
                hw.unregister(999)
        finally:
            hw.close()

    @requires_sim_binaries
    def test_unregister_chip_callable_after_init_succeeds(self, monkeypatch):
        # Register and unregister both broadcast to a live chip child, which
        # drops the digest from its identity table and releases the native
        # slot. Also verifies slot reuse — unregistering frees the slot and the
        # next register reuses the same slot via `_allocate_cid`
        # (smallest-unused-integer).
        with fake_chip_l3(monkeypatch) as hw:
            callable_obj = chip_callable()
            handle_a = hw.register(callable_obj)
            slot_a = _slot_for(hw, handle_a)
            assert slot_a in hw._callable_registry
            hw.unregister(handle_a)
            assert slot_a not in hw._callable_registry
            handle_b = hw.register(callable_obj)
            assert _slot_for(hw, handle_b) == slot_a, "smallest-unused-cid policy should reuse the freed slot"

    @pytest.mark.parametrize("kind", ["sub", "chip"])
    def test_registration_control_runs_without_registry_lock(self, kind):
        from unittest.mock import Mock

        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")])
        hw = Worker(spec, transport="mailbox")
        hw._lifecycle = worker_mod._Lifecycle.READY
        target = chip_callable() if kind == "chip" else _unique_py_callable(0)
        observed = []

        def record(pool, command, payload, digest, *, timeout_s, workers):
            assert not hw._registry_lock.locked()
            assert timeout_s == worker_mod._PY_CONTROL_TIMEOUT_S
            observed.append((workers, digest, payload is not None))
            return [_FakeControlResult(pool.name, workers[0])]

        hw._worker = Mock(broadcast_control_all=record)
        handle = hw.register(target, kind=kind)
        hw.unregister(handle)
        slots = [0] if kind == "chip" else [1]
        assert observed == [(slots, handle.digest, True), (slots, handle.digest, False)]

    def test_cloudpickle_payload_roundtrip_supported_callable_shapes(self):
        class AddValue:
            def __init__(self, value):
                self.value = value

            def __call__(self, arg):
                return arg + self.value

        scale = 3

        def nested(arg):
            return arg * scale

        cases = [
            (lambda arg: arg + 1, 4, 5),
            (nested, 4, 12),
            (AddValue(7), 4, 11),
        ]
        for target, arg, expected in cases:
            loaded = worker_mod._load_py_callable_from_payload(_pack_py_callable_payload(target))
            assert callable(loaded)
            assert loaded(arg) == expected

    @pytest.mark.parametrize("raise_on_cleanup", [False, True])
    def test_subworker_register_and_rollback_errors_report_declared_ids(self, raise_on_cleanup):
        from unittest.mock import Mock

        # SubWorker 15 comes first in the declaration and uses native slot 2.
        spec = WorkerSpec(
            3,
            children=[
                WorkerSpec(2, device_id=0),
                WorkerSpec(kind="sub", worker_id=15),
                WorkerSpec(kind="sub", worker_id=1),
            ],
        )
        hw = Worker(spec, transport="mailbox")
        hw._lifecycle = worker_mod._Lifecycle.READY
        rolled_back = []

        def send(pool, command, payload, digest, *, timeout_s, workers):
            slot = workers[0]
            if command == _CTRL_PY_REGISTER:
                return [_FakeControlResult("SUB", slot, slot == 2, "register failed")]
            rolled_back.append(slot)
            if slot == 2 and raise_on_cleanup:
                raise RuntimeError("rollback failed")
            return [_FakeControlResult("SUB", slot, slot != 2, "rollback failed")]

        hw._worker = Mock(broadcast_control_all=send)
        with pytest.raises(RuntimeError, match=r"SUB\[1\]: register failed") as exc:
            hw.register(lambda args: None, children=hw.topology.subworkers)
        assert sorted(rolled_back) == [1, 2]
        assert "sub 15:" in str(exc.value)
        assert "rollback failed" in str(exc.value)
        assert not hw._live_handles

    def test_pending_unregister_preserves_slot_and_fences_same_digest(self):
        from unittest.mock import Mock

        started = threading.Event()
        resume = threading.Event()
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw._lifecycle = worker_mod._Lifecycle.READY

        def send(pool, command, payload, digest, *, timeout_s, workers):
            if command == worker_mod._CTRL_PY_UNREGISTER:
                started.set()
                assert resume.wait(timeout=5)
            return [_FakeControlResult("SUB", 0)]

        hw._worker = Mock(broadcast_control_all=send)
        target = _unique_py_callable(1)
        handle = hw.register(target, kind="sub")
        slot = _slot_for(hw, handle)
        with ThreadPoolExecutor(max_workers=1) as executor:
            action = executor.submit(hw.unregister, handle)
            try:
                assert started.wait(2)
                other = hw.register(_unique_py_callable(2), kind="sub")
                assert _slot_for(hw, other) != slot
                with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
                    hw.register(target, kind="sub")
                with pytest.raises(KeyError, match="UNREGISTER_TOMBSTONE_ACTIVE"):
                    hw.unregister(handle)
            finally:
                resume.set()
            action.result(timeout=2)
        assert _slot_for(hw, hw.register(target, kind="sub")) == slot

    def test_register_python_sub_callable_after_start_succeeds(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            bootstrap_handle = hw.register(lambda args: None, kind="sub")
            hw.init()

            def bootstrap(orch, args, cfg):
                orch.submit_sub(bootstrap_handle)

            hw.run(hw.register(bootstrap, kind="orch"))
            counter_name = counter_shm.name

            def dynamic_sub(args):
                shm = SharedMemory(name=counter_name)
                try:
                    _increment_counter(shm.buf)
                finally:
                    shm.close()

            dynamic_handle = hw.register(dynamic_sub, kind="sub")

            def run_dynamic(orch, args, cfg):
                orch.submit_sub(dynamic_handle)

            hw.run(hw.register(run_dynamic, kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 1
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_post_start_python_register_waits_for_active_sub_mailbox(self):
        import time  # noqa: PLC0415

        control_shm = SharedMemory(create=True, size=8)
        counter_shm, counter_buf = _make_shared_counter()
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        run_errors: list[BaseException] = []
        register_errors: list[BaseException] = []
        dynamic_handles: list[CallableHandle] = []
        run_thread = None
        register_thread = None
        try:
            assert control_shm.buf is not None
            _set_flag(control_shm.buf, 0, 0)  # started
            _set_flag(control_shm.buf, 4, 0)  # release
            control_name = control_shm.name
            counter_name = counter_shm.name

            def blocking_sub(args):
                import time as child_time  # noqa: PLC0415

                shm = SharedMemory(name=control_name)
                try:
                    _set_flag(shm.buf, 0, 1)
                    while _get_flag(shm.buf, 4) == 0:
                        child_time.sleep(0.001)
                finally:
                    shm.close()

            blocking_handle = hw.register(blocking_sub, kind="sub")
            hw.init()

            def run_blocking():
                try:
                    hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(blocking_handle), kind="orch"))
                except BaseException as exc:  # noqa: BLE001
                    run_errors.append(exc)

            run_thread = threading.Thread(target=run_blocking)
            run_thread.start()

            deadline = time.monotonic() + 2.0
            while _get_flag(control_shm.buf, 0) == 0 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert _get_flag(control_shm.buf, 0) == 1

            def dynamic_sub(args):
                shm = SharedMemory(name=counter_name)
                try:
                    _increment_counter(shm.buf)
                finally:
                    shm.close()

            def do_register():
                try:
                    dynamic_handles.append(hw.register(dynamic_sub, kind="sub"))
                except BaseException as exc:  # noqa: BLE001
                    register_errors.append(exc)

            register_thread = threading.Thread(target=do_register)
            register_thread.start()
            sub_state_addr = _mailbox_addr(hw._sub_shms[0]) + _OFF_STATE
            _wait_for_observed_state(
                lambda: _mailbox_load_i32(sub_state_addr) == _CONTROL_REQUEST,
                "dynamic register never published its control request to the active sub mailbox",
            )
            assert register_thread.is_alive()

            _set_flag(control_shm.buf, 4, 1)
            run_thread.join(timeout=2.0)
            register_thread.join(timeout=2.0)

            assert not run_thread.is_alive()
            assert not register_thread.is_alive()
            assert run_errors == []
            assert register_errors == []
            assert len(dynamic_handles) == 1

            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(dynamic_handles[0]), kind="orch"))
            assert _read_counter(counter_buf) == 1
        finally:
            if control_shm.buf is not None:
                _set_flag(control_shm.buf, 4, 1)
            if run_thread is not None:
                run_thread.join(timeout=2.0)
            if register_thread is not None:
                register_thread.join(timeout=2.0)
            hw.close()
            control_shm.close()
            control_shm.unlink()
            counter_shm.close()
            counter_shm.unlink()

    def test_post_start_unregister_pre_start_python_callable_removes_child_entry(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            entry_point = hw.register(lambda orch, args, cfg: orch.submit_sub(handle), kind="orch")
            hw.run(entry_point)
            assert _read_counter(counter_buf) == 1

            slot = _slot_for(hw, handle)
            hw.unregister(handle)
            assert slot not in hw._callable_registry
            with pytest.raises(KeyError, match="not live"):
                hw.run(entry_point)

            counter_name = counter_shm.name

            def replacement(args):
                shm = SharedMemory(name=counter_name)
                try:
                    _add_counter(shm.buf, 10)
                finally:
                    shm.close()

            reused = hw.register(replacement, kind="sub")
            assert _slot_for(hw, reused) == slot
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(reused), kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 11
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_post_start_unregister_post_start_python_callable_removes_child_entry(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            bootstrap_handle = hw.register(lambda args: None, kind="sub")
            hw.init()
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))

            counter_name = counter_shm.name

            def dynamic(args):
                shm = SharedMemory(name=counter_name)
                try:
                    _increment_counter(shm.buf)
                finally:
                    shm.close()

            handle = hw.register(dynamic, kind="sub")
            entry_point = hw.register(lambda orch, args, cfg: orch.submit_sub(handle), kind="orch")
            hw.run(entry_point)
            assert _read_counter(counter_buf) == 1

            slot = _slot_for(hw, handle)
            hw.unregister(handle)
            assert slot not in hw._callable_registry
            with pytest.raises(KeyError, match="not live"):
                hw.run(entry_point)

            reused = hw.register(dynamic, kind="sub")
            assert _slot_for(hw, reused) == slot
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(reused), kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 2
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_post_start_dynamic_python_callable_execute_failure_propagates(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        bootstrap_handle = hw.register(lambda args: None, kind="sub")
        hw.init()
        try:
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))

            def boom(args):
                raise RuntimeError("dynamic callable boom")

            handle = hw.register(boom, kind="sub")
            with pytest.raises(RuntimeError, match="dynamic callable boom"):
                hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(handle), kind="orch"))
        finally:
            hw.close()

    def test_broadcast_control_all_accepts_memoryview_payload(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            bootstrap_handle = hw.register(lambda args: None, kind="sub")
            hw.init()

            def bootstrap(orch, args, cfg):
                orch.submit_sub(bootstrap_handle)

            hw.run(hw.register(bootstrap, kind="orch"))
            counter_name = counter_shm.name

            def dynamic_sub(args):
                shm = SharedMemory(name=counter_name)
                try:
                    _increment_counter(shm.buf)
                finally:
                    shm.close()

            worker_impl = hw._worker
            assert worker_impl is not None
            payload = _pack_py_callable_payload(dynamic_sub)
            digest = _py_payload_digest(payload)
            results = worker_impl.broadcast_control_all(
                WorkerType.SUB,
                _CTRL_PY_REGISTER,
                memoryview(payload),
                digest,
            )
            assert len(results) == 1
            assert results[0].ok
            unregister_results = worker_impl.broadcast_control_all(WorkerType.SUB, _CTRL_PY_UNREGISTER, None, digest)
            assert len(unregister_results) == 1
            assert unregister_results[0].ok
            hw.close()
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_broadcast_control_all_reports_malformed_payload(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        bootstrap_handle = hw.register(lambda args: None, kind="sub")
        hw.init()
        try:
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))
            worker_impl = hw._worker
            assert worker_impl is not None
            results = worker_impl.broadcast_control_all(WorkerType.SUB, _CTRL_PY_REGISTER, b"bad", bytes([6]) * 32)
            assert len(results) == 1
            assert not results[0].ok
            assert "payload" in results[0].error_message
        finally:
            hw.close()

    def test_broadcast_control_all_empty_payload_raises_before_fanout(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        bootstrap_handle = hw.register(lambda args: None, kind="sub")
        hw.init()
        try:
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))
            worker_impl = hw._worker
            assert worker_impl is not None
            with pytest.raises(RuntimeError, match="payload pointer and size"):
                worker_impl.broadcast_control_all(WorkerType.SUB, _CTRL_PY_REGISTER, b"", bytes([7]) * 32)
        finally:
            hw.close()

    def test_broadcast_control_all_timeout_reports_failed_child(self):
        shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
        dw = _Worker(3)
        try:
            assert shm.buf is not None
            _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
            dw.add_sub_worker(_mailbox_addr(shm), _mailbox_extent(shm))
            dw.init()
            results = dw.broadcast_control_all(
                WorkerType.SUB,
                _CTRL_PY_UNREGISTER,
                None,
                bytes([8]) * 32,
                timeout_s=0.001,
            )
            assert len(results) == 1
            assert not results[0].ok
            assert "timed out" in results[0].error_message
        finally:
            dw.close()
            shm.close()
            shm.unlink()

    def test_broadcast_control_all_selected_pool_routing(self):
        def make_mailbox():
            shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
            assert shm.buf is not None
            _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
            return shm

        for selected_type, selected_kind in (
            (WorkerType.SUB, "SUB"),
            (WorkerType.NEXT_LEVEL, "NEXT_LEVEL"),
        ):
            sub_shm = make_mailbox()
            next_shm = make_mailbox()
            dw = _Worker(3)
            try:
                dw.add_sub_worker(_mailbox_addr(sub_shm), _mailbox_extent(sub_shm))
                dw.add_next_level_worker(_mailbox_addr(next_shm), _mailbox_extent(next_shm))
                dw.init()
                results = dw.broadcast_control_all(
                    selected_type,
                    _CTRL_PY_UNREGISTER,
                    None,
                    bytes([9]) * 32,
                    timeout_s=0.001,
                )
                assert len(results) == 1
                assert results[0].worker_type == selected_kind
                sub_state = _mailbox_load_i32(_buffer_field_addr(sub_shm.buf, _OFF_STATE))
                next_state = _mailbox_load_i32(_buffer_field_addr(next_shm.buf, _OFF_STATE))
                if selected_type == WorkerType.SUB:
                    assert sub_state == _CONTROL_REQUEST
                    assert next_state == _IDLE
                else:
                    assert sub_state == _IDLE
                    assert next_state == _CONTROL_REQUEST
            finally:
                dw.close()
                sub_shm.close()
                sub_shm.unlink()
                next_shm.close()
                next_shm.unlink()

    def test_broadcast_control_all_result_shape_for_register_and_unregister(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        bootstrap_handle = hw.register(lambda args: None, kind="sub")
        hw.init()
        try:
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))
            worker_impl = hw._worker
            assert worker_impl is not None
            register_results = worker_impl.broadcast_control_all(
                WorkerType.SUB,
                _CTRL_PY_REGISTER,
                b"bad",
                bytes([10]) * 32,
            )
            unregister_results = worker_impl.broadcast_control_all(
                WorkerType.SUB,
                _CTRL_PY_UNREGISTER,
                None,
                bootstrap_handle.digest,
            )

            for result in (register_results[0], unregister_results[0]):
                assert isinstance(result.worker_type, str)
                assert isinstance(result.worker_id, int)
                assert isinstance(result.ok, bool)
                assert isinstance(result.error_message, str)
            assert not register_results[0].ok
            assert unregister_results[0].ok
        finally:
            hw.close()

    def test_nonserializable_dynamic_python_callable_does_not_consume_cid(self):
        lock = threading.Lock()
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        bootstrap_handle = hw.register(lambda args: None, kind="sub")
        hw.init()
        try:
            hw.run(hw.register(lambda orch, args, cfg: orch.submit_sub(bootstrap_handle), kind="orch"))
            before = dict(hw._callable_registry)

            def captures_lock(args):
                lock.acquire(False)

            with pytest.raises(TypeError, match="lock"):
                hw.register(captures_lock, kind="sub")
            assert hw._callable_registry == before
        finally:
            hw.close()

    def test_partial_chip_install_preserves_previously_installed_target(self):
        from unittest.mock import Mock

        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
        hw = Worker(spec, transport="mailbox")
        hw._lifecycle = worker_mod._Lifecycle.READY
        calls = []

        def send(pool, command, payload, digest, *, timeout_s, workers):
            slot = workers[0]
            calls.append((slot, command))
            return [_FakeControlResult("NEXT_LEVEL", slot, slot == 0 or command == _CTRL_UNREGISTER, "boom")]

        hw._worker = Mock(broadcast_control_all=send)
        target = chip_callable()
        first = hw.register(target, children=[hw.topology.workers[0]])
        with pytest.raises(RuntimeError, match="boom"):
            hw.register(target)
        assert hw._resolve_handle(first).ref_count == 1
        assert first.digest not in hw._uncertain_hashids
        hw.unregister(first)
        assert calls == [
            (0, worker_mod._CTRL_REGISTER),
            (1, worker_mod._CTRL_REGISTER),
            (1, _CTRL_UNREGISTER),
            (0, _CTRL_UNREGISTER),
        ]

    def test_unregister_middle_cid_reuses_hole(self):
        # `_allocate_cid` must fill the smallest hole, not append at
        # len(registry). The bug it guards against: fill slots 0/1/2,
        # unregister slot 1, next register would silently overwrite the
        # existing cid=2 under a `len(registry)` policy.
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw.init()
        try:
            cb0 = _unique_py_callable(0)
            cb1 = _unique_py_callable(1)
            cb2 = _unique_py_callable(2)
            cb3 = _unique_py_callable(3)
            handle0 = hw.register(cb0, kind="sub")
            handle1 = hw.register(cb1, kind="sub")
            handle2 = hw.register(cb2, kind="sub")
            slot0 = _slot_for(hw, handle0)
            slot1 = _slot_for(hw, handle1)
            slot2 = _slot_for(hw, handle2)
            assert (slot0, slot1, slot2) == (0, 1, 2)
            hw.unregister(handle1)
            reused_handle = hw.register(cb3, kind="sub")
            assert _slot_for(hw, reused_handle) == 1, "hole at cid=1 should be reused before appending"
            # cid=2 entry must still be the original callable, not silently overwritten.
            assert hw._callable_registry[slot2] is cb2
            # Next register fills cid=3 since 0..2 are all occupied.
            next_handle = hw.register(_unique_py_callable(4), kind="sub")
            assert _slot_for(hw, next_handle) == 3
        finally:
            hw.close()

    def test_prepare_overflow_raises(self):
        # The AICPU side reserves a fixed-size orch_so_table_[MAX_REGISTERED_CALLABLE_IDS];
        # Worker.register must surface the bound at register-time, not later when
        # DeviceRunner::register_callable rejects the private slot.
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        try:
            for i in range(MAX_REGISTERED_CALLABLE_IDS):
                hw.register(_unique_py_callable(i), kind="sub")
            with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
                hw.register(_unique_py_callable(MAX_REGISTERED_CALLABLE_IDS), kind="sub")
        finally:
            # init() was never called; close() is still safe (idempotent
            # against an uninitialised Worker).
            hw.close()


# ---------------------------------------------------------------------------
# Test: single independent SUB task executes and completes
# ---------------------------------------------------------------------------


class TestSingleSubTask:
    def test_sub_task_executes(self):
        counter_shm, counter_buf = _make_shared_counter()

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub(handle)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 1
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_sub_task_runs_multiple_times(self):
        counter_shm, counter_buf = _make_shared_counter()

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                for _ in range(3):
                    o.submit_sub(handle)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 3
        finally:
            counter_shm.close()
            counter_shm.unlink()


class TestRunHandle:
    @staticmethod
    def _submission_failure_worker(failures: int):
        events: list[str] = []

        class NativeWorker:
            def check_control_payloads_retired(self):
                return None

            def close(self):
                events.append("close")

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def __init__(self):
                self.failures_left = failures
                self._heap_scopes = []

            def _begin_run(self):
                events.append("begin")
                return SimpleNamespace(id=1)

            def _scope_begin(self):
                events.append("scope_begin")

            def _scope_end(self):
                events.append("scope_end")

            def _fail_run_submission(self, run_id, _error):
                assert run_id == 1
                events.append("fail")
                if self.failures_left:
                    self.failures_left -= 1
                    raise RuntimeError("injected cancellation failure")

            def _wait_run(self, task):
                assert task.id == 1
                events.append("wait")
                raise RuntimeError("native graph failure")

            def _run_cancel_cleanup_failed(self, run_id):
                assert run_id == 1
                return False

            def _release_run(self, run_id):
                assert run_id == 1
                events.append("release")

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, NativeWorker())
        worker._orch = cast(Any, NativeOrchestrator())
        return worker, events

    def test_graph_failure_retries_native_cancellation_before_waiting(self):
        worker, events = self._submission_failure_worker(failures=1)
        graph_error = ValueError("bad graph")

        def bad_graph(*_args):
            raise graph_error

        with pytest.raises(ValueError) as excinfo:
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        assert excinfo.value is graph_error
        assert events == ["begin", "scope_begin", "scope_end", "fail", "fail", "wait", "release"]
        assert not worker._accepted_run_handles
        assert worker._ordered_cleanup_error is None

    def test_graph_failure_still_emits_graph_build_span(self, monkeypatch):
        worker, _events = self._submission_failure_worker(failures=0)
        emitted = []
        timestamps = iter((20, 90, 100, 275, *range(300, 900)))
        monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
        monkeypatch.setattr(worker_mod.time, "monotonic_ns", lambda: next(timestamps))
        monkeypatch.setattr(worker_mod, "_emit_host_span", lambda *args: emitted.append(args))

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        prefix = worker._host_span_prefix
        assert emitted[:2] == [
            (f"{prefix}.prepare_run", 1, 0, 0, 20, 70, "run_id=1"),
            (f"{prefix}.graph_build", 1, 0, 0, 100, 175, "run_id=1 role=facade hz=L3_Worker hn=Orchestrator"),
        ]
        assert not any(event[0] == f"{prefix}.close_submission" for event in emitted)

    def test_host_spans_active_combines_build_and_runtime_gates(self, monkeypatch):
        monkeypatch.setattr(worker_mod, "HOST_STRACE_ENABLED", True)
        monkeypatch.setattr(worker_mod, "_native_host_spans_active", lambda: False)
        assert not worker_mod._host_spans_active()

        monkeypatch.setattr(worker_mod, "_native_host_spans_active", lambda: True)
        assert worker_mod._host_spans_active()

        monkeypatch.setattr(worker_mod, "HOST_STRACE_ENABLED", False)

        def unexpected_runtime_query():
            raise AssertionError("a trace-disabled build queried the runtime gate")

        monkeypatch.setattr(worker_mod, "_native_host_spans_active", unexpected_runtime_query)
        assert not worker_mod._host_spans_active()

    def test_disabled_host_spans_skip_graph_build_instrumentation(self, monkeypatch):
        worker, _events = self._submission_failure_worker(failures=0)
        monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: False)

        def unexpected_trace_work(*_args):
            raise AssertionError("disabled host spans performed trace work")

        monkeypatch.setattr(worker_mod.time, "monotonic_ns", unexpected_trace_work)
        monkeypatch.setattr(worker_mod, "_emit_host_span", unexpected_trace_work)

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

    def test_submit_enables_the_process_log_only_for_output_runs(self, monkeypatch):
        """An output run enables the stable process log before it builds the graph."""
        worker, _events = self._submission_failure_worker(failures=0)
        bindings: list[None] = []
        monkeypatch.setattr(worker_mod, "_bind_host_log_session_directory", lambda: bindings.append(None))

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_locked(bad_graph, None, cast(Any, SimpleNamespace(output_prefix="/tmp/run-artifacts")))
        assert bindings == [None]

        # An empty prefix leaves the logger on stderr.
        bindings.clear()
        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_locked(bad_graph, None, cast(Any, SimpleNamespace(output_prefix="")))
        assert bindings == []

        # A config without the field at all must not be what fails a submit.
        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_locked(bad_graph, None, cast(Any, object()))
        assert bindings == []

    def test_unsettled_graph_cancellation_abandons_the_handle_before_close(self):
        worker, events = self._submission_failure_worker(failures=2)
        graph_error = ValueError("bad graph")
        completion = []

        def bad_graph(*_args):
            raise graph_error

        with pytest.raises(ValueError) as excinfo:
            worker._submit_locked(bad_graph, None, cast(Any, object()), completion_callback=completion.append)

        assert excinfo.value is graph_error
        assert len(completion) == 1
        assert isinstance(completion[0], worker_mod.RunReclamationUnconfirmed)
        assert events == ["begin", "scope_begin", "scope_end", "fail", "fail"]
        assert not worker._accepted_run_handles
        assert len(worker._abandoned_run_handles) == 1
        assert worker._abandoned_run_handles[0]._keepalive is not None
        assert completion[0].__cause__ is worker._abandoned_run_handles[0]._error
        assert worker._ordered_cleanup_error is not None
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")

        worker.close()
        assert events[-1] == "close"
        assert not worker._abandoned_run_handles

    def test_mpi_route_loss_holds_host_pins_until_supervisor_exit(self):
        worker, events = self._submission_failure_worker(failures=2)

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        (handle,) = worker._abandoned_run_handles
        view = memoryview(bytearray(1))
        handle._resources.mpi_host_views[cast(Any, "input")] = view

        def close(*, startup_abort):
            assert not startup_abort and events[-1] == "close"
            raise RuntimeError("unconfirmed route")

        launch = SimpleNamespace(close=close, supervisor_exited=False)
        worker._owned_mpi_launch = cast(Any, launch)
        with pytest.raises(RuntimeError, match="unconfirmed route"):
            worker.close()
        assert view.nbytes == 1
        assert handle in worker._abandoned_run_handles

        launch.supervisor_exited = True
        with pytest.raises(RuntimeError, match="unconfirmed route"):
            worker.close()
        with pytest.raises(ValueError, match="released memoryview"):
            _ = view.nbytes
        assert not worker._abandoned_run_handles

    def test_unsettled_graph_cancellation_retains_host_mappings_until_tree_exit(self, monkeypatch):
        worker, events = self._submission_failure_worker(failures=2)
        active_runs: set[int] = set()
        assert worker._worker is not None
        monkeypatch.setattr(
            worker._worker, "stop_dispatch_for_close", lambda: events.append("stop_dispatch"), raising=False
        )

        class FakeHostMappings:
            def acquire(self, run_id, _args, _worker_id=None):
                active_runs.add(run_id)
                events.append(f"acquire:{run_id}")

            def close_all(self, *, terminal=False, retained_runs=()):
                assert terminal
                if active_runs - set(retained_runs):
                    raise RuntimeError("Host Buffer has in-flight or unproven uses; wait before release")
                events.append(f"close_all:{tuple(sorted(retained_runs))}")

            def require_closed(self):
                events.append("require_closed")

            def release(self, run_id):
                active_runs.discard(run_id)
                events.append(f"release_host:{run_id}")

        worker._host_group_mappings = cast(Any, FakeHostMappings())
        monkeypatch.setattr(worker, "_release_all_buffers", lambda: events.append("release_buffers"))

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        (abandoned,) = worker._abandoned_run_handles
        assert abandoned._resources.retained_host_run_id == 1

        worker.close()
        assert abandoned._resources.retained_host_run_id is None
        assert not active_runs
        assert not worker._abandoned_run_handles
        assert events.index("close_all:(1,)") < events.index("close") < events.index("release_host:1")
        assert events.index("release_host:1") < events.index("release_buffers")

    def test_graph_cancellation_lost_ack_can_finalize_if_native_fence_is_terminal(self, monkeypatch):
        worker, events = self._submission_failure_worker(failures=2)
        graph_error = ValueError("bad graph")
        completion = []
        monkeypatch.setattr(worker._orch, "_run_done", lambda _run_id: True, raising=False)

        def bad_graph(*_args):
            raise graph_error

        with pytest.raises(ValueError) as excinfo:
            worker._submit_locked(bad_graph, None, cast(Any, object()), completion_callback=completion.append)

        assert excinfo.value is graph_error
        assert len(completion) == 1
        assert not isinstance(completion[0], worker_mod.RunReclamationUnconfirmed)
        assert events == ["begin", "scope_begin", "scope_end", "fail", "fail", "wait", "release"]
        assert not worker._abandoned_run_handles
        worker.close()

    def test_unsettled_graph_cancellation_publishes_through_a_cv_enter_interrupt(self):
        publication_interrupt = KeyboardInterrupt("cancellation publication")
        cancellation_error = RuntimeError("injected cancellation failure")
        graph_error = ValueError("bad graph")

        class ArmableCV:
            def __init__(self, cv):
                self.cv = cv
                self.armed = False
                self.interrupts = 0

            def __enter__(self):
                if self.armed:
                    self.armed = False
                    self.interrupts += 1
                    raise publication_interrupt
                return self.cv.__enter__()

            def __exit__(self, *exc_info):
                return self.cv.__exit__(*exc_info)

            def notify_all(self):
                self.cv.notify_all()

        class NativeWorker:
            def check_control_payloads_retired(self):
                return None

            def close(self):
                return None

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def __init__(self, lifecycle_cv):
                self.lifecycle_cv = lifecycle_cv
                self.cancellations = 0

            def _begin_run(self):
                return SimpleNamespace(id=1)

            def _scope_begin(self):
                return None

            def _scope_end(self):
                return None

            def _fail_run_submission(self, run_id, _error):
                assert run_id == 1
                self.cancellations += 1
                if self.cancellations == worker_mod._RUN_CANCELLATION_ATTEMPTS:
                    self.lifecycle_cv.armed = True
                raise cancellation_error

        worker = Worker(WorkerSpec(3))
        lifecycle_cv = ArmableCV(worker._hierarchical_start_cv)
        worker._hierarchical_start_cv = cast(Any, lifecycle_cv)
        worker._worker = cast(Any, NativeWorker())
        worker._orch = cast(Any, NativeOrchestrator(lifecycle_cv))

        def bad_graph(*_args):
            raise graph_error

        with pytest.raises(ValueError) as caught:
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        assert caught.value is graph_error
        assert lifecycle_cv.interrupts == 1
        assert not worker._accepted_run_handles
        assert len(worker._abandoned_run_handles) == 1
        abandoned = worker._abandoned_run_handles[0]
        assert abandoned._terminal
        assert isinstance(abandoned._error, RuntimeError)
        assert abandoned._error is worker._ordered_cleanup_error
        assert abandoned._error.__cause__ is cancellation_error
        assert abandoned._keepalive is not None

        worker.close()
        assert abandoned._keepalive is None

    def test_submit_returns_before_completion_and_timeout_is_retryable(self, monkeypatch):
        state_shm = SharedMemory(create=True, size=8)
        state_buf = state_shm.buf
        assert state_buf is not None
        _set_flag(state_buf, 0, 0)
        _set_flag(state_buf, 4, 0)
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def delayed(_args):
                while _get_flag(state_shm.buf, 0) == 0:
                    time.sleep(0.001)
                _set_flag(state_shm.buf, 4, 1)

            target = hw.register(delayed, kind="sub")
            hw.init()
            callback_done = False

            def orch(o, _args, _cfg):
                nonlocal callback_done
                o.submit_sub(target)
                callback_done = True

            handle = hw.submit(hw.register(orch, kind="orch"))
            assert isinstance(handle, RunHandle)
            assert callback_done
            task = handle._completion
            assert task is not None
            assert task.id == handle._run_id
            monkeypatch.setattr(hw, "_chip_run_for", lambda _: pytest.fail("unexpected chip lookup"))
            assert not handle.done
            with pytest.raises(TimeoutError, match="timed out"):
                handle.wait(0.01)
            assert not handle.done

            _set_flag(state_buf, 0, 1)
            handle.wait(5.0)
            assert handle.done
            assert _get_flag(state_buf, 4) == 1
            assert handle._completion is None
            handle.wait()
            assert handle.result() is None
            hw.close()
        finally:
            state_shm.close()
            state_shm.unlink()

    def test_depth_two_prepares_next_run_and_blocks_third_callback(self):
        state_shm = SharedMemory(create=True, size=16)
        state_buf = state_shm.buf
        assert state_buf is not None
        for offset in range(0, 16, 4):
            _set_flag(state_buf, offset, 0)

        third_callback = threading.Event()
        third_result: dict[str, RunHandle] = {}
        submitter: Optional[threading.Thread] = None
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))
        try:

            def first_task(_args):
                _set_flag(state_shm.buf, 0, 1)
                while _get_flag(state_shm.buf, 4) == 0:
                    time.sleep(0.001)

            def second_task(_args):
                _set_flag(state_shm.buf, 8, 1)
                while _get_flag(state_shm.buf, 12) == 0:
                    time.sleep(0.001)

            first_target = hw.register(first_task, kind="sub")
            second_target = hw.register(second_task, kind="sub")
            hw.init()

            first = hw.submit(hw.register(lambda o, _args, _cfg: o.submit_sub(first_target), kind="orch"))
            deadline = time.monotonic() + 3.0
            while _get_flag(state_buf, 0) == 0 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert _get_flag(state_buf, 0) == 1

            second_callback_done = False

            def second_graph(o, _args, _cfg):
                nonlocal second_callback_done
                o.submit_sub(second_target)
                second_callback_done = True

            second = hw.submit(hw.register(second_graph, kind="orch"))
            assert second_callback_done
            assert hw._orch is not None
            native_orch = hw._orch._o

            def third_graph(_o, _args, _cfg):
                third_callback.set()

            submitter = threading.Thread(
                target=lambda: third_result.setdefault("handle", hw.submit(hw.register(third_graph, kind="orch")))
            )
            submitter.start()
            _wait_for_observed_state(
                lambda: native_orch._begin_run_waiter_count_for_test() == 1,
                "third submission never reached native pipeline-slot admission wait",
            )
            assert _get_flag(state_buf, 8) == 0, "prepared run dispatched before the active run became terminal"
            assert not third_callback.is_set(), "third callback ran before depth-two admission freed a slot"

            _set_flag(state_buf, 4, 1)
            assert third_callback.wait(3.0)
            deadline = time.monotonic() + 3.0
            while _get_flag(state_buf, 8) == 0 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert _get_flag(state_buf, 8) == 1

            _set_flag(state_buf, 12, 1)
            submitter.join(5.0)
            assert not submitter.is_alive()
            first.wait(5.0)
            second.wait(5.0)
            third_result["handle"].wait(5.0)
        finally:
            _set_flag(state_buf, 4, 1)
            _set_flag(state_buf, 12, 1)
            if submitter is not None:
                submitter.join(5.0)
            hw.close()
            state_shm.close()
            state_shm.unlink()

    def test_graph_error_is_synchronous(self):
        hw = Worker(WorkerSpec(3))
        hw.init()
        try:

            def bad_graph(_orch, _args, _cfg):
                raise ValueError("bad graph")

            with pytest.raises(ValueError, match="bad graph"):
                hw.submit(hw.register(bad_graph, kind="orch"))
            assert not hw._accepted_run_handles
        finally:
            hw.close()

    def test_failed_run_does_not_poison_next_submit(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def fail(_args):
                raise RuntimeError("first run failed")

            failed_target = hw.register(fail, kind="sub")
            good_target = hw.register(lambda _args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()
            failed = hw.submit(hw.register(lambda o, _args, _cfg: o.submit_sub(failed_target), kind="orch"))
            good = hw.submit(hw.register(lambda o, _args, _cfg: o.submit_sub(good_target), kind="orch"))

            with pytest.raises(RuntimeError, match="first run failed"):
                failed.wait()
            good.wait()
            assert _read_counter(counter_buf) == 1
            hw.close()
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_close_drains_accepted_handle_and_rejects_later_submit(self, monkeypatch):
        state_shm = SharedMemory(create=True, size=4)
        state_buf = state_shm.buf
        assert state_buf is not None
        _set_flag(state_buf, 0, 0)
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def delayed(_args):
                while _get_flag(state_shm.buf, 0) == 0:
                    time.sleep(0.001)

            target = hw.register(delayed, kind="sub")
            hw.init()
            root_entry = hw.register(lambda o, _args, _cfg: o.submit_sub(target), kind="orch")
            handle = hw.submit(root_entry)
            close_waiting = threading.Event()
            run_handle_wait = RunHandle.wait

            def observed_wait(self, *args, **kwargs):
                if self is handle:
                    close_waiting.set()
                return run_handle_wait(self, *args, **kwargs)

            monkeypatch.setattr(RunHandle, "wait", observed_wait)

            close_wait_observed: list[bool] = []

            def release_after_close_waits():
                try:
                    close_wait_observed.append(close_waiting.wait(5.0))
                finally:
                    _set_flag(state_buf, 0, 1)

            releaser = threading.Thread(target=release_after_close_waits)
            releaser.start()
            try:
                hw.close()
            finally:
                _set_flag(state_buf, 0, 1)
                releaser.join(5.0)
            assert not releaser.is_alive()
            assert close_wait_observed == [True], "close never waited for the accepted run handle"
            assert handle.done
            with pytest.raises(RuntimeError, match="requires an initialized"):
                hw.submit(root_entry)
        finally:
            state_shm.close()
            state_shm.unlink()

    def test_close_uses_one_deadline_for_operations_and_run_fences_then_retries(self, monkeypatch):
        class Clock:
            now = 0.0

        clock = Clock()
        monkeypatch.setattr(worker_mod.time, "monotonic", lambda: clock.now)
        monkeypatch.setattr(worker_mod, "_ROLLBACK_GRACEFUL_TIMEOUT_S", 10.0)

        wait_budgets: list[float] = []
        released_runs: list[int] = []
        native_closes: list[str] = []

        class NativeWorker:
            def check_control_payloads_retired(self):
                return None

            def close(self):
                native_closes.append("close")

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            complete = False

            def _wait_run_for(self, run_id, timeout):
                assert run_id == 1
                wait_budgets.append(timeout)
                if not self.complete:
                    clock.now += timeout
                    return False
                return True

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        native_worker = NativeWorker()
        native_orch = NativeOrchestrator()
        worker._worker = cast(Any, native_worker)
        worker._orch = cast(Any, native_orch)
        handle = RunHandle(worker, 1, (), completion=1)
        worker._accepted_run_handles.add(handle)
        worker._active_ops = 1

        real_cv = worker._hierarchical_start_cv

        class AdvancingCondition:
            def __enter__(self):
                return real_cv.__enter__()

            def __exit__(self, *exc_info):
                return real_cv.__exit__(*exc_info)

            def wait(self, timeout=None):
                assert timeout == pytest.approx(10.0)
                clock.now += 7.0
                worker._active_ops = 0
                return True

            def notify_all(self):
                real_cv.notify_all()

        worker._hierarchical_start_cv = cast(Any, AdvancingCondition())

        with pytest.raises(TimeoutError, match="run fence.*cleanup budget"):
            worker.close()

        assert wait_budgets == [pytest.approx(3.0)]
        assert handle in worker._accepted_run_handles
        assert not handle._terminal
        assert worker._worker is native_worker
        assert not worker._teardown_attempted
        assert worker._close_completion is not None and worker._close_completion.incomplete
        assert native_closes == []

        native_orch.complete = True
        worker.close()

        assert wait_budgets == [pytest.approx(3.0), pytest.approx(10.0)]
        assert released_runs == [1]
        assert handle._terminal
        assert not worker._accepted_run_handles
        assert worker._teardown_attempted
        assert worker._close_completion is not None and not worker._close_completion.incomplete
        assert native_closes == ["close"]

    def test_submit_close_race_accepts_and_drains_admitted_run(self, monkeypatch):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        close_draining = threading.Event()
        result: dict[str, object] = {}
        hw = Worker(WorkerSpec(3))
        hw.init()

        def orch(_o, _args, _cfg):
            callback_entered.set()
            assert callback_release.wait(5.0)

        submitter = threading.Thread(
            target=lambda: result.setdefault("handle", hw.submit(hw.register(orch, kind="orch")))
        )
        submitter.start()
        assert callback_entered.wait(3.0)
        real_monotonic = worker_mod._monotonic

        def observe_close_drain():
            if hw._lifecycle is worker_mod._Lifecycle.CLOSED:
                close_draining.set()
            return real_monotonic()

        monkeypatch.setattr(worker_mod, "_monotonic", observe_close_drain)

        close_drain_observed: list[bool] = []

        def release_after_close_drains():
            try:
                close_drain_observed.append(close_draining.wait(5.0))
            finally:
                callback_release.set()

        releaser = threading.Thread(target=release_after_close_drains)
        releaser.start()
        try:
            hw.close()
        finally:
            callback_release.set()
            submitter.join(5.0)
            releaser.join(5.0)
        assert not releaser.is_alive()
        assert close_drain_observed == [True], "close never reached the accepted-run draining state"
        handle = result["handle"]
        assert isinstance(handle, RunHandle)
        assert handle.done

    def test_orchestration_callable_is_kept_alive_until_unregistered(self):
        class Keepalive:
            pass

        state_shm = SharedMemory(create=True, size=4)
        state_buf = state_shm.buf
        assert state_buf is not None
        _set_flag(state_buf, 0, 0)
        token = Keepalive()
        token_ref = weakref.ref(token)
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def delayed(_args):
                while _get_flag(state_shm.buf, 0) == 0:
                    time.sleep(0.001)

            target = hw.register(delayed, kind="sub")
            hw.init()

            def orch(o, _args, _cfg, held=token):
                assert held is not None
                o.submit_sub(target)

            root_entry = hw.register(orch, kind="orch")
            handle = hw.submit(root_entry)
            del orch, token
            gc.collect()
            assert token_ref() is not None
            _set_flag(state_buf, 0, 1)
            handle.wait(5.0)
            assert token_ref() is not None
            hw.unregister(root_entry)
            gc.collect()
            assert token_ref() is None
            hw.close()
        finally:
            _set_flag(state_buf, 0, 1)
            state_shm.close()
            state_shm.unlink()

    def test_run_delegates_to_submit_and_wait(self, monkeypatch):
        events: list[tuple] = []

        class FakeHandle:
            def wait(self):
                events.append(("wait",))

        def fake_submit(self, callable, args=None, config=None):
            events.append(("submit", callable, args, config))
            return FakeHandle()

        monkeypatch.setattr(Worker, "submit", fake_submit)
        worker = Worker(WorkerSpec(3))

        def callback(*_args):
            return None

        root_entry = worker.register(callback, kind="orch")
        worker.run(root_entry, args="args", config="config")
        assert events == [("submit", root_entry, "args", "config"), ("wait",)]

    def test_serialization_drain_does_not_swallow_async_interrupt(self, monkeypatch):
        handle = RunHandle._completed(Worker(WorkerSpec(3)))

        def interrupted_wait(_self, _timeout=None):
            raise KeyboardInterrupt

        monkeypatch.setattr(RunHandle, "wait", interrupted_wait)
        with pytest.raises(KeyboardInterrupt):
            handle._wait_for_serialization()

    @pytest.mark.parametrize("timeout", [0, 10, None])
    def test_nonblocking_wait_skips_poll_records_but_keeps_finalization(self, monkeypatch, timeout):
        events = []
        monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
        monkeypatch.setattr(worker_mod, "_emit_host_span", lambda name, *args: events.append(name))

        class FakeWorker:
            ready = False

            def _wait_run_handle(self, completion, remaining):
                return self.ready

            def _finalize_run_handle(self, handle, run_id, error):
                return error

        worker = FakeWorker()
        handle = RunHandle(cast(Worker, worker), 1, (), completion=1)
        for _ in range(2):
            with pytest.raises(TimeoutError):
                handle.wait(0)
        assert events == []
        worker.ready = True
        handle.wait(timeout)
        waits = [] if timeout == 0 else ["worker.wait_result"]
        assert events == [*waits, "worker.finalize_result"]

    @pytest.mark.parametrize("fail_callback", [False, True])
    def test_concurrent_result_poll_during_completion_callback(self, fail_callback):
        entered = threading.Event()
        release = threading.Event()
        callbacks = []
        failure = RuntimeError("callback failed")

        def completion(error):
            callbacks.append(error)
            entered.set()
            assert release.wait(5)
            if fail_callback:
                raise failure

        with Worker(WorkerSpec(3)) as worker, ThreadPoolExecutor(max_workers=1) as pool:
            worker.init()
            entry = worker.register(lambda *_: None, kind="orch")
            handle = worker.submit(entry, completion_callback=completion)
            owner = pool.submit(handle.result)
            try:
                assert entered.wait(5)
                assert handle.done
                assert not handle.finalized
                with pytest.raises(TimeoutError):
                    handle.wait(0)
                assert handle in worker._accepted_run_handles
            finally:
                release.set()

            if fail_callback:
                assert owner.exception(timeout=5) is failure
                with pytest.raises(RuntimeError) as caught:
                    handle.result()
                assert caught.value is failure
            else:
                owner.result(timeout=5)
                handle.result()
            assert handle.finalized
            assert handle._completion is None
            assert handle not in worker._accepted_run_handles
            assert callbacks == [None]

    def test_done_query_cannot_race_native_run_release(self):
        done_entered = threading.Event()
        done_release = threading.Event()
        wait_entered = threading.Event()

        class FakeWorker:
            def _run_handle_done(self, run_id):
                assert run_id == 1
                done_entered.set()
                assert done_release.wait(5.0)
                return True

            def _wait_run_handle(self, run_id, timeout):
                assert run_id == 1
                wait_entered.set()
                return True

            def _finalize_run_handle(self, handle, run_id, error):
                assert run_id == 1
                return error

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, (), completion=1)
        wait_attempted = threading.Event()
        handle._cv = ObservedCondition(  # noqa: SLF001
            handle._cv,  # noqa: SLF001
            enter_thread_name="completion-waiter",
            enter_attempted=wait_attempted,
        )
        observed: list[bool] = []
        done_thread = threading.Thread(target=lambda: observed.append(handle.done))
        wait_thread = threading.Thread(target=handle.wait, name="completion-waiter")
        done_thread.start()
        assert done_entered.wait(3.0)
        wait_thread.start()
        try:
            assert wait_attempted.wait(3.0)
            assert not wait_entered.is_set()
        finally:
            done_release.set()
            done_thread.join(5.0)
            wait_thread.join(5.0)
        assert observed == [True]
        assert wait_entered.is_set()

    def test_known_done_stays_true_during_a_later_blocking_stream_observer(self):
        observer_entered = threading.Event()
        observer_release = threading.Event()
        later_error = RuntimeError("later caller stream work failed")
        polls: list[int] = []
        waits: list[int] = []
        errors: list[BaseException] = []

        class FakeWorker:
            def _run_handle_done(self, run_id):
                assert not waits, "the native identity can be retiring during observation"
                polls.append(run_id)
                return True

            def _wait_run_handle(self, run_id, timeout):
                waits.append(run_id)
                observer_entered.set()
                assert observer_release.wait(5.0)
                raise later_error

            def _finalize_run_handle(self, handle, run_id, error):
                return error

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, (), completion=1)
        assert handle.done

        def observe():
            try:
                handle.wait()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        observer = threading.Thread(target=observe)
        observer.start()
        try:
            assert observer_entered.wait(3.0)
            assert handle.done
            assert observer.is_alive()
            assert polls == [1]
        finally:
            observer_release.set()
            observer.join(5.0)
        assert not observer.is_alive()
        assert errors == [later_error]
        assert handle.done
        with pytest.raises(RuntimeError) as repeated:
            handle.wait()
        assert repeated.value is later_error
        assert waits == [1]
        assert polls == [1]

    def test_completed_chip_run_context_refusal_preserves_public_wait_and_keepalives(self):
        class Keepalive:
            pass

        class CompletedChipRun:
            def __init__(self):
                self.refuse = True
                self.waits = 0
                self.observations = 0

            def done(self):
                return True

            def wait(self, timeout):
                assert timeout == -1.0
                self.waits += 1
                if self.refuse:
                    raise worker_mod.ExecutionContextRefused("borrowed context must be current")
                self.observations += 1
                return True

        worker = Worker(WorkerSpec(2, device_id=0))
        chip_run = CompletedChipRun()
        worker._chip_run_touched_identities[1] = set()
        source_uses = (object(),)
        released_uses = []
        worker._chip_source_uses[1] = source_uses
        worker._device_buffer_source = SimpleNamespace(release=released_uses.append)
        keepalive = Keepalive()
        retained = weakref.ref(keepalive)
        handle = RunHandle(worker, 1, (keepalive,))
        worker._accept_l2_run(1, chip_run, handle)
        del keepalive
        assert handle.done

        with pytest.raises(worker_mod.ExecutionContextRefused, match="borrowed context"):
            handle.wait()
        gc.collect()
        assert retained() is not None
        assert handle.done
        assert not handle._wait_in_progress
        assert not handle._terminal
        assert not handle._cleanup_published
        assert handle._run_id == 1
        assert worker._chip_runs[1] is chip_run
        assert 1 in worker._chip_run_touched_identities
        assert worker._chip_source_uses[1] is source_uses
        assert released_uses == []
        assert handle in worker._accepted_run_handles
        assert not worker._source_context_failed
        assert chip_run.observations == 0

        chip_run.refuse = False
        handle.result()
        gc.collect()
        assert retained() is None
        assert handle._terminal
        assert handle._cleanup_published
        assert handle not in worker._accepted_run_handles
        assert not worker._chip_runs
        assert not worker._chip_run_touched_identities
        assert not worker._chip_source_uses
        assert released_uses == [source_uses]
        assert not worker._source_context_failed
        assert chip_run.observations == 1

        chip_run.refuse = True
        handle.wait()
        handle.result()
        assert chip_run.waits == 2
        assert chip_run.observations == 1
        worker.close()

    def test_interrupted_finalize_still_publishes_terminal_state(self):
        interrupt = KeyboardInterrupt()

        class FakeWorker:
            def _wait_run_handle(self, run_id, timeout):
                return True

            def _finalize_run_handle(self, handle, run_id, error):
                raise interrupt

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, (), completion=1)
        with pytest.raises(KeyboardInterrupt) as first:
            handle.wait()
        assert first.value is interrupt
        assert handle.done
        # The handle is terminal, so this must resolve from the cached result
        # instead of re-electing a waiter that blocks on the native fence.
        with pytest.raises(KeyboardInterrupt) as second:
            handle.wait(5.0)
        assert second.value is interrupt

    def test_waiter_is_not_stranded_when_finalize_is_interrupted(self):
        finalize_entered = threading.Event()
        finalize_release = threading.Event()

        class FakeWorker:
            def _wait_run_handle(self, run_id, timeout):
                return True

            def _finalize_run_handle(self, handle, run_id, error):
                finalize_entered.set()
                assert finalize_release.wait(5.0)
                raise KeyboardInterrupt

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, (), completion=1)
        elected: list[BaseException] = []
        parked: list[BaseException] = []

        def run(sink, timeout):
            try:
                handle.wait(timeout)
            except BaseException as exc:  # noqa: BLE001
                sink.append(exc)

        elected_thread = threading.Thread(target=run, args=(elected, None))
        elected_thread.start()
        assert finalize_entered.wait(3.0)
        parked_thread = threading.Thread(target=run, args=(parked, 5.0))
        parked_thread.start()
        finalize_release.set()
        elected_thread.join(5.0)
        parked_thread.join(5.0)
        assert not elected_thread.is_alive()
        assert not parked_thread.is_alive()
        assert [type(exc) for exc in elected] == [KeyboardInterrupt]
        assert [type(exc) for exc in parked] == [KeyboardInterrupt]
        assert handle.done

    def test_finalize_retires_handle_when_its_cv_acquire_is_interrupted(self):
        interrupt = KeyboardInterrupt()

        class OnceInterruptingCV:
            def __init__(self, cv):
                self._cv = cv
                self._armed = True

            def __enter__(self):
                if self._armed:
                    self._armed = False
                    raise interrupt
                return self._cv.__enter__()

            def __exit__(self, *exc_info):
                return self._cv.__exit__(*exc_info)

            def notify_all(self):
                self._cv.notify_all()

        hw = Worker(WorkerSpec(3))
        handle = RunHandle(hw, 1, (), completion=1)
        hw._accepted_run_handles.add(handle)
        hw._orch = cast(object, type("FakeOrch", (), {"_release_run": lambda self, run_id: None})())
        hw._hierarchical_start_cv = cast(threading.Condition, OnceInterruptingCV(hw._hierarchical_start_cv))

        assert hw._finalize_run_handle(handle, 1, None) is interrupt
        assert not hw._accepted_run_handles

    def test_empty_run_drains_worker_remote_debt_once(self, monkeypatch):
        worker = Worker(WorkerSpec(3))
        released = []
        worker._orch = cast(Any, SimpleNamespace(_wait_run=lambda task: None, _release_run=released.append))
        handle = RunHandle(worker, 1, (), completion=1)
        worker._accepted_run_handles.add(handle)
        debt = worker_mod.RemoteBufferHandle._from_remote_allocation(
            worker_id=0, buffer_id=7, generation=1, address_space=worker_mod.RemoteAddressSpace.REMOTE_DEVICE, nbytes=4
        )
        worker._pending_remote_buffer_frees.append(debt)
        freed = []
        monkeypatch.setattr(worker, "_send_remote_free", freed.append)
        steps = []
        monkeypatch.setattr(
            worker, "_finalize_run_handle", partial(worker._finalize_run_handle, _after_step=steps.append)
        )

        handle.result()
        handle.result()

        assert "remote_slot_refs" not in steps and "worker_chip_host_buffers" not in steps
        assert steps.count("remote_frees") == 1
        assert freed == [debt] and not worker._pending_remote_buffer_frees
        assert handle._resources.retired and handle._cleanup_published
        assert released == [1] and handle not in worker._accepted_run_handles

    def test_retirement_drains_domain_released_after_cleanup_selection(self, monkeypatch):
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        worker._orch = cast(Any, _StubOrch())
        handle = RunHandle(worker, 1, ())
        worker._accepted_run_handles.add(handle)
        resources = handle._resources
        domain = worker_mod.CommDomainHandle(
            name="late",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released: worker._release_domain_handle(released, resources),
        )
        freed = []
        monkeypatch.setattr(worker, "_release_domain_now", freed.append)
        steps = []

        def release_at_retirement(owner):
            assert owner is resources
            pool.submit(domain.release).result(timeout=5.0)
            assert resources.pending_release_domains == [domain] and not freed
            Worker._retire_run_domains(worker, resources)

        monkeypatch.setattr(worker, "_retire_run_domains", release_at_retirement)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert worker._finalize_run_handle(handle, 1, None, _after_step=steps.append) is None

        assert {"pending_global_domains", "live_global_domains", "pending_domains", "live_domains"}.isdisjoint(steps)
        assert steps.index("remote_frees") < steps.index("retire_domains") < steps.index("native_run")
        assert resources.retired and not resources.pending_release_domains
        assert domain.freed and freed == [domain]

    def test_finalize_drains_after_a_post_step_interrupt_and_close_completes(self):
        interrupt = KeyboardInterrupt("post-step")
        released_refs: list[str] = []
        released_runs: list[int] = []

        class SlotRef:
            def _release_slot_ref(self):
                released_refs.append("released")

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _wait_run(self, run_id):
                assert run_id == 1

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        resources.remote_slot_refs.append(cast(Any, SlotRef()))
        handle = RunHandle(worker, 1, (object(),), resources, completion=1)
        worker._accepted_run_handles.add(handle)
        original_finalize = worker._finalize_run_handle
        interrupted = False

        def interrupt_after_remote_refs(step: str) -> None:
            nonlocal interrupted
            if step == "remote_slot_refs" and not interrupted:
                interrupted = True
                raise interrupt

        worker._finalize_run_handle = cast(
            Any,
            lambda finalized, run_id, error: original_finalize(
                finalized,
                run_id,
                error,
                _after_step=interrupt_after_remote_refs,
            ),
        )

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.wait()

        assert caught.value is interrupt
        assert released_refs == ["released"]
        assert released_runs == [1]
        assert handle._cleanup_published
        assert handle not in worker._accepted_run_handles
        assert handle._keepalive is None
        worker.close()

    def test_wait_interrupted_after_election_is_re_electable(self):
        interrupt = KeyboardInterrupt("after election")
        nested_interrupt = SystemExit("while clearing election")
        native_waits: list[int] = []
        released_runs: list[int] = []

        class InterruptingHandle(RunHandle):
            interrupt_clear = False

            def __setattr__(self, name, value):
                if name == "_wait_in_progress" and value is False and self.interrupt_clear:
                    self.interrupt_clear = False
                    raise nested_interrupt
                return super().__setattr__(name, value)

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _run_done(self, run_id):
                assert run_id == 1
                return False

            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        worker._orch = cast(Any, NativeOrchestrator())
        handle = InterruptingHandle(worker, 1, (), completion=1)
        worker._accepted_run_handles.add(handle)
        interrupted = False

        def interrupt_after_election(phase: str) -> None:
            nonlocal interrupted
            if phase == "after_election" and not interrupted:
                interrupted = True
                raise interrupt

        handle._wait_boundary_hook = interrupt_after_election
        handle.interrupt_clear = True

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.wait()

        assert caught.value is interrupt
        assert not handle._wait_in_progress
        assert not handle.done
        assert native_waits == []
        assert released_runs == []
        assert handle in worker._accepted_run_handles

        handle.wait()

        assert native_waits == [1]
        assert released_runs == [1]
        assert handle.done
        assert handle not in worker._accepted_run_handles
        worker.close()

    def test_wait_interrupted_after_finalize_publishes_terminal_once(self):
        interrupt = KeyboardInterrupt("after finalize")
        nested_interrupt = SystemExit("while publishing terminal")
        native_waits: list[int] = []
        released_runs: list[int] = []

        class InterruptingHandle(RunHandle):
            interrupt_terminal = False

            def __setattr__(self, name, value):
                if name == "_terminal" and value is True and self.interrupt_terminal:
                    self.interrupt_terminal = False
                    raise nested_interrupt
                return super().__setattr__(name, value)

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        worker._orch = cast(Any, NativeOrchestrator())
        handle = InterruptingHandle(worker, 1, (), completion=1)
        worker._accepted_run_handles.add(handle)
        interrupted = False

        def interrupt_after_finalize(phase: str) -> None:
            nonlocal interrupted
            if phase == "after_finalize" and not interrupted:
                interrupted = True
                raise interrupt

        handle._wait_boundary_hook = interrupt_after_finalize
        handle.interrupt_terminal = True

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.wait()

        assert caught.value is interrupt
        assert native_waits == [1]
        assert released_runs == [1]
        assert handle.done
        assert not handle._wait_in_progress
        assert handle not in worker._accepted_run_handles
        with pytest.raises(KeyboardInterrupt) as repeated:
            handle.wait()
        assert repeated.value is interrupt
        assert native_waits == [1]
        assert released_runs == [1]
        worker.close()

    def test_finalization_recovery_survives_an_interrupt_after_accepted_retirement(self):
        finalization_interrupt = KeyboardInterrupt("finalization escaped")
        recovery_interrupt = SystemExit("after accepted retirement")
        recoveries: list[str] = []

        class NativeWorker:
            def check_control_payloads_retired(self):
                return None

            def close(self):
                return None

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _wait_run(self, run_id):
                assert run_id == 1

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, NativeWorker())
        worker._orch = cast(Any, NativeOrchestrator())
        keepalive = object()
        handle = RunHandle(worker, 1, (keepalive,), completion=1)
        worker._accepted_run_handles.add(handle)
        worker._finalize_run_handle = cast(Any, lambda *_args: (_ for _ in ()).throw(finalization_interrupt))
        recover = worker._recover_interrupted_run_finalization

        def interrupt_after_recovery(recovering, error):
            recoveries.append("recover")
            recovered = recover(recovering, error)
            if len(recoveries) == 1:
                raise recovery_interrupt
            return recovered

        worker._recover_interrupted_run_finalization = cast(Any, interrupt_after_recovery)

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.wait()

        assert caught.value is finalization_interrupt
        assert recoveries == ["recover", "recover"]
        assert handle._terminal
        assert not handle._wait_in_progress
        assert handle._error is finalization_interrupt
        assert handle not in worker._accepted_run_handles
        assert worker._abandoned_run_handles == [handle]
        assert handle._keepalive == (keepalive,)
        with pytest.raises(KeyboardInterrupt) as repeated:
            handle.wait()
        assert repeated.value is finalization_interrupt

        worker.close()
        assert handle._keepalive is None

    def test_finalizer_escape_after_retirement_preserves_cleanup_error(self):
        cleanup_error = RuntimeError("cleanup failed")
        boundary_error = KeyboardInterrupt("return boundary")
        native_waits: list[int] = []
        released_runs: list[int] = []

        class SlotRef:
            def _release_slot_ref(self):
                raise cleanup_error

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        resources.remote_slot_refs.append(cast(Any, SlotRef()))
        handle = RunHandle(worker, 1, (), resources, completion=1)
        worker._accepted_run_handles.add(handle)
        original_finalize = worker._finalize_run_handle

        def interrupt_return(finalized, run_id, native_error):
            assert original_finalize(finalized, run_id, native_error) is cleanup_error
            raise boundary_error

        worker._finalize_run_handle = cast(Any, interrupt_return)

        with pytest.raises(RuntimeError) as caught:
            handle.wait()

        assert caught.value is cleanup_error
        assert handle._error is cleanup_error
        assert worker._ordered_cleanup_error is cleanup_error
        assert native_waits == [1]
        assert released_runs == [1]
        assert handle not in worker._accepted_run_handles
        with pytest.raises(RuntimeError) as repeated:
            handle.wait()
        assert repeated.value is cleanup_error

    def test_interrupted_cleanup_is_abandoned_until_tree_teardown(self, monkeypatch):
        interrupt = KeyboardInterrupt("ambiguous step boundary")
        released_refs: list[str] = []
        released_runs: list[int] = []
        teardown_calls: list[str] = []

        class SlotRef:
            def __init__(self, name, *, interrupts=False):
                self.name = name
                self.interrupts = interrupts

            def _release_slot_ref(self):
                released_refs.append(self.name)
                if self.interrupts:
                    raise interrupt

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _wait_run(self, run_id):
                assert run_id == 1

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        first_ref = SlotRef("first", interrupts=True)
        second_ref = SlotRef("second")
        resources.remote_slot_refs.extend([cast(Any, first_ref), cast(Any, second_ref)])
        keepalive = object()
        handle = RunHandle(worker, 1, (keepalive, first_ref, second_ref), resources, completion=1)
        worker._accepted_run_handles.add(handle)

        def teardown_tree():
            teardown_calls.append("teardown")
            worker._worker = None
            worker._orch = None

        monkeypatch.setattr(worker, "_teardown_ready_tree", teardown_tree)

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.wait()

        assert caught.value is interrupt
        assert released_refs == ["first"]
        assert released_runs == []
        assert handle not in worker._accepted_run_handles
        assert handle._cleanup_published
        assert handle._keepalive == (keepalive, first_ref, second_ref)
        assert worker._abandoned_run_handles == [handle]
        assert isinstance(worker._ordered_cleanup_error, RuntimeError)
        assert worker._ordered_cleanup_error.__cause__ is interrupt
        assert handle.done
        with pytest.raises(KeyboardInterrupt) as repeated:
            handle.wait()
        assert repeated.value is interrupt
        assert handle._keepalive == (keepalive, first_ref, second_ref)
        assert worker._abandoned_run_handles == [handle]
        assert released_refs == ["first"]
        assert released_runs == []

        worker.close()

        assert teardown_calls == ["teardown"]
        assert handle._keepalive is None
        assert not worker._abandoned_run_handles

    def test_post_teardown_keepalive_drain_survives_an_interrupt(self, monkeypatch):
        interrupt = KeyboardInterrupt("keepalive release")
        nested_interrupt = SystemExit("keepalive traversal back-edge")
        teardown_calls: list[str] = []

        class InterruptingHandleList(list):
            interrupt_bool = False

            def __bool__(self):
                if self.interrupt_bool:
                    self.interrupt_bool = False
                    raise nested_interrupt
                return len(self) != 0

        retained_handles = InterruptingHandleList()

        class InterruptingRetainedHandle:
            _release_retained_inputs = None

            def __init__(self):
                self._resources = worker_mod._RunResources()
                self.value = object()
                self.interrupted = False

            @property
            def _keepalive(self):
                return self.value

            @_keepalive.setter
            def _keepalive(self, value):
                if not self.interrupted:
                    self.interrupted = True
                    retained_handles.interrupt_bool = True
                    raise interrupt
                self.value = value

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        retained = InterruptingRetainedHandle()
        retained_handles.append(retained)
        worker._abandoned_run_handles = cast(Any, retained_handles)

        def teardown_tree():
            teardown_calls.append("teardown")
            worker._worker = None

        monkeypatch.setattr(worker, "_teardown_ready_tree", teardown_tree)

        with pytest.raises(KeyboardInterrupt) as caught:
            worker.close()

        assert caught.value is interrupt
        assert teardown_calls == ["teardown"]
        assert retained._keepalive is None
        assert not worker._abandoned_run_handles

    def test_post_teardown_keepalive_drain_precedes_the_residual_probe(self, monkeypatch):
        residual_probe_interrupt = KeyboardInterrupt("residual probe")
        teardown_calls: list[str] = []
        probe_calls: list[str] = []
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        keepalive = object()
        retained = RunHandle(worker, 1, (keepalive,))
        retained._finalization_abandoned = True
        worker._abandoned_run_handles.append(retained)

        def teardown_tree():
            teardown_calls.append("teardown")
            worker._worker = None

        def has_live_resources():
            probe_calls.append("probe")
            if len(probe_calls) == 1:
                return True
            raise residual_probe_interrupt

        monkeypatch.setattr(worker, "_teardown_ready_tree", teardown_tree)
        monkeypatch.setattr(worker, "_has_live_resources", has_live_resources)

        with pytest.raises(KeyboardInterrupt) as caught:
            worker.close()

        assert caught.value is residual_probe_interrupt
        assert teardown_calls == ["teardown"]
        assert probe_calls == ["probe", "probe"]
        assert retained._keepalive is None
        assert not worker._abandoned_run_handles

        replayed: list[BaseException] = []

        def retry_close() -> None:
            try:
                worker.close()
            except BaseException as exc:  # noqa: BLE001
                replayed.append(exc)

        retry = threading.Thread(target=retry_close)
        retry.start()
        retry.join(1.0)
        assert not retry.is_alive()
        assert replayed == [residual_probe_interrupt]
        assert teardown_calls == ["teardown"]

    def test_cancellation_abandonment_survives_nested_publication_interrupts(self):
        lifecycle_interrupt = KeyboardInterrupt("lifecycle publication")
        terminal_interrupt = SystemExit("terminal publication")
        cancellation_error = RuntimeError("cancellation did not settle")

        class OnceInterruptingCV:
            def __init__(self, cv):
                self.cv = cv
                self.interrupted = False

            def __enter__(self):
                if not self.interrupted:
                    self.interrupted = True
                    raise lifecycle_interrupt
                return self.cv.__enter__()

            def __exit__(self, *exc_info):
                return self.cv.__exit__(*exc_info)

            def notify_all(self):
                self.cv.notify_all()

        class InterruptingHandle(RunHandle):
            interrupt_terminal = False

            def __setattr__(self, name, value):
                if name == "_terminal" and value is True and self.interrupt_terminal:
                    self.interrupt_terminal = False
                    raise terminal_interrupt
                return super().__setattr__(name, value)

        worker = Worker(WorkerSpec(3))
        handle = InterruptingHandle(worker, 1, (object(),))
        handle.interrupt_terminal = True
        worker._accepted_run_handles.add(handle)
        worker._hierarchical_start_cv = cast(Any, OnceInterruptingCV(worker._hierarchical_start_cv))

        worker._abandon_unsettled_run(handle, str(cancellation_error), cancellation_error)

        assert handle._terminal
        assert not handle._wait_in_progress
        assert isinstance(handle._error, RuntimeError)
        assert str(handle._error) == str(cancellation_error)
        assert handle._error.__cause__ is cancellation_error
        assert worker._ordered_cleanup_error is handle._error
        assert handle._keepalive is not None
        assert handle not in worker._accepted_run_handles
        assert worker._abandoned_run_handles == [handle]

    def test_run_finalization_releases_only_its_resources(self, monkeypatch):
        class SlotRef:
            def __init__(self):
                self.releases = 0

            def _release_slot_ref(self):
                self.releases += 1

        class FakeInstance:
            def __init__(self, resource_id):
                self.provider_resource_id = resource_id
                self._close_attempted = False
                self._state = worker_mod.RegionInstanceState.LIVE
                self._cleanup_error = None
                self._ever_live = True
                self._provider_release_committed = False
                self._data_plane_error = None

            def _retains_cleanup_only_reachability(self):
                return False

            def _close_owned(self, *, poison_on_error):
                self._close_attempted = True
                self._state = worker_mod.RegionInstanceState.CLOSED
                self._provider_release_committed = True

        class NativeWorker:
            def __init__(self):
                self.released_regions = []

            def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
                return _native_control_payload(self.released_regions, worker_id, payload)

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def __init__(self):
                self.released_runs = []

            def _release_run(self, run_id):
                self.released_runs.append(run_id)

        def domain(name, allocation_id):
            return worker_mod.CommDomainHandle(
                name=name,
                workers=(),
                contexts={},
                allocation_id=allocation_id,
                _release_fn=lambda _handle: None,
            )

        worker = Worker(WorkerSpec(3))
        native_worker = NativeWorker()
        native_orch = NativeOrchestrator()
        worker._worker = cast(Any, native_worker)
        worker._orch = cast(Any, native_orch)

        first = worker_mod._RunResources()
        second = worker_mod._RunResources()
        first_ref, second_ref = SlotRef(), SlotRef()
        first_instance, second_instance = FakeInstance(11), FakeInstance(22)
        first_live, second_live = domain("first-live", 1), domain("second-live", 2)
        first_pending, second_pending = domain("first-pending", 3), domain("second-pending", 4)
        first.remote_slot_refs.append(cast(Any, first_ref))
        second.remote_slot_refs.append(cast(Any, second_ref))
        first.worker_chip_orch_comm_host_buffers[0x1000] = 64
        second.worker_chip_orch_comm_host_buffers[0x2000] = 128
        first.live_domains[first_live.name] = first_live
        second.live_domains[second_live.name] = second_live
        first.pending_release_domains.append(first_pending)
        second.pending_release_domains.append(second_pending)
        worker._region_instance_registry.track(cast(Any, first_instance), first)
        worker._region_instance_registry.track(cast(Any, second_instance), second)
        worker._live_domains.update({first_live.name: first_live, second_live.name: second_live})

        released_domains = []

        def release_domain_now(handle):
            released_domains.append(handle)
            if worker._live_domains.get(handle.name) is handle:
                worker._live_domains.pop(handle.name)

        monkeypatch.setattr(worker, "_release_domain_now", release_domain_now)
        first_handle = RunHandle(worker, 1, (), first)
        second_handle = RunHandle(worker, 2, (), second)
        worker._accepted_run_handles.update({first_handle, second_handle})

        assert worker._finalize_run_handle(first_handle, 1, None) is None

        assert first_ref.releases == 1
        assert second_ref.releases == 0
        assert native_worker.released_regions == []
        assert first_instance._state is worker_mod.RegionInstanceState.CLOSED
        assert second_instance._state is worker_mod.RegionInstanceState.LIVE
        assert first_instance not in worker._region_instance_registry._instances.values()
        assert second_instance in worker._region_instance_registry._instances.values()
        assert first.worker_chip_orch_comm_host_buffers == {}
        assert second.worker_chip_orch_comm_host_buffers == {0x2000: 128}
        assert released_domains == [first_pending, first_live]
        assert first_pending.freed and first_live.freed
        assert not second_pending.freed and not second_live.freed
        assert worker._live_domains == {second_live.name: second_live}
        assert native_orch.released_runs == [1]
        assert worker._accepted_run_handles == {second_handle}

    def test_region_mapping_failure_still_releases_child_and_poisons_successor(self):
        mapping_error = KeyboardInterrupt("mapping close")
        release_error = SystemExit("child release")

        class FakeInstance:
            def __init__(self):
                self._close_attempted = False
                self._state = worker_mod.RegionInstanceState.LIVE
                self._cleanup_error = None
                self._ever_live = True
                self._provider_release_committed = False

            def _retains_cleanup_only_reachability(self):
                return False

            def _close_owned(self, *, poison_on_error):
                self._close_attempted = True
                native_worker.released_regions.append((0, 11))
                self._provider_release_committed = True
                self._state = worker_mod.RegionInstanceState.CLOSE_FAILED
                if poison_on_error:
                    worker._record_unreclaimable(
                        "close_worker_chip_region: region 11 on worker 0 could not be "
                        "fully reclaimed; no further work is admitted",
                        mapping_error,
                    )
                raise mapping_error

        class NativeWorker:
            def __init__(self):
                self.released_regions = []

            def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
                result = _native_control_payload(self.released_regions, worker_id, payload)
                raise release_error
                return result

        class NativeOrchestrator:
            def _cancel_wait_any(self):
                pass

            def _release_run(self, run_id):
                raise AssertionError(f"ambiguous run {run_id} must stay owned until tree teardown")

        worker = Worker(WorkerSpec(3))
        native_worker = NativeWorker()
        worker._worker = cast(Any, native_worker)
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        resources.requires_ordered_cleanup = True
        instance = FakeInstance()
        worker._region_instance_registry.track(cast(Any, instance), resources)
        handle = RunHandle(worker, 1, (), resources)
        worker._accepted_run_handles.add(handle)

        assert worker._finalize_run_handle(handle, 1, None) is mapping_error

        assert native_worker.released_regions == [(0, 11)]
        assert instance._state is worker_mod.RegionInstanceState.CLOSE_FAILED
        assert worker._region_instance_registry._instances == {}
        assert worker._ordered_cleanup_error is not None
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")

    def test_domain_released_after_its_run_retired_is_freed_inline(self):
        """A late release has no fence left to defer behind, so it frees now.

        Both deferred paths are closed to it: the run's queue is never drained
        again, and _release_domain_handle has already dropped the handle from
        _live_domains, so close()'s live sweep cannot reach it either.
        """
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        worker._orch = cast(Any, type("FakeOrch", (), {"_release_run": lambda self, run_id: None})())

        freed: list[str] = []

        def release_now(handle):
            freed.append(handle.name)
            if worker._live_domains.get(handle.name) is handle:
                worker._live_domains.pop(handle.name)

        worker._release_domain_now = cast(Any, release_now)

        resources = worker_mod._RunResources()
        late = worker_mod.CommDomainHandle(
            name="late",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
        )
        resources.live_domains[late.name] = late
        worker._live_domains[late.name] = late

        handle = RunHandle(worker, 1, (), resources)
        worker._accepted_run_handles.add(handle)
        assert worker._finalize_run_handle(handle, 1, None) is None
        assert freed == ["late"], "a domain still live at its run's fence is swept there"

        second = worker_mod.CommDomainHandle(
            name="later",
            workers=(),
            contexts={},
            allocation_id=2,
            _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
        )
        resources.live_domains[second.name] = second
        worker._live_domains[second.name] = second

        second.release()

        assert freed == ["late", "later"]
        assert second.freed
        assert resources.pending_release_domains == []

    def test_interrupted_domain_queue_publication_keeps_live_owners(self):
        interrupt = KeyboardInterrupt("pending-domain publication")

        class InterruptingList(list):
            def append(self, value):
                raise interrupt

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        resources = worker_mod._RunResources()
        resources.pending_release_domains = cast(Any, InterruptingList())
        handle = worker_mod.CommDomainHandle(
            name="owned",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
        )
        resources.live_domains[handle.name] = handle
        worker._live_domains[handle.name] = handle

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.release()

        assert caught.value is interrupt
        assert handle.released
        assert resources.live_domains == {handle.name: handle}
        assert worker._live_domains == {handle.name: handle}
        assert resources.pending_release_domains == []

    def test_interrupted_post_fence_domain_free_keeps_live_owners(self):
        interrupt = KeyboardInterrupt("post-fence domain free")
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        resources = worker_mod._RunResources(retired=True)
        handle = worker_mod.CommDomainHandle(
            name="owned",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
        )
        resources.live_domains[handle.name] = handle
        worker._live_domains[handle.name] = handle
        worker._free_domain_after_fence = cast(Any, lambda _handle: (_ for _ in ()).throw(interrupt))

        with pytest.raises(KeyboardInterrupt) as caught:
            handle.release()

        assert caught.value is interrupt
        assert handle.released
        assert resources.live_domains == {handle.name: handle}
        assert worker._live_domains == {} and not worker._cleanup_journal.empty
        assert resources.pending_release_domains == []
        worker._worker = None
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert not handle.freed and not worker._cleanup_journal.empty
        assert worker._worker is None and not worker._chip_pids and not worker._chip_shms

    def test_pending_domain_drain_does_not_clear_unclaimed_owners(self):
        class NoClearList(list):
            def clear(self):
                raise AssertionError("pending owners must stay published until backend success")

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        resources = worker_mod._RunResources()
        handle = worker_mod.CommDomainHandle(
            name="pending",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released: None,
        )
        handle._released = True
        resources.pending_release_domains = cast(Any, NoClearList([handle]))
        freed = []

        def free_domain(pending):
            freed.append(pending)
            pending._freed = True

        worker._free_domain_after_fence = cast(Any, free_domain)

        worker._execute_pending_domain_releases(resources)

        assert freed == [handle]
        assert resources.pending_release_domains == []

    def test_failed_pending_domain_drain_retains_its_claim(self):
        interrupt = KeyboardInterrupt("pending domain free")
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        resources = worker_mod._RunResources()
        handle = worker_mod.CommDomainHandle(
            name="pending",
            workers=(),
            contexts={},
            allocation_id=1,
            _release_fn=lambda released: None,
        )
        handle._released = True
        resources.pending_release_domains.append(handle)
        worker._free_domain_after_fence = cast(Any, lambda _handle: (_ for _ in ()).throw(interrupt))

        with pytest.raises(KeyboardInterrupt) as caught:
            worker._execute_pending_domain_releases(resources)

        assert caught.value is interrupt
        assert resources.pending_release_domains == [handle]

    def test_domain_free_outcome_precedes_caller_interrupt(self, monkeypatch):
        interrupt = KeyboardInterrupt("after isolated domain free")
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        handle = worker_mod.CommDomainHandle(
            name="domain",
            workers=(),
            contexts={},
            allocation_id=7,
            _release_fn=lambda released: None,
        )
        backend_calls = []
        worker._release_domain_claimed = cast(Any, lambda claimed: backend_calls.append(claimed.allocation_id))

        def interrupt_after_target(items, target, **kwargs):
            for item in items:
                target(item)
            raise interrupt

        monkeypatch.setattr(worker_mod, "_start_and_join_threads", interrupt_after_target)

        with pytest.raises(KeyboardInterrupt) as caught:
            worker._release_domain_now(handle)

        assert caught.value is interrupt
        assert backend_calls == [7]
        assert worker._domain_free_results == {7: None}

        worker._release_domain_now(handle)
        assert backend_calls == [7]

    def test_domain_free_interrupted_before_isolated_admission_is_retryable(self, monkeypatch):
        interrupt = KeyboardInterrupt("before isolated domain free admission")
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        handle = worker_mod.CommDomainHandle(
            name="domain",
            workers=(),
            contexts={},
            allocation_id=7,
            _release_fn=lambda released: None,
        )
        backend_calls: list[int] = []
        worker._release_domain_claimed = cast(Any, lambda claimed: backend_calls.append(claimed.allocation_id))
        real_isolated_call = worker_mod._run_isolated_call
        monkeypatch.setattr(
            worker_mod,
            "_run_isolated_call",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(interrupt),
        )

        with pytest.raises(KeyboardInterrupt) as caught:
            worker._release_domain_now(handle)

        assert caught.value is interrupt
        assert backend_calls == []
        assert 7 not in worker._domain_free_results

        monkeypatch.setattr(worker_mod, "_run_isolated_call", real_isolated_call)
        worker._release_domain_now(handle)

        assert backend_calls == [7]
        assert worker._domain_free_results == {7: None}

    def test_domain_free_publication_failure_never_replays_backend(self):
        publication_error = MemoryError("domain outcome store")

        class InterruptingResults(dict):
            def __init__(self):
                super().__init__()
                self.interrupted = False

            def __setitem__(self, key, value):
                if value is None and not self.interrupted:
                    self.interrupted = True
                    raise publication_error
                super().__setitem__(key, value)

        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        worker._domain_free_results = cast(Any, InterruptingResults())
        handle = worker_mod.CommDomainHandle(
            name="domain",
            workers=(),
            contexts={},
            allocation_id=7,
            _release_fn=lambda released: None,
        )
        backend_calls = []
        worker._release_domain_claimed = cast(Any, lambda claimed: backend_calls.append(claimed.allocation_id))

        with pytest.raises(MemoryError) as caught:
            worker._release_domain_now(handle)

        assert caught.value is publication_error
        assert backend_calls == [7]
        assert isinstance(worker._domain_free_results[7], RuntimeError)

        with pytest.raises(RuntimeError, match="refusing to replay"):
            worker._release_domain_now(handle)
        assert backend_calls == [7]

    def test_domain_released_while_its_run_retires_is_still_freed(self):
        """A release in flight across retirement must not be stranded.

        The window the fence has to close: the deferred queue has already been
        drained for the last time, so a handle appended after that is reachable
        from nothing — the queue is never read again, and the release itself
        popped the handle from ``_live_domains``, blinding ``close()``'s sweep.

        Forced deterministically by parking the fence in its live-domain sweep,
        which holds no lock, while the releasing thread runs to completion.
        """
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        worker._orch = cast(Any, type("FakeOrch", (), {"_release_run": lambda self, run_id: None})())

        freed: list[str] = []

        def release_now(handle):
            freed.append(handle.name)
            if worker._live_domains.get(handle.name) is handle:
                worker._live_domains.pop(handle.name)

        worker._release_domain_now = cast(Any, release_now)

        resources = worker_mod._RunResources()

        def domain(name, allocation_id):
            return worker_mod.CommDomainHandle(
                name=name,
                workers=(),
                contexts={},
                allocation_id=allocation_id,
                _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
            )

        raced = domain("raced", 1)
        # A second domain keeps the sweep branch reachable so the fence parks there.
        swept = domain("swept", 2)
        for handle in (raced, swept):
            resources.live_domains[handle.name] = handle
            worker._live_domains[handle.name] = handle

        in_sweep = threading.Event()
        release_done = threading.Event()
        real_sweep = worker._release_all_live_domains

        def parked_sweep(res=None, **kwargs):
            in_sweep.set()
            assert release_done.wait(5.0), "releasing thread did not finish"
            real_sweep(res, **kwargs)

        worker._release_all_live_domains = cast(Any, parked_sweep)

        def do_release():
            assert in_sweep.wait(5.0), "fence never reached its sweep"
            raced.release()
            release_done.set()

        releaser = threading.Thread(target=do_release)
        releaser.start()
        try:
            handle = RunHandle(worker, 1, (), resources)
            worker._accepted_run_handles.add(handle)
            assert worker._finalize_run_handle(handle, 1, None) is None
        finally:
            releaser.join(5.0)

        assert not releaser.is_alive()
        assert raced.freed, "a release racing retirement was stranded on a drained queue"
        assert swept.freed
        assert resources.pending_release_domains == []
        assert freed.count("raced") == 1, f"raced domain freed more than once: {freed}"

    @staticmethod
    def _gated_domain_worker(worker, target_id, outcome=None):
        """Park `worker`'s backend release for `target_id`; optionally raise."""
        entered: list[int] = []
        in_backend = threading.Event()
        let_go = threading.Event()

        def gated(handle):
            entered.append(handle.allocation_id)
            if handle.allocation_id == target_id:
                in_backend.set()
                let_go.wait(10.0)
                if outcome is not None:
                    raise outcome

        worker._release_domain_claimed = cast(Any, gated)
        return entered, in_backend, let_go

    def _retired_domain(self, worker, resources, name, allocation_id):
        handle = worker_mod.CommDomainHandle(
            name=name,
            workers=(),
            contexts={},
            allocation_id=allocation_id,
            _release_fn=lambda released, owner=resources: worker._release_domain_handle(released, owner),
        )
        worker._live_domains[name] = handle
        return handle

    def test_sweep_and_post_fence_release_free_a_domain_once(self):
        """Two paths reaching one handle must not both drive the backend free.

        The dangerous order is release-then-sweep: ``release()`` wins the
        ``_released`` flag, so the sweep — still holding the handle in the
        snapshot it took earlier — skips setting that flag and goes straight to
        the backend call the release is already making. (Sweep-then-release is
        already safe: the sweep sets ``_released`` before freeing, which makes
        the later ``release()`` a no-op.)
        """
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        entered, in_backend, let_go = self._gated_domain_worker(worker, target_id=7)

        resources = worker_mod._RunResources()
        resources.retired = True  # the owning run's fence has already passed
        contested = self._retired_domain(worker, resources, "contested", 7)

        releaser = threading.Thread(target=contested.release)
        releaser.start()
        try:
            assert in_backend.wait(5.0), "release never reached the backend"
            # The sweep's snapshot still holds `contested`; it must not free it
            # a second time.
            sweeper = threading.Thread(target=worker._release_all_live_domains)
            sweeper.start()
            let_go.set()
            sweeper.join(5.0)
            assert not sweeper.is_alive()
        finally:
            let_go.set()
            releaser.join(5.0)

        assert entered.count(7) == 1, f"allocation 7 was released {entered.count(7)} times"
        assert contested.freed

    def test_second_domain_release_waits_for_the_first(self):
        """A second caller blocks until the owner's backend call returns.

        Returning early would let the caller mark the handle freed, drop it
        from ``_live_domains`` and — on the ``close()`` path — tear down the
        mailboxes the in-flight release is still using, which is exactly what
        ``close()`` orders its domain sweep before ``_worker.close()`` to avoid.
        """
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        entered, in_backend, let_go = self._gated_domain_worker(worker, target_id=7)
        second_waiting = threading.Event()
        worker._domain_free_mu = _ObservedLock(worker._domain_free_mu, second_waiting)  # noqa: SLF001

        resources = worker_mod._RunResources()
        contested = self._retired_domain(worker, resources, "contested", 7)

        owner = threading.Thread(target=worker._release_domain_now, args=(contested,))
        second_done = threading.Event()

        def second_caller():
            worker._release_domain_now(contested)
            second_done.set()

        second = threading.Thread(target=second_caller)
        owner.start()
        try:
            assert in_backend.wait(5.0), "owner never reached the backend"
            assert not contested.freed, "freed must stay false while the backend call is in flight"
            second.start()
            assert second_waiting.wait(5.0)
            assert not second_done.is_set(), "the second caller returned while the owner was still releasing"
            assert not contested.freed
        finally:
            let_go.set()
            owner.join(5.0)
            second.join(5.0)

        assert second_done.is_set()
        assert entered.count(7) == 1, f"allocation 7 reached the backend {entered.count(7)} times"

    def test_failed_domain_release_is_replayed_to_a_second_caller(self):
        """The owner's failure reaches every later caller, so no path reports
        success for an allocation whose backend release did not happen.

        Failed releases remain journal-owned while close drains the tree;
        later callers must still observe the same failure.
        """
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        boom = RuntimeError("backend release failed")
        entered, in_backend, let_go = self._gated_domain_worker(worker, target_id=7, outcome=boom)
        let_go.set()

        resources = worker_mod._RunResources()
        contested = self._retired_domain(worker, resources, "contested", 7)

        with pytest.raises(RuntimeError, match="backend release failed"):
            worker._release_domain_now(contested)
        assert in_backend.is_set()
        assert not contested.freed

        worker._release_all_live_domains()
        assert not contested.freed, "a failed release must not be reported as freed"
        assert "contested" not in worker._live_domains and not worker._cleanup_journal.empty
        replacement = self._retired_domain(worker, resources, "contested", 8)
        with pytest.raises(RuntimeError, match="backend release failed"):
            worker._free_domain_after_fence(contested)
        assert worker._live_domains["contested"] is replacement
        error = worker._cleanup_journal.drive_kinds({"domain-retirement"})
        assert isinstance(error, RuntimeError) and "unconfirmed" in str(error)
        assert not contested.freed and not worker._cleanup_journal.empty and entered == [7]

    def test_domain_release_marker_cleanup_error_marks_freed_and_never_replays_free(self):
        worker = Worker(WorkerSpec(3))
        worker._config = {"platform": "a5"}
        calls: dict[int, int] = {0: 0, 1: 0}
        ccu_bindings: dict[int, tuple[int, int]] = {11: (7, 0)}
        ccu_contexts: dict[str, tuple[int, int]] = {"ctx": (0, 7)}

        class FakeChipWorker:
            def __init__(self, chip_idx: int) -> None:
                self._chip_idx = chip_idx

            def comm_release_domain_windows(self, _handle: int, allocation_id: int, _n: int, _rank: int) -> None:
                calls[self._chip_idx] += 1
                if self._chip_idx == 0:
                    raise CommMarkerCleanupError(
                        f"comm_release_domain_windows marker cleanup failed with code -9 (alloc={allocation_id})"
                    )

            def comm_abort_domain_windows(self, *_args: Any) -> None:
                raise AssertionError("abort path must not run for published release")

        class FakeControlWorker:
            def control_release_domain(self, chip_idx: int, req_name: str) -> None:
                frame = bytearray(worker_mod._OFF_ARGS + worker_mod._CTRL_SHM_NAME_BYTES)
                encoded = req_name.encode("utf-8") + b"\x00"
                frame[worker_mod._OFF_ARGS : worker_mod._OFF_ARGS + len(encoded)] = encoded
                released, err = worker_mod._handle_ctrl_release_domain(
                    cast(Any, FakeChipWorker(chip_idx)),
                    memoryview(frame),
                    base_comm_handle=1234,
                )
                for reg, binding in tuple(ccu_bindings.items()):
                    if binding[0] == released:
                        del ccu_bindings[reg]
                for key, (_, alloc) in tuple(ccu_contexts.items()):
                    if alloc == released:
                        del ccu_contexts[key]
                if err is not None:
                    raise err

        fences = []
        worker._orch = cast(Any, SimpleNamespace(_set_comm_execution_fence=lambda *args: fences.append(args)))
        worker._worker = cast(Any, FakeControlWorker())
        handle = worker_mod.CommDomainHandle(
            name="marker-fail",
            workers=(0, 1),
            contexts={},
            allocation_id=7,
            _domain_size=2,
            _domain_ranks={0: 0, 1: 1},
            _release_fn=lambda _released: None,
        )
        worker._live_domains["marker-fail"] = handle

        with pytest.raises(worker_mod._DomainReleaseMarkerCleanupError, match="-9"):
            worker._free_domain_without_active_uses(handle)
        assert handle.freed is True
        assert "marker-fail" not in worker._live_domains
        assert ccu_bindings == {} and ccu_contexts == {}
        assert calls == {0: 1, 1: 1}
        with pytest.raises(worker_mod._DomainAdmissionStopped):
            worker._check_domain_allocation_admission()

        worker._defer_domain_retirement(handle)
        assert worker._ordered_cleanup_error is None
        assert worker._cleanup_journal.drive_kinds({"domain-retirement"}) is None

        with pytest.raises(worker_mod._DomainReleaseMarkerCleanupError, match="-9"):
            worker._release_domain_now(handle)
        assert calls == {0: 1, 1: 1}
        assert worker._free_domain_without_active_uses(handle) is True
        assert calls == {0: 1, 1: 1}

        worker_close = Worker(WorkerSpec(3))
        worker_close._config = {"platform": "a5"}
        worker_close._worker = cast(Any, FakeControlWorker())
        worker_close._orch = worker._orch
        handle_close = worker_mod.CommDomainHandle(
            name="marker-fail-close",
            workers=(0, 1),
            contexts={},
            allocation_id=8,
            _domain_size=2,
            _domain_ranks={0: 0, 1: 1},
            _release_fn=lambda _released: None,
        )
        worker_close._live_domains["marker-fail-close"] = handle_close
        worker_close._release_all_live_domains()
        assert handle_close.freed is True
        assert "marker-fail-close" not in worker_close._live_domains
        assert worker_close._ordered_cleanup_error is None
        assert worker_close._cleanup_journal.drive_kinds({"domain-retirement"}) is None
        marker_err = worker_close._cleanup_journal.drive_kinds({"domain-marker-cleanup"})
        assert isinstance(marker_err, worker_mod._DomainReleaseMarkerCleanupError)
        assert worker_close._cleanup_journal.drive_kinds({"domain-marker-cleanup"}) is None
        assert calls == {0: 2, 1: 2}
        assert fences == [(7, False), (8, False)]

    @pytest.mark.parametrize("outcome", ["reclaimed", "markers", "unconfirmed"])
    def test_native_mpi_release_lost_reply_uses_published_outcome_without_replaying(self, outcome):
        worker = Worker(WorkerSpec(3))
        worker._mpi_direct_worker_ids = [0]
        calls = []

        def release(_comm, allocation, _size, _rank):
            calls.append(allocation)
            if outcome == "markers":
                raise CommMarkerCleanupError("marker cleanup failed")
            if outcome == "unconfirmed":
                raise RuntimeError("backend failed")

        def control(_worker_id, _command, payload, **_kwargs):
            chip = SimpleNamespace(comm_release_domain_windows=release)
            with contextlib.suppress(RuntimeError):
                worker_mod._release_native_windows(chip, payload.decode(), 1)
            raise RuntimeError("lost MPI reply")

        worker._worker = cast(Any, SimpleNamespace(remote_domain_control=control))
        handle = worker_mod.CommDomainHandle(
            name="mpi-release",
            workers=(0,),
            contexts={},
            allocation_id=7,
            _domain_size=1,
            _domain_ranks={0: 0},
            _release_fn=lambda _released: None,
        )
        worker._live_domains[handle.name] = handle
        if outcome == "reclaimed":
            worker._free_domain_without_active_uses(handle)
            worker._check_domain_allocation_admission()
            assert worker._ordered_cleanup_error is None
        elif outcome == "markers":
            with pytest.raises(worker_mod._DomainReleaseMarkerCleanupError):
                worker._free_domain_without_active_uses(handle)
        else:
            with pytest.raises(RuntimeError, match="lost MPI reply"):
                worker._free_domain_without_active_uses(handle)
            with pytest.raises(worker_mod._DomainAdmissionStopped):
                worker._check_domain_allocation_admission()
        assert handle.freed == (outcome != "unconfirmed")
        worker._cleanup_journal.drive_kinds({"domain-retirement"})
        assert calls == [7]

    def test_domain_release_mixed_marker_cleanup_and_unconfirmed_or_missing_reply_stays_unfreed(self):
        for case in ("unconfirmed", "missing_reply"):
            worker = Worker(WorkerSpec(3))
            worker._config = {"platform": "a5"}
            calls: dict[int, int] = {0: 0, 1: 0}

            class FakeMixedControlWorker:
                def control_release_domain(self, chip_idx: int, req_name: str) -> None:
                    calls[chip_idx] += 1
                    if chip_idx == 1:
                        if case == "missing_reply":
                            raise RuntimeError("child process exited before writing release status")
                        shm = SharedMemory(name=req_name)
                        try:
                            assert shm.buf is not None
                            struct.pack_into(
                                "<I",
                                shm.buf,
                                worker_mod._DOMAIN_RELEASE_STATUS_OFFSET,
                                worker_mod._DOMAIN_RELEASE_STATUS_UNCONFIRMED,
                            )
                        finally:
                            shm.close()
                        raise RuntimeError("communication resource reclamation is unconfirmed")
                    shm = SharedMemory(name=req_name)
                    try:
                        assert shm.buf is not None
                        struct.pack_into(
                            "<I",
                            shm.buf,
                            worker_mod._DOMAIN_RELEASE_STATUS_OFFSET,
                            worker_mod._DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED,
                        )
                    finally:
                        shm.close()
                    raise CommMarkerCleanupError("marker cleanup failed with code -9")

            worker._worker = cast(Any, FakeMixedControlWorker())
            handle = worker_mod.CommDomainHandle(
                name=f"mixed-{case}",
                workers=(0, 1),
                contexts={},
                allocation_id=9,
                _domain_size=2,
                _domain_ranks={0: 0, 1: 1},
                _release_fn=lambda _released: None,
            )
            worker._live_domains[handle.name] = handle

            with pytest.raises(RuntimeError) as caught:
                worker._free_domain_without_active_uses(handle)
            assert not isinstance(caught.value, worker_mod._DomainReleaseMarkerCleanupError)
            assert handle.freed is False
            assert worker._ordered_cleanup_error is not None
            err = worker._cleanup_journal.drive_kinds({"domain-retirement"})
            assert isinstance(err, RuntimeError) and "window reclamation is unconfirmed" in str(err)
            assert calls == {0: 1, 1: 1}

            with pytest.raises(RuntimeError):
                worker._release_domain_now(handle)
            assert calls == {0: 1, 1: 1}
            assert handle.freed is False

    def test_domain_release_child_exit_before_control_done_preserves_error_and_never_replays(self):
        for case in ("exit_before_status", "exit_after_status_before_control_done"):
            worker = Worker(WorkerSpec(3))
            worker._config = {"platform": "a5"}
            calls: dict[int, int] = {0: 0, 1: 0}

            class FakeExitingControlWorker:
                def control_release_domain(self, chip_idx: int, req_name: str) -> None:
                    calls[chip_idx] += 1
                    shm = SharedMemory(name=req_name)
                    try:
                        assert shm.buf is not None
                        if chip_idx == 1:
                            struct.pack_into(
                                "<I",
                                shm.buf,
                                worker_mod._DOMAIN_RELEASE_STATUS_OFFSET,
                                worker_mod._DOMAIN_RELEASE_STATUS_RECLAIMED,
                            )
                            return
                        if case == "exit_after_status_before_control_done":
                            struct.pack_into(
                                "<I",
                                shm.buf,
                                worker_mod._DOMAIN_RELEASE_STATUS_OFFSET,
                                worker_mod._DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED,
                            )
                    finally:
                        shm.close()
                    raise RuntimeError("control_release_domain: child process exited before CONTROL_DONE")

            worker._worker = cast(Any, FakeExitingControlWorker())
            handle = worker_mod.CommDomainHandle(
                name=f"exit-{case}",
                workers=(0, 1),
                contexts={},
                allocation_id=10,
                _domain_size=2,
                _domain_ranks={0: 0, 1: 1},
                _release_fn=lambda _released: None,
            )
            worker._live_domains[handle.name] = handle

            with pytest.raises(RuntimeError, match="child process exited before CONTROL_DONE") as caught:
                worker._free_domain_without_active_uses(handle)
            assert not isinstance(caught.value, worker_mod._DomainReleaseMarkerCleanupError)
            assert handle.freed is False
            assert worker._ordered_cleanup_error is not None
            err = worker._cleanup_journal.drive_kinds({"domain-retirement"})
            assert isinstance(err, RuntimeError) and "window reclamation is unconfirmed" in str(err)
            assert calls == {0: 1, 1: 1}

            with pytest.raises(RuntimeError, match="child process exited before CONTROL_DONE"):
                worker._release_domain_now(handle)
            assert calls == {0: 1, 1: 1}
            assert handle.freed is False

            # Closing live domains must also observe the cached error without replaying physical release.
            worker._live_domains[handle.name] = handle
            worker._release_all_live_domains()
            assert calls == {0: 1, 1: 1}
            assert handle.freed is False

    def test_allocate_domain_outside_graph_construction_is_rejected(self):
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        assert worker._building_run_resources is None

        with pytest.raises(RuntimeError, match="graph is being built"):
            worker._allocate_domain(name="d", config=DomainConfig.capture((0,), 4096, (), False, ()))


# ---------------------------------------------------------------------------
# Test: conditional serial degradation
#
# The whole-run FIFO orders tasks. It cannot order a run's *cleanup*, which
# happens after the native fence and reaches a child through mailbox control
# rather than a TaskSlot. A run that acquires device-touching cleanup therefore
# degrades this worker to depth one for exactly that run; runs that only
# dispatch tasks keep the full pipeline depth.
# ---------------------------------------------------------------------------


class TestOrderedCleanupDegradation:
    @staticmethod
    def _worker():
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        return worker

    def _accepted(self, worker, *, bears_cleanup: bool):
        resources = worker_mod._RunResources()
        resources.requires_ordered_cleanup = bears_cleanup
        handle = RunHandle(worker, 1, (), resources)
        worker._accepted_run_handles.add(handle)
        return handle, resources

    def test_only_device_touching_resources_make_a_run_cleanup_bearing(self):
        """The sticky flag is set where teardown reaches a child, and nowhere else.

        Marking every control-using run would drag a run that merely mallocs
        down to depth one, which is the overlap the pipeline exists to buy.
        """
        worker = self._worker()

        # A CommDomain: its release drives CTRL_RELEASE_DOMAIN on every member.
        resources = worker_mod._RunResources()
        assert not resources.requires_ordered_cleanup
        handle = worker_mod.CommDomainHandle(
            name="d", workers=(), contexts={}, allocation_id=1, _release_fn=lambda released: None
        )
        resources.live_domains[handle.name] = handle
        resources.requires_ordered_cleanup = True  # set by _allocate_domain at this point
        assert resources.requires_ordered_cleanup

        # A remote slot reference: releasing it is an RPC to the owning worker.
        # `create_worker_chip_queue` is not a fourth set-point — it builds its region
        # through `create_worker_chip_region`, and inherits the flag from there.
        remote = worker_mod._RunResources()
        worker._building_run_resources = remote
        ref = cast(Any, object())
        worker._adopt_remote_slot_refs([ref])
        assert remote.requires_ordered_cleanup
        assert remote.remote_slot_refs == [ref]

        # Adopting nothing is not an acquisition.
        empty = worker_mod._RunResources()
        worker._building_run_resources = empty
        worker._adopt_remote_slot_refs([])
        assert not empty.requires_ordered_cleanup

    def test_a_task_only_run_does_not_block_the_next_submission(self):
        worker = self._worker()
        self._accepted(worker, bears_cleanup=False)
        assert worker._cleanup_bearing_predecessor() is None

    def test_a_cleanup_bearing_run_blocks_until_its_cleanup_is_published(self):
        worker = self._worker()
        handle, _ = self._accepted(worker, bears_cleanup=True)
        assert worker._cleanup_bearing_predecessor() is handle

        handle._cleanup_published = True
        assert worker._cleanup_bearing_predecessor() is None

    def test_a_fired_native_fence_does_not_release_the_successor(self):
        """`done` is the device draining; it is not the cleanup boundary.

        A successor keyed on the native answer would be admitted while the
        CommDomain / L3-L2 / remote-slot teardown is still outstanding.
        """
        worker = self._worker()
        handle, _ = self._accepted(worker, bears_cleanup=True)
        with handle._cv:
            handle._terminal = True
        assert handle.done
        assert not handle._cleanup_published

        assert worker._cleanup_bearing_predecessor() is handle

    def test_a_failed_task_does_not_poison_the_worker(self):
        """A kernel that failed says nothing about whether cleanup succeeded.

        Merging the two would shut a worker permanently for an ordinary task
        error, and there is no reopening it.
        """
        worker = self._worker()
        handle, _ = self._accepted(worker, bears_cleanup=True)
        worker._orch = cast(Any, _StubOrch())

        native = RuntimeError("kernel failed")
        assert worker._finalize_run_handle(handle, 1, native) is native
        assert worker._ordered_cleanup_error is None
        assert handle._cleanup_published
        assert handle not in worker._accepted_run_handles
        worker._require_no_ordered_cleanup_failure("submit")  # admits

    def test_a_failed_cleanup_poisons_the_worker_and_refuses_admission(self):
        worker = self._worker()
        handle, resources = self._accepted(worker, bears_cleanup=True)
        worker._orch = cast(Any, _StubOrch())
        boom = RuntimeError("domain release failed")

        def failing_release(res, **_kwargs):
            raise boom

        worker._release_all_live_domains = cast(Any, failing_release)
        resources.live_domains["d"] = cast(Any, object())

        assert worker._finalize_run_handle(handle, 1, None) is boom
        assert worker._ordered_cleanup_error is boom
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")

    def test_the_poison_is_published_before_the_handle_is_dropped(self):
        """Ordering, not just outcome.

        A submitter that saw neither — handle already gone, poison not yet set
        — would find no cleanup-bearing predecessor and no reason to refuse,
        and would be admitted on top of unreclaimed device state.
        """
        worker = self._worker()
        handle, resources = self._accepted(worker, bears_cleanup=True)
        worker._orch = cast(Any, _StubOrch())
        observed: list[tuple[bool, bool]] = []

        def watching_discard(item):
            observed.append((worker._ordered_cleanup_error is not None, item._cleanup_published))

        worker._accepted_run_handles = cast(Any, _WatchedSet(worker._accepted_run_handles, watching_discard))
        resources.live_domains["d"] = cast(Any, object())
        worker._release_all_live_domains = cast(Any, _raiser(RuntimeError("cleanup failed")))

        worker._finalize_run_handle(handle, 1, None)
        assert observed == [(True, True)], "the handle was dropped before its poison was visible"

    def test_a_submission_waiting_on_cleanup_cannot_bypass_its_poison(self):
        """The lease-time check cannot have seen a poison this call just waited on.

        Two submissions can both pass native admission before either reaches
        the serializer, so the refusal is re-tested under `_submit_mu`, after
        the handoff wait.
        """
        worker = self._worker()
        handle, _ = self._accepted(worker, bears_cleanup=True)
        boom = RuntimeError("cleanup failed")

        def handoff():
            # Whoever ran the cleanup published the poison before dropping the
            # handle; this waiter only has to let the check see it.
            worker._ordered_cleanup_error = boom
            handle._cleanup_published = True
            worker._accepted_run_handles.discard(handle)

        handle._wait_for_handoff = cast(Any, handoff)
        worker._submit_l3_locked = cast(Any, _raiser(AssertionError("admitted on top of a failed cleanup")))

        with pytest.raises(RuntimeError, match="no further work is admitted") as excinfo:
            worker._submit_locked(lambda *a: None, None, None)
        assert excinfo.value.__cause__ is boom


class TestDirectControlOrdering:
    """`malloc` / `free` / `copy_*` / `committed_device_memory` / domain and
    region creation / every `remote_*` buffer call reach a child directly
    rather than through a TaskSlot, so the ready-queue FIFO does not order
    them. Two boundaries close that: control issued inside a run waits for that
    run to hold the FIFO head, and control issued outside every run reserves
    the worker for the whole call.
    """

    _ONE_CHIP = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])

    @staticmethod
    def _orch(worker):
        """Wire a worker that can reach a child: a native Worker to drive the call and a
        native Orchestrator to assert the whole-run fence on.

        `device_memory` range-checks `worker_id` against `_chip_shms` and takes an
        operation lease, so the worker must look like a READY L3 with one mailbox per chip.
        """
        from unittest.mock import MagicMock  # noqa: PLC0415

        from simpler.orchestrator import Orchestrator  # noqa: PLC0415

        native_worker = MagicMock()
        native_worker.malloc.return_value = 0x1000
        worker._worker = cast(Any, native_worker)
        worker._chip_shms = cast(Any, [object() for _ in worker.topology.workers])
        worker._lifecycle = worker_mod._Lifecycle.READY

        native = MagicMock()
        native.malloc = native_worker.malloc
        orch = Orchestrator(native, worker)
        worker._orch = cast(Any, orch)
        return orch, native

    @staticmethod
    def _alloc(worker):
        return worker.device_memory(worker_id=0).malloc(64)

    @pytest.mark.parametrize("admission_fails", [False, True])
    def test_control_inside_a_run_passes_admission_before_malloc(self, admission_fails):
        worker = Worker(self._ONE_CHIP)
        _, native = self._orch(worker)

        def await_admission(run_id):
            assert run_id == 7
            native.malloc.assert_not_called()
            if admission_fails:
                raise RuntimeError("admission failed")

        native.await_run_admission.side_effect = await_admission

        with orch_mod._callback_run(7, worker):
            if admission_fails:
                with pytest.raises(RuntimeError, match="admission failed"):
                    self._alloc(worker)
                native.malloc.assert_not_called()
            else:
                self._alloc(worker)
                native.malloc.assert_called_once()
        native.await_run_admission.assert_called_once_with(7)

    def test_control_after_a_task_submission_in_the_same_run_is_refused(self):
        """A task travels the ready queue and control travels the mailbox.

        Their order is undefined, and two such pairs on different chips can
        each hold the mailbox the other is waiting for.
        """
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            self._alloc(worker)  # before any submit: fine
            orch_mod._admit_task_submission(worker)
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                self._alloc(worker)
        assert native.malloc.call_count == 1

    def test_caught_submit_validation_failure_does_not_forbid_later_control(self):
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            with pytest.raises(TypeError, match="expects a CallableHandle"):
                orch.submit_sub(object())
            self._alloc(worker)

        native.submit_sub.assert_not_called()
        native.malloc.assert_called_once()

    def test_native_submit_attempt_forbids_later_control_even_when_it_raises(self):
        worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")]))
        handle = worker.register(lambda args: None, kind="sub")
        orch, native = self._orch(worker)
        native.submit_sub.side_effect = RuntimeError("native submit failed")

        with orch_mod._callback_run(7, worker):
            with pytest.raises(RuntimeError, match="native submit failed"):
                orch.submit_sub(handle)
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                self._alloc(worker)

        native.submit_sub.assert_called_once()
        native.malloc.assert_not_called()

    def test_each_run_starts_with_no_submissions_of_its_own(self):
        worker = Worker(self._ONE_CHIP)
        orch, _native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            orch_mod._admit_task_submission(worker)
        with orch_mod._callback_run(8, worker):
            self._alloc(worker)

    def test_a_nested_run_restores_its_callers_marker(self):
        """An L4 callback drives its children's runs on its own thread.

        The inner run's context is not the outer one's: it must neither inherit
        the outer submission nor erase it on the way out.
        """
        worker = Worker(self._ONE_CHIP)
        orch, _native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            orch_mod._admit_task_submission(worker)
            with orch_mod._callback_run(8, worker):
                self._alloc(worker)  # the inner run has submitted nothing
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                self._alloc(worker)
        assert orch_mod._callback_frames() == []

    def test_the_reservation_spans_the_call_not_just_the_check(self):
        """A sampled check leaves the command itself outside the decision.

        Between "no run is in flight" and the mailbox write, a submit can be
        admitted and dispatch a task that races it — which is the whole thing
        the check was for. The serializer submission holds is held here too.
        """
        worker = Worker(self._ONE_CHIP)
        orch, _native = self._orch(worker)

        in_control = threading.Event()
        release_control = threading.Event()
        submit_entered = threading.Event()

        def _blocking_native_malloc(*_args):
            in_control.set()
            assert release_control.wait(5.0), "test never released the control call"
            return 0x1000

        cast(Any, worker._worker).malloc = _blocking_native_malloc
        worker._submit_l3_locked = cast(Any, lambda *a: submit_entered.set())

        control = threading.Thread(target=lambda: self._alloc(worker), daemon=True)
        control.start()
        assert in_control.wait(5.0), "the control call never reached the child"
        submit_waiting = threading.Event()
        worker._submit_mu._cv = ObservedCondition(  # noqa: SLF001
            worker._submit_mu._cv,  # noqa: SLF001
            wait_entered=submit_waiting,
        )

        submitter = threading.Thread(target=lambda: worker._submit_locked(lambda *a: None, None, None), daemon=True)
        submitter.start()
        assert submit_waiting.wait(5.0)
        assert not submit_entered.is_set(), "a run was admitted while a control call was still in flight"

        release_control.set()
        control.join(5.0)
        assert submit_entered.wait(5.0), "the submission stayed blocked after the control call finished"
        submitter.join(5.0)

    def test_the_reservation_is_reentrant_within_one_thread(self):
        """One control call can be built out of others — a queue out of a region.

        The serializer it takes is not re-entrant, so the inner call has to
        join the outer reservation rather than deadlock on it.
        """
        worker = Worker(self._ONE_CHIP)
        worker._worker = cast(Any, object())

        with worker._control_reservation("outer"), worker._control_reservation("inner"):
            pass
        # And the reservation is released, not leaked, on the way out.
        with worker._control_reservation("again"):
            pass

    def test_a_run_on_one_worker_does_not_admit_control_on_another(self):
        """A run id names nothing on its own — run 1 exists on every Worker.

        Inside Worker A's run, a call on Worker B is B's business: it must take
        B's own reservation, not wait on whatever B happens to call run 1, and
        certainly not skip B's admission because A has a run open.
        """
        worker_a = Worker(self._ONE_CHIP)
        worker_a._worker = cast(Any, object())
        worker_b = Worker(self._ONE_CHIP)
        worker_b._worker = cast(Any, object())
        orch_b, native_b = self._orch(worker_b)

        # B has its own run 1 in flight — colliding id, unrelated run.
        b_handle = RunHandle(worker_b, 1, (), worker_mod._RunResources())
        worker_b._accepted_run_handles.add(b_handle)

        with orch_mod._callback_run(1, worker_a):
            with pytest.raises(RuntimeError, match="still in flight"):
                self._alloc(worker_b)
        native_b.await_run_admission.assert_not_called()

    def test_a_reservation_on_one_worker_does_not_cover_another(self):
        worker_a = Worker(self._ONE_CHIP)
        worker_a._worker = cast(Any, object())
        worker_b = Worker(self._ONE_CHIP)
        worker_b._worker = cast(Any, object())
        orch_b, _native_b = self._orch(worker_b)

        b_handle = RunHandle(worker_b, 1, (), worker_mod._RunResources())
        worker_b._accepted_run_handles.add(b_handle)

        with worker_a._control_reservation("malloc"):
            with pytest.raises(RuntimeError, match="still in flight"):
                self._alloc(worker_b)

    def test_a_nested_worker_callback_keeps_its_callers_ordering(self):
        """An L4 callback drives its child's run on its own thread.

        The inner frame belongs to the child, so control on the parent still
        finds the parent's frame rather than falling through to a reservation
        the parent's own open callback would deadlock on.
        """
        parent, _, native_parent = TestRemoteControlOrdering._worker()
        child = Worker(self._ONE_CHIP)
        _, native_child = self._orch(child)

        with orch_mod._callback_run(5, parent):
            with orch_mod._callback_run(9, child):
                self._alloc(child)
                parent.remote_malloc(worker=0, nbytes=4)
        native_child.await_run_admission.assert_called_once_with(9)
        native_parent.await_run_admission.assert_called_once_with(5)

    def test_run_owned_control_rechecks_the_sticky_poison(self):
        """A callback can catch a rollback failure and carry on.

        Holding the FIFO head says nothing about whether this worker still has
        reclaimable device state, so the refusal is re-read on every call.
        """
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            self._alloc(worker)
            worker._ordered_cleanup_error = RuntimeError("region rollback leaked")
            with pytest.raises(RuntimeError, match="no further work is admitted"):
                self._alloc(worker)
        assert native.malloc.call_count == 1

    def test_task_submission_rechecks_the_sticky_poison(self):
        """Same reason control does: the callback may have caught the failure.

        A run whose own graph construction leaked device state must not keep
        putting work behind it.
        """
        worker = Worker(self._ONE_CHIP)
        worker._worker = cast(Any, object())
        worker._ordered_cleanup_error = RuntimeError("region rollback leaked")

        with orch_mod._callback_run(7, worker):
            with pytest.raises(RuntimeError, match="no further work is admitted"):
                orch_mod._admit_task_submission(worker)

    def test_owner_less_control_is_refused_after_a_cleanup_failure(self):
        worker = Worker(self._ONE_CHIP)
        orch, _native = self._orch(worker)

        worker._ordered_cleanup_error = RuntimeError("domain release failed")
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            self._alloc(worker)

    @pytest.mark.parametrize("direct_mpi", [False, True], ids=["mailbox", "direct-mpi"])
    def test_memory_query_takes_the_same_ordering_as_a_command(self, direct_mpi):
        """Both accounting entry points take the chip's direct-control admission.

        Answered from behind a run that is still allocating, the number
        describes neither the state before nor the state after.
        """
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)
        if direct_mpi:
            worker._chip_shms = []
            worker._mpi_direct_worker_ids = [0]
        native.committed_device_memory.return_value = 4096

        with orch_mod._callback_run(11, worker):
            assert orch.committed_device_memory(0) == 4096
            assert worker.committed_device_memory(0) == 4096
            orch_mod._admit_task_submission(worker)
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                worker.committed_device_memory(0)
        assert [call.args for call in native.await_run_admission.call_args_list] == [(11,), (11,)]

        handle = RunHandle(worker, 1, (), worker_mod._RunResources())
        worker._accepted_run_handles.add(handle)
        with pytest.raises(RuntimeError, match="still in flight"):
            orch.committed_device_memory(0)
        with pytest.raises(RuntimeError, match="still in flight"):
            worker.committed_device_memory(0)

    def test_device_memory_info_routes_logical_id_and_takes_mailbox_ordering(self):
        worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]))
        orch, native = self._orch(worker)
        expected = SimpleNamespace(free_bytes=1024, total_bytes=2048)
        native.device_memory_info.return_value = expected

        with orch_mod._callback_run(12, worker):
            assert worker.device_memory_info(1) is expected

        native.device_memory_info.assert_called_once_with(1)
        native.await_run_admission.assert_called_once_with(12)

    def test_owner_less_control_is_refused_while_a_run_is_in_flight(self):
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)

        self._alloc(worker)  # quiescent: admitted
        handle = RunHandle(worker, 1, (), worker_mod._RunResources())
        worker._accepted_run_handles.add(handle)

        with pytest.raises(RuntimeError, match="still in flight"):
            self._alloc(worker)
        native.await_run_admission.assert_not_called()

        # A run whose cleanup has been published is no longer in flight, even
        # though nothing removed the handle here.
        handle._cleanup_published = True
        self._alloc(worker)
        assert native.malloc.call_count == 2

    def test_every_worker_device_entry_point_takes_the_fence(self):
        """The Worker is the single choke point for device control.

        `malloc` / `free` / `copy_to` reach a child outside any TaskSlot,
        so each one issued inside a run must wait for that run to hold the FIFO head.
        """
        from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id  # noqa: PLC0415

        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)
        host = create_host_shared_buffer(16 * 4, mint_owner_instance_id(), buffer_id=1)

        try:
            with orch_mod._callback_run(7, worker):
                handle = self._alloc(worker)
                assert native.await_run_admission.call_count == 1

                worker.copy_to(handle, host)
                assert native.await_run_admission.call_count == 2

                worker.device_memory(worker_id=0).free(handle)
                assert native.await_run_admission.call_count == 3
            assert native.await_run_admission.call_args_list == [call(7), call(7), call(7)]
        finally:
            host.close()

    def test_the_thin_orchestrator_forward_does_not_double_gate(self):
        """`orch.free` delegates to the Worker, which owns the gate.

        Gating both layers would be harmless but would leave two choke points
        for one command; the fence is taken exactly once.
        """
        worker = Worker(self._ONE_CHIP)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            handle = self._alloc(worker)
            native.await_run_admission.reset_mock()
            orch.free(handle)
        native.await_run_admission.assert_called_once_with(7)


class TestRemoteControlOrdering:
    """`remote_*` buffer commands and remote task dispatch both end up
    contending for the endpoint's command mutex, so which arrives first is the
    scheduler's choice. They take the same admission local control does.
    """

    @staticmethod
    def _worker():
        from unittest.mock import MagicMock  # noqa: PLC0415

        stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        worker = Worker(WorkerSpec(4, children=[stage, stage]), platform="a2a3sim", transport="mpi")
        native = MagicMock()
        native.remote_malloc.return_value = (0, 1, 1, 2, 4, 0, 0, 0)
        worker._worker = native
        worker._lifecycle = worker_mod._Lifecycle.READY
        native_orch = MagicMock()
        worker._orch = cast(Any, SimpleNamespace(_o=native_orch))
        return worker, native, native_orch

    def test_a_remote_command_inside_a_run_waits_for_the_fifo_head(self):
        worker, _native, native_orch = self._worker()
        with orch_mod._callback_run(3, worker):
            worker.remote_malloc(worker=0, nbytes=4)
        native_orch.await_run_admission.assert_called_once_with(3)

    def test_a_remote_command_after_a_task_submission_is_refused(self):
        worker, native, _native_orch = self._worker()
        with orch_mod._callback_run(3, worker):
            orch_mod._admit_task_submission(worker)
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                worker.remote_malloc(worker=0, nbytes=4)

    def test_an_owner_less_remote_command_is_refused_while_a_run_is_in_flight(self):
        worker, native, _native_orch = self._worker()
        worker.remote_malloc(worker=0, nbytes=4)  # quiescent: admitted

        handle = RunHandle(worker, 1, (), worker_mod._RunResources())
        worker._accepted_run_handles.add(handle)
        with pytest.raises(RuntimeError, match="still in flight"):
            worker.remote_malloc(worker=0, nbytes=4)

    def test_a_deferred_free_sends_nothing_and_is_not_ordered(self):
        """A free behind a live slot ref only records the debt.

        Nothing reaches the owner, so there is no command for admission to
        order — and refusing it would break the ordinary shape of freeing an
        input right after the task that reads it.
        """
        worker, native, _native_orch = self._worker()
        buffer = worker.remote_malloc(worker=0, nbytes=4)
        buffer._acquire_slot_ref()

        with orch_mod._callback_run(3, worker):
            orch_mod._admit_task_submission(worker)
            worker.remote_free(buffer)

        assert buffer.released
        assert worker._pending_remote_buffer_frees == [buffer]
        native.remote_free.assert_not_called()

    @staticmethod
    def _imported(worker, buffer_id, import_id, owner):
        handle = worker_mod.RemoteBufferHandle._from_imported_mapping(
            worker_id=1,
            owner_worker_id=0,
            buffer_id=buffer_id,
            generation=1,
            import_id=import_id,
            address_space=worker_mod.RemoteAddressSpace.REMOTE_WINDOW,
            nbytes=4,
            offset=0,
            owner_handle_ref=owner,
        )
        return worker._bind_remote_buffer(handle)

    def test_interrupted_import_release_attempts_the_rest_without_losing_debt(self):
        worker, native, _ = self._worker()
        interrupt = KeyboardInterrupt("release import")

        def imported(buffer_id, import_id):
            owner = worker_mod.RemoteBufferHandle._from_remote_allocation(
                worker_id=0,
                buffer_id=buffer_id,
                generation=1,
                address_space=worker_mod.RemoteAddressSpace.REMOTE_DEVICE,
                nbytes=4,
            )
            owner._acquire_import_ref()
            return self._imported(worker, buffer_id, import_id, owner), owner

        interrupted, interrupted_owner = imported(1, 11)
        released, released_owner = imported(2, 22)
        blocked, blocked_owner = imported(3, 33)
        blocked._acquire_slot_ref()
        worker._pending_remote_import_releases.extend([interrupted, released, blocked])
        calls = []

        def release_import(_worker, _owner, _buffer, _generation, import_id):
            calls.append(import_id)
            if import_id == interrupted.import_id:
                raise interrupt

        native.remote_release_import.side_effect = release_import

        with pytest.raises(KeyboardInterrupt) as caught:
            worker._flush_pending_remote_frees()

        assert caught.value is interrupt
        assert calls == [11, 22]
        assert worker._pending_remote_import_releases == [interrupted, blocked]
        assert interrupted._owner_handle_ref is interrupted_owner
        assert interrupted_owner._live_import_refs == 1
        assert released._owner_handle_ref is None
        assert released_owner._live_import_refs == 0
        assert blocked._owner_handle_ref is blocked_owner
        assert blocked_owner._live_import_refs == 1

    def test_post_rpc_import_retirement_interrupt_never_replays_the_debt(self):
        worker, native, _ = self._worker()
        interrupt = KeyboardInterrupt("owner reference retirement")

        class Owner:
            def __init__(self, *, interrupts=False):
                self.interrupts = interrupts
                self.release_calls = 0

            def _release_import_ref(self):
                self.release_calls += 1
                if self.interrupts:
                    raise interrupt

        interrupted_owner = Owner(interrupts=True)
        released_owner = Owner()
        interrupted = self._imported(worker, 1, 11, interrupted_owner)
        released = self._imported(worker, 2, 22, released_owner)
        worker._pending_remote_import_releases.extend([interrupted, released])
        rpc_calls = []
        native.remote_release_import.side_effect = lambda *args: rpc_calls.append(args[-1])

        with pytest.raises(KeyboardInterrupt) as caught:
            worker._flush_pending_remote_frees()

        assert caught.value is interrupt
        assert rpc_calls == [11, 22]
        assert interrupted_owner.release_calls == 1
        assert released_owner.release_calls == 1
        assert worker._pending_remote_import_releases == [interrupted]

        with pytest.raises(KeyboardInterrupt) as repeated:
            worker._flush_pending_remote_frees()

        assert repeated.value is interrupt
        assert rpc_calls == [11, 22]
        assert interrupted_owner.release_calls == 1
        assert released_owner.release_calls == 1
        assert worker._pending_remote_import_releases == [interrupted]

    def test_interrupted_owner_free_attempts_the_rest_without_losing_debt(self, monkeypatch):
        worker = Worker(WorkerSpec(4))
        interrupt = SystemExit("remote free")

        def owner(buffer_id):
            return worker_mod.RemoteBufferHandle._from_remote_allocation(
                worker_id=0,
                buffer_id=buffer_id,
                generation=1,
                address_space=worker_mod.RemoteAddressSpace.REMOTE_DEVICE,
                nbytes=4,
            )

        interrupted = owner(1)
        freed = owner(2)
        blocked = owner(3)
        blocked._acquire_import_ref()
        worker._pending_remote_buffer_frees.extend([interrupted, freed, blocked])
        calls = []

        def remote_free(handle):
            calls.append(handle._buffer_id)
            if handle is interrupted:
                raise interrupt

        monkeypatch.setattr(worker, "_send_remote_free", remote_free)

        with pytest.raises(SystemExit) as caught:
            worker._flush_pending_remote_frees()

        assert caught.value is interrupt
        assert calls == [1, 2]
        assert worker._pending_remote_buffer_frees == [interrupted, blocked]


class TestUnreclaimedDeviceStateIsNeverSilent:
    """Every path that leaves a resource on a chip either hands it to the run's
    cleanup or refuses further work. Reporting a plain error over it lets the
    next run start on top of state nothing can name.
    """

    @staticmethod
    def _worker():
        worker = Worker(WorkerSpec(3))
        worker._worker = cast(Any, object())
        return worker

    @staticmethod
    def _domain_worker():
        class FenceRecorder:
            def __init__(self):
                self.active_fences = set()

            def _set_comm_execution_fence(self, allocation_id, active):
                if active:
                    self.active_fences.add(allocation_id)
                else:
                    self.active_fences.discard(allocation_id)

        worker = TestUnreclaimedDeviceStateIsNeverSilent._worker()
        worker._orch = cast(Any, FenceRecorder())
        return worker

    @pytest.mark.parametrize("failed_rank_owns", [False, True])
    @pytest.mark.parametrize("members", [(0, 1, 2), (1, 2), (2, 1)])
    @pytest.mark.parametrize("unknown_reply", [False, True])
    def test_a_partial_domain_allocation_keeps_its_original_release_ranks(
        self, monkeypatch, failed_rank_owns, members, unknown_reply
    ):
        """Abort every reported owner after all allocation requests finish.

        A failed rank may retain an unpublished allocation for late import.
        A rank that failed before acquiring ownership has no cleanup debt.
        """
        worker = self._domain_worker()
        worker._config = {"device_ids": [0, 1, 2]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
        owners = members if failed_rank_owns else members[:1] + members[2:]

        def partial_failure(*, workers, request_shms, reply_shms, **_kwargs):
            assert workers == members
            assert reply_shms is not None
            for rank, chip in enumerate(members):
                req_buf = request_shms[chip].buf
                assert req_buf is not None
                header = worker_mod._DOMAIN_REQ_HEADER
                assert header.unpack_from(req_buf, 0)[1:3] == (len(members), rank)
                assert struct.unpack_from(f"<{len(members)}I", req_buf, header.size) == members
                assert worker_mod._DOMAIN_WORKSPACE_CONFIG.unpack_from(
                    req_buf, worker_mod._DOMAIN_WORKSPACE_CONFIG_OFFSET
                ) == (1, 0, 1, 1, 0, b"\0" * 64)
            for chip_idx in owners:
                reply_buf = reply_shms[chip_idx].buf
                assert reply_buf is not None
                struct.pack_into("<Q", reply_buf, worker_mod._OFF_DOMAIN_REPLY_COMMITTED, 1)
            if not failed_rank_owns and not unknown_reply:
                struct.pack_into("<Q", reply_shms[members[1]].buf, 0, worker_mod._DOMAIN_REPLY_REJECTED)
            worker._comm_domain_alloc_errors[_kwargs["allocation_id"]] = RuntimeError("rank 1 failed")
            raise RuntimeError("rank 1 failed")

        monkeypatch.setattr(worker, "_dispatch_control_domain", partial_failure)
        with pytest.raises(RuntimeError, match="rank 1 failed"):
            worker._allocate_domain(
                name="d", config=DomainConfig.capture(members, 64, (), False, (), workspace_engines=("urma",))
            )

        handle = resources.live_domains["d"]
        assert handle.workers == owners
        orch = worker._orch
        assert orch is not None
        assert orch.active_fences == {handle.allocation_id}
        assert handle.contexts == {}, "failed initialization must not publish usable contexts"
        assert worker._live_domains["d"] is handle
        assert resources.requires_ordered_cleanup, "a leaked window did not degrade the successor"

        release_headers = {}
        abort_calls = []
        cw = SimpleNamespace(comm_abort_domain_windows=lambda *args: abort_calls.append(args))

        def capture_release(*, workers, request_shms, **_kwargs):
            for chip_idx in workers:
                request_buf = request_shms[chip_idx].buf
                assert request_buf is not None
                release_headers[chip_idx] = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request_buf, 0)[:4]
                mailbox = memoryview(bytearray(worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS)))
                encoded = request_shms[chip_idx].name.encode("utf-8")
                mailbox[worker_mod._OFF_ARGS : worker_mod._OFF_ARGS + len(encoded)] = encoded
                worker_mod._handle_ctrl_release_domain(cw, mailbox, base_comm_handle=1)

        monkeypatch.setattr(worker, "_dispatch_control_domain", capture_release)
        worker._release_domain_claimed(handle)
        assert not worker._comm_domain_alloc_errors
        assert not orch.active_fences
        assert (worker._comm_domain_error is not None) is (unknown_reply and not failed_rank_owns)

        assert release_headers == {
            chip: (handle.allocation_id, len(members), members.index(chip), 1) for chip in owners
        }

        assert abort_calls == [(1, handle.allocation_id, len(members), members.index(chip)) for chip in owners]

    def test_a_chip_that_committed_before_its_reply_failed_is_still_reclaimed(self):
        """The window exists before the reply is written.

        A chip whose RPC failed after `comm_alloc_domain_windows` returned is
        holding an allocation, so "which RPCs failed" is the wrong question —
        each chip publishes its own commit and the parent reads that.
        """
        reply = SharedMemory(create=True, size=worker_mod._DOMAIN_REPLY_HEADER.size)
        try:
            assert not worker_mod._domain_reply_committed(reply), "a zero-filled reply must not read as committed"
            struct.pack_into("<Q", cast(Any, reply.buf), worker_mod._OFF_DOMAIN_REPLY_COMMITTED, 1)
            assert worker_mod._domain_reply_committed(reply)
        finally:
            reply.close()
            reply.unlink()

        assert not worker_mod._domain_reply_committed(None), "a chip that never got a reply slot owes nothing"

    def test_the_child_publishes_its_commit_before_anything_that_can_fail(self):
        """A carving overflow is raised after the window is already allocated.

        The chip must have said so first, or the parent excludes it from
        cleanup and the window is leaked for the worker's lifetime.
        """
        request = SharedMemory(create=True, size=worker_mod._DOMAIN_REQ_HEADER.size + 8 + 4)
        reply = SharedMemory(create=True, size=worker_mod._DOMAIN_REPLY_HEADER.size + 8)
        try:
            req_buf = cast(Any, request.buf)
            worker_mod._DOMAIN_REQ_HEADER.pack_into(
                req_buf, 0, 7, 1, 0, 64, 1
            )  # allocation_id, rank_count, domain_rank, window_size, buffer_count
            # One buffer larger than the window: the carve raises after the
            # collective has already committed.
            struct.pack_into("<Q", req_buf, worker_mod._DOMAIN_REQ_HEADER.size, 4096)
            struct.pack_into("<I", req_buf, worker_mod._DOMAIN_REQ_HEADER.size + 8, 0)

            cw = cast(Any, SimpleNamespace())

            def committed(
                *args,
                workspace_mask,
                urma_jetties_per_aiv,
                urma_sq_depth,
                ccu_mode,
                rdma_qp_num,
                rdma_base_port,
                rdma_local_ip,
            ):
                assert workspace_mask == 0
                ctypes.c_uint64.from_address(args[5]).value = 1
                return 0xC7, 0xB000, 64

            cw.comm_alloc_domain_windows = committed
            mailbox = memoryview(bytearray(worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS)))
            for offset, shm_name in (
                (worker_mod._OFF_ARGS, request.name),
                (worker_mod._OFF_ARGS + worker_mod._CTRL_SHM_NAME_BYTES, reply.name),
            ):
                encoded = shm_name.encode("utf-8")
                mailbox[offset : offset + len(encoded)] = encoded

            with pytest.raises(ValueError, match="overflows window_size"):
                worker_mod._handle_ctrl_alloc_domain(cw, mailbox, base_comm_handle=1)

            assert worker_mod._domain_reply_committed(reply), (
                "the window was allocated and the chip did not say so before failing"
            )
        finally:
            for shm in (request, reply):
                shm.close()
                shm.unlink()

    def test_native_commit_publication_survives_result_conversion_failure(self):
        request = SharedMemory(create=True, size=worker_mod._DOMAIN_REQ_HEADER.size + 4)
        reply = SharedMemory(create=True, size=worker_mod._DOMAIN_REPLY_HEADER.size)
        try:
            req_buf = cast(Any, request.buf)
            worker_mod._DOMAIN_REQ_HEADER.pack_into(req_buf, 0, 7, 1, 0, 64, 0)
            struct.pack_into("<I", req_buf, worker_mod._DOMAIN_REQ_HEADER.size, 0)

            def committed_then_failed(
                *args,
                workspace_mask,
                urma_jetties_per_aiv,
                urma_sq_depth,
                ccu_mode,
                rdma_qp_num,
                rdma_base_port,
                rdma_local_ip,
            ):
                assert workspace_mask == 0
                commit_address = args[5]
                ctypes.c_uint64.from_address(commit_address).value = 1
                raise MemoryError("tuple conversion failed")

            cw = cast(Any, SimpleNamespace())
            cw.comm_alloc_domain_windows = committed_then_failed
            mailbox = memoryview(bytearray(worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS)))
            for offset, shm_name in (
                (worker_mod._OFF_ARGS, request.name),
                (worker_mod._OFF_ARGS + worker_mod._CTRL_SHM_NAME_BYTES, reply.name),
            ):
                encoded = shm_name.encode("utf-8")
                mailbox[offset : offset + len(encoded)] = encoded

            with pytest.raises(MemoryError, match="tuple conversion failed"):
                worker_mod._handle_ctrl_alloc_domain(cw, mailbox, base_comm_handle=1)

            assert worker_mod._domain_reply_committed(reply)
        finally:
            for shm in (request, reply):
                shm.close()
                shm.unlink()

    @pytest.mark.parametrize("acknowledged", [False, True])
    def test_a_fully_failed_domain_allocation_owes_nothing(self, monkeypatch, acknowledged):
        worker = self._domain_worker()
        worker._config = {"device_ids": [0, 1, 2]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
        attempted = []

        def reject_without_ownership(*, allocation_id, reply_shms, **_kwargs):
            attempted.append(allocation_id)
            if acknowledged:
                for reply in reply_shms.values():
                    struct.pack_into("<Q", reply.buf, 0, worker_mod._DOMAIN_REPLY_REJECTED)
            error = RuntimeError("no rank committed")
            worker._comm_domain_alloc_errors[allocation_id] = error
            raise error

        monkeypatch.setattr(worker, "_dispatch_control_domain", reject_without_ownership)

        with pytest.raises(RuntimeError, match="no rank committed"):
            worker._allocate_domain(name="d", config=DomainConfig.capture((0, 1, 2), 64, (), False, ()))

        assert "d" not in resources.live_domains
        assert "d" not in worker._live_domains
        assert not resources.requires_ordered_cleanup
        assert bool(worker._comm_domain_alloc_errors) is not acknowledged
        orch = worker._orch
        assert orch is not None
        assert orch.active_fences == (set() if acknowledged else set(attempted))
        with pytest.raises(RuntimeError, match="no rank committed" if acknowledged else "admission stopped"):
            worker._allocate_domain(name="retry", config=DomainConfig.capture((0, 1, 2), 64, (), False, ()))
        assert len(attempted) == (2 if acknowledged else 1)

    def test_domain_fanout_launches_later_ranks_after_a_start_boundary_interrupt(self, monkeypatch):
        worker = self._worker()
        calls: list[int] = []
        worker._worker = cast(
            Any,
            SimpleNamespace(control_release_domain=lambda chip_idx, _request_name: calls.append(chip_idx)),
        )
        requests = {chip_idx: SharedMemory(create=True, size=worker_mod._DOMAIN_REQ_HEADER.size) for chip_idx in (0, 1)}
        real_thread = threading.Thread

        class StartBoundaryInterrupt(real_thread):
            armed = True

            def start(self):
                super().start()
                if StartBoundaryInterrupt.armed:
                    StartBoundaryInterrupt.armed = False
                    raise KeyboardInterrupt

        monkeypatch.setattr(worker_mod.threading, "Thread", StartBoundaryInterrupt)
        try:
            with pytest.raises(KeyboardInterrupt):
                worker._dispatch_control_domain(
                    workers=(0, 1),
                    request_shms=requests,
                    reply_shms=None,
                    op="release",
                    allocation_id=7,
                )
            assert sorted(calls) == [0, 1]
        finally:
            for request in requests.values():
                request.close()
                request.unlink()

    def test_fanout_defers_an_interrupt_after_a_confirmed_launch_until_every_target_finishes(self):
        rank_zero_entered = threading.Event()
        rank_one_completed = threading.Event()
        allow_rank_zero = threading.Event()
        runner_completed = threading.Event()
        calls: list[int] = []
        first_interrupt = KeyboardInterrupt("after confirmed launch")
        raised: list[BaseException] = []
        hook_calls: list[int] = []
        completion_order: list[str] = []

        def target(rank: int) -> None:
            if rank == 0:
                rank_zero_entered.set()
                assert allow_rank_zero.wait(5.0)
            calls.append(rank)
            if rank == 0:
                completion_order.append("rank_zero")
            if rank == 1:
                rank_one_completed.set()

        def interrupt_after_first_start(rank: int) -> None:
            hook_calls.append(rank)
            if rank == 0:
                raise first_interrupt

        def run_fanout() -> None:
            try:
                worker_mod._start_and_join_threads(
                    (0, 1),
                    target,
                    name_prefix="test_post_launch_",
                    _after_start=interrupt_after_first_start,
                )
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)
            finally:
                completion_order.append("runner")
                runner_completed.set()

        runner = threading.Thread(target=run_fanout)
        try:
            runner.start()
            assert rank_zero_entered.wait(5.0)
            assert rank_one_completed.wait(5.0), "the later rank was not launched after the boundary interrupt"
            allow_rank_zero.set()
            runner.join(5.0)

            assert not runner.is_alive()
            assert sorted(calls) == [0, 1]
            assert hook_calls == [0, 1]
            assert raised == [first_interrupt]
            assert completion_order == ["rank_zero", "runner"]
        finally:
            allow_rank_zero.set()
            runner.join(5.0)

    def test_fanout_defers_a_phase_advance_interrupt_until_every_target_finishes(self):
        rank_zero_entered = threading.Event()
        rank_one_completed = threading.Event()
        allow_rank_zero = threading.Event()
        runner_completed = threading.Event()
        first_interrupt = KeyboardInterrupt("phase advance")
        phase_advances: list[int] = []
        raised: list[BaseException] = []
        completion_order: list[str] = []

        def target(rank: int) -> None:
            if rank == 0:
                rank_zero_entered.set()
                assert allow_rank_zero.wait(5.0)
                completion_order.append("rank_zero")
            if rank == 1:
                rank_one_completed.set()

        def interrupt_after_launch_phase(phase: int) -> None:
            phase_advances.append(phase)
            if phase == 0:
                raise first_interrupt

        def run_fanout() -> None:
            try:
                worker_mod._start_and_join_threads(
                    (0, 1),
                    target,
                    name_prefix="test_phase_advance_",
                    _after_phase=interrupt_after_launch_phase,
                )
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)
            finally:
                completion_order.append("runner")
                runner_completed.set()

        runner = threading.Thread(target=run_fanout)
        try:
            runner.start()
            assert rank_zero_entered.wait(5.0)
            assert rank_one_completed.wait(5.0)
            allow_rank_zero.set()
            runner.join(5.0)

            assert not runner.is_alive()
            assert phase_advances == [0, 1, 2, 3]
            assert len(raised) == 1 and raised[0] is first_interrupt
            assert completion_order == ["rank_zero", "runner"]
        finally:
            allow_rank_zero.set()
            runner.join(5.0)

    def test_fanout_drain_uses_constant_stack_through_many_interruptions(self):
        first_interrupt = KeyboardInterrupt("first phase interruption")
        interruptions_remaining = 1_250

        def interrupted_phase() -> None:
            nonlocal interruptions_remaining
            if interruptions_remaining <= 0:
                return
            interruptions_remaining -= 1
            if interruptions_remaining == 1_249:
                raise first_interrupt
            raise KeyboardInterrupt(f"phase interruption {interruptions_remaining}")

        cursor = worker_mod._ThreadFanoutDrainCursor(phases=(interrupted_phase,), after_phase=None)
        fanout = worker_mod._ThreadFanout((), lambda _item: None, "test_constant_stack_", None, None)

        fanout._drain(cursor)

        assert cursor.exhausted
        assert fanout._first_error is first_interrupt

    def test_abandoned_keepalive_drain_uses_constant_stack_through_many_interruptions(self):
        first_interrupt = KeyboardInterrupt("first keepalive interruption")

        class InterruptingHandleList(list):
            def __init__(self, *items):
                super().__init__(items)
                self.interruptions_remaining = 1_250

            def __bool__(self):
                if self.interruptions_remaining <= 0:
                    return len(self) != 0
                self.interruptions_remaining -= 1
                if self.interruptions_remaining == 1_249:
                    raise first_interrupt
                raise KeyboardInterrupt(f"keepalive interruption {self.interruptions_remaining}")

        released = []
        retained = SimpleNamespace(_keepalive=object(), _release_retained_inputs=lambda: released.append(True))
        handles = InterruptingHandleList(retained)
        cursor = worker_mod._AbandonedRunKeepaliveCursor(cast(Any, handles))

        cursor.drain()

        assert cursor.first_error is first_interrupt
        assert retained._keepalive is None
        assert released == [True]
        assert not handles

    def test_domain_fanout_cancels_and_retries_an_ambiguously_launched_thread(self, monkeypatch):
        worker = self._worker()
        rank_zero_entered = threading.Event()
        rank_one_completed = threading.Event()
        allow_rank_zero = threading.Event()
        calls: list[int] = []
        completion_order: list[str] = []

        def release(chip_idx, _request_name):
            if chip_idx == 0:
                rank_zero_entered.set()
                assert allow_rank_zero.wait(5.0)
            calls.append(chip_idx)
            if chip_idx == 0:
                completion_order.append("rank_zero")
            if chip_idx == 1:
                rank_one_completed.set()

        worker._worker = cast(Any, SimpleNamespace(control_release_domain=release))
        requests = {chip_idx: SharedMemory(create=True, size=worker_mod._DOMAIN_REQ_HEADER.size) for chip_idx in (0, 1)}
        real_thread = threading.Thread
        backing_threads: list[threading.Thread] = []

        class AmbiguousStartInterrupt(real_thread):
            armed = True

            def start(self):
                if AmbiguousStartInterrupt.armed:
                    AmbiguousStartInterrupt.armed = False
                    backing = real_thread(target=self.run)
                    backing_threads.append(backing)
                    backing.start()
                    raise KeyboardInterrupt("ambiguous start")
                return super().start()

        monkeypatch.setattr(worker_mod.threading, "Thread", AmbiguousStartInterrupt)
        raised: list[BaseException] = []
        runner_completed = threading.Event()

        def run_dispatch():
            try:
                worker._dispatch_control_domain(
                    workers=(0, 1),
                    request_shms=requests,
                    reply_shms=None,
                    op="release",
                    allocation_id=7,
                )
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)
            finally:
                completion_order.append("runner")
                runner_completed.set()

        runner = real_thread(target=run_dispatch)
        try:
            runner.start()
            assert rank_one_completed.wait(5.0), "a later collective rank was not launched"
            assert rank_zero_entered.wait(5.0), "the interrupted rank was not retried"
            allow_rank_zero.set()
            runner.join(5.0)

            assert not runner.is_alive()
            assert sorted(calls) == [0, 1]
            assert len(raised) == 1 and isinstance(raised[0], KeyboardInterrupt)
            assert completion_order == ["rank_zero", "runner"]
        finally:
            allow_rank_zero.set()
            runner.join(5.0)
            for backing in backing_threads:
                backing.join(5.0)
            for request in requests.values():
                request.close()
                request.unlink()

    def test_domain_fanout_joins_through_repeated_interruptions(self, monkeypatch):
        worker = self._worker()
        entered = threading.Event()
        allow_finish = threading.Event()
        completed: list[int] = []

        def release(chip_idx, _request_name):
            entered.set()
            assert allow_finish.wait(5.0)
            completed.append(chip_idx)

        worker._worker = cast(Any, SimpleNamespace(control_release_domain=release))
        request = SharedMemory(create=True, size=worker_mod._DOMAIN_REQ_HEADER.size)
        real_thread = threading.Thread
        instances = []

        class RepeatedJoinInterrupt(real_thread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.join_attempts = 0
                instances.append(self)

            def join(self, *args, **kwargs):
                self.join_attempts += 1
                if self.join_attempts <= 3:
                    raise KeyboardInterrupt
                return super().join(*args, **kwargs)

        monkeypatch.setattr(worker_mod.threading, "Thread", RepeatedJoinInterrupt)
        raised: list[BaseException] = []

        def run_dispatch():
            try:
                worker._dispatch_control_domain(
                    workers=(0,),
                    request_shms={0: request},
                    reply_shms=None,
                    op="release",
                    allocation_id=7,
                )
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)

        runner = real_thread(target=run_dispatch)
        try:
            runner.start()
            assert entered.wait(5.0)
            assert runner.is_alive(), "fanout returned while its target still owned the request shm"
            allow_finish.set()
            runner.join(5.0)

            assert not runner.is_alive()
            assert completed == [0]
            assert instances[0].join_attempts == 4
            assert len(raised) == 1 and isinstance(raised[0], KeyboardInterrupt)
        finally:
            allow_finish.set()
            runner.join(5.0)
            for instance in instances:
                if instance.ident is not None:
                    real_thread.join(instance, 5.0)
            request.close()
            request.unlink()

    def test_comm_init_launches_later_ranks_after_a_start_boundary_interrupt(self, monkeypatch):
        worker = self._worker()
        worker._config = {"device_ids": [0, 1]}
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        calls: list[int] = []
        worker._worker = cast(
            Any,
            SimpleNamespace(control_comm_init=lambda chip_idx, _request_name: calls.append(chip_idx)),
        )
        real_thread = threading.Thread

        class StartBoundaryInterrupt(real_thread):
            armed = True

            def start(self):
                super().start()
                if StartBoundaryInterrupt.armed and not self.name.startswith("shm-"):
                    StartBoundaryInterrupt.armed = False
                    raise KeyboardInterrupt

        monkeypatch.setattr(worker_mod.threading, "Thread", StartBoundaryInterrupt)

        with pytest.raises(KeyboardInterrupt):
            worker._ensure_comm_base()

        assert sorted(calls) == [0, 1]
        assert not worker._comm_base_ready

    def test_comm_init_preserves_the_first_interrupt_through_shm_cleanup(self, monkeypatch):
        worker = self._worker()
        worker._config = {"device_ids": [0]}
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        worker._worker = cast(Any, SimpleNamespace(control_comm_init=lambda _chip_idx, _request_name: None))

        created: list[SharedMemory] = []
        created_fds: list[int] = []
        real_init = SharedMemory.__init__

        def tracked_shared_memory(shm, *args, **kwargs):
            real_init(shm, *args, **kwargs)
            created.append(shm)
            created_fds.append(shm._fd)

        monkeypatch.setattr(SharedMemory, "__init__", tracked_shared_memory)
        first_interrupt = KeyboardInterrupt("start boundary")
        real_thread = threading.Thread

        class StartBoundaryInterrupt(real_thread):
            armed = True

            def start(self):
                super().start()
                if StartBoundaryInterrupt.armed:
                    StartBoundaryInterrupt.armed = False
                    raise first_interrupt

        monkeypatch.setattr(worker_mod.threading, "Thread", StartBoundaryInterrupt)
        real_close = worker_mod.os.close
        close_interrupted = False

        def interrupt_first_close(fd):
            nonlocal close_interrupted
            if created_fds and fd == created_fds[0] and not close_interrupted:
                close_interrupted = True
                raise SystemExit("shm close")
            return real_close(fd)

        monkeypatch.setattr(worker_mod.os, "close", interrupt_first_close)
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                worker._ensure_comm_base()
            assert caught.value is first_interrupt
            assert close_interrupted
        finally:
            monkeypatch.setattr(worker_mod.os, "close", real_close)
            for shm in created:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_drains_later_owners_after_a_traversal_interrupt(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(2)
        shms = [owner.create(1), owner.create(1)]
        names = [shm.name for shm in shms]
        first_interrupt = KeyboardInterrupt("between shm owners")
        real_unlink = SharedMemory.unlink
        interrupted = False

        def interrupt_after_first_unlink(shm):
            nonlocal interrupted
            real_unlink(shm)
            if shm is shms[0] and not interrupted:
                interrupted = True
                raise first_interrupt

        monkeypatch.setattr(SharedMemory, "unlink", interrupt_after_first_unlink)

        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_interrupt
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            for shm in shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_recovers_an_interrupt_during_cursor_setup(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        shm = owner.create(1)
        name = shm.name
        interrupt = KeyboardInterrupt("before shm cleanup fanout")
        real_cursor = worker_mod._SharedMemoryCleanupCursor
        attempts = 0

        def interrupt_first_cursor(*args, **kwargs):
            nonlocal attempts
            cursor = real_cursor(*args, **kwargs)
            attempts += 1
            if attempts == 1:
                raise interrupt
            return cursor

        monkeypatch.setattr(worker_mod, "_SharedMemoryCleanupCursor", interrupt_first_cursor)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is interrupt
            assert owner._cleanup_step == worker_mod._SHM_CLEANUP_PHASES
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)
        finally:
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

    @pytest.mark.parametrize("operation", ("comm_init", "domain_alloc", "domain_release"))
    def test_shm_owner_retries_an_interrupt_at_cleanup_call_entry(self, monkeypatch, operation):
        worker = self._worker()
        worker._config = {"device_ids": [0]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        real_ensure_comm_base = worker._ensure_comm_base

        if operation == "comm_init":
            worker._worker = cast(Any, SimpleNamespace(control_comm_init=lambda *_args: None))
        elif operation == "domain_alloc":
            monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)

            def commit_domain(*, reply_shms, **_kwargs):
                assert reply_shms is not None
                reply = reply_shms[0]
                assert reply.buf is not None
                worker_mod._DOMAIN_REPLY_HEADER.pack_into(reply.buf, 0, 1, 0, 0, 4096, 0)

            monkeypatch.setattr(worker, "_dispatch_control_domain", commit_domain)
        else:
            monkeypatch.setattr(worker, "_dispatch_control_domain", lambda **_kwargs: None)

        real_init = SharedMemory.__init__
        created: list[SharedMemory] = []
        names: list[str] = []

        def track_created(shm, *args, **kwargs):
            real_init(shm, *args, **kwargs)
            if kwargs.get("create"):
                created.append(shm)
                names.append(shm.name)

        monkeypatch.setattr(SharedMemory, "__init__", track_created)
        real_cleanup = worker_mod._close_unlink_shms
        boundary_interrupt = KeyboardInterrupt(f"{operation} cleanup call entry")
        cleanup_calls = 0

        def interrupt_first_cleanup(*args, **kwargs):
            nonlocal cleanup_calls
            cleanup_calls += 1
            if cleanup_calls == 1:
                raise boundary_interrupt
            return real_cleanup(*args, **kwargs)

        monkeypatch.setattr(worker_mod, "_close_unlink_shms", interrupt_first_cleanup)
        handle = worker_mod.CommDomainHandle(
            name="d",
            workers=(0,),
            contexts={},
            allocation_id=7,
            _release_fn=lambda _released: None,
            _domain_ranks={0: 0},
        )
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                if operation == "comm_init":
                    real_ensure_comm_base()
                elif operation == "domain_alloc":
                    worker._allocate_domain(name="d", config=DomainConfig.capture((0,), 64, (), False, ()))
                else:
                    worker._release_domain_claimed(handle)

            assert caught.value is boundary_interrupt
            assert cleanup_calls == 2
            assert names
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            for shm in created:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    @pytest.mark.parametrize("operation", ("comm_init", "domain_alloc", "domain_release"))
    def test_shm_lifecycle_defers_main_thread_interrupt_until_cleanup(self, monkeypatch, operation):
        worker = self._worker()
        worker._config = {"device_ids": [0]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        real_ensure_comm_base = worker._ensure_comm_base
        interrupt_sent = threading.Event()
        interrupt_observed = threading.Event()
        previous_sigint = signal.getsignal(signal.SIGINT)

        def observe_interrupt(_signum, _frame):
            interrupt_observed.set()
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, observe_interrupt)

        def interrupt_main() -> None:
            if interrupt_sent.is_set():
                return
            interrupt_sent.set()
            _thread.interrupt_main()
            assert interrupt_observed.wait(5.0)

        if operation == "comm_init":
            worker._worker = cast(Any, SimpleNamespace(control_comm_init=lambda *_args: interrupt_main()))
        elif operation == "domain_alloc":
            monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)

            def commit_domain(*, reply_shms, **_kwargs):
                assert reply_shms is not None
                interrupt_main()
                reply = reply_shms[0]
                assert reply.buf is not None
                worker_mod._DOMAIN_REPLY_HEADER.pack_into(reply.buf, 0, 1, 0, 0, 4096, 0)

            monkeypatch.setattr(worker, "_dispatch_control_domain", commit_domain)
        else:
            monkeypatch.setattr(worker, "_dispatch_control_domain", lambda **_kwargs: interrupt_main())

        real_init = SharedMemory.__init__
        created: list[SharedMemory] = []
        names: list[str] = []

        def track_created(shm, *args, **kwargs):
            real_init(shm, *args, **kwargs)
            if kwargs.get("create"):
                created.append(shm)
                names.append(shm.name)

        monkeypatch.setattr(SharedMemory, "__init__", track_created)
        handle = worker_mod.CommDomainHandle(
            name="d",
            workers=(0,),
            contexts={},
            allocation_id=7,
            _release_fn=lambda _released: None,
            _domain_ranks={0: 0},
        )
        try:
            with pytest.raises(KeyboardInterrupt):
                if operation == "comm_init":
                    real_ensure_comm_base()
                elif operation == "domain_alloc":
                    worker._allocate_domain(name="d", config=DomainConfig.capture((0,), 64, (), False, ()))
                else:
                    worker._release_domain_claimed(handle)

            assert interrupt_sent.is_set()
            assert names
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            for shm in created:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_drains_when_error_recording_is_interrupted(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(2)
        shms = [owner.create(1), owner.create(1)]
        names = [shm.name for shm in shms]
        first_interrupt = KeyboardInterrupt("unlink return")
        recording_interrupt = SystemExit("recording cleanup error")
        real_unlink = SharedMemory.unlink
        real_remember = worker_mod._remember_cleanup_error
        unlink_interrupted = False
        recording_interrupted = False

        def interrupt_after_unlink(shm):
            nonlocal unlink_interrupted
            real_unlink(shm)
            if not unlink_interrupted:
                unlink_interrupted = True
                raise first_interrupt

        def interrupt_error_recording(first_error, cleanup_error):
            nonlocal recording_interrupted
            if not recording_interrupted:
                recording_interrupted = True
                raise recording_interrupt
            return real_remember(first_error, cleanup_error)

        monkeypatch.setattr(SharedMemory, "unlink", interrupt_after_unlink)
        monkeypatch.setattr(worker_mod, "_remember_cleanup_error", interrupt_error_recording)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_interrupt
            assert recording_interrupted
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            monkeypatch.setattr(SharedMemory, "unlink", real_unlink)
            monkeypatch.setattr(worker_mod, "_remember_cleanup_error", real_remember)
            for shm in shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_replays_an_ordinary_unlink_error_after_draining(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(2)
        shms = [owner.create(1), owner.create(1)]
        names = [shm.name for shm in shms]
        first_error = OSError("resource tracker write failed")
        real_unlink = SharedMemory.unlink
        injected = False

        def unlink_then_fail(shm):
            nonlocal injected
            real_unlink(shm)
            if not injected:
                injected = True
                raise first_error

        monkeypatch.setattr(SharedMemory, "unlink", unlink_then_fail)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_error
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            monkeypatch.setattr(SharedMemory, "unlink", real_unlink)
            for shm in shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_drains_through_repeated_error_and_step_boundary_interrupts(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(2)
        shms = [owner.create(1), owner.create(1)]
        names = [shm.name for shm in shms]
        first_error = OSError("unlink completion")
        real_unlink = SharedMemory.unlink
        unlink_interrupted = False
        error_boundary_interrupts = 0
        step_boundary_interrupts = 0

        def unlink_then_fail(shm):
            nonlocal unlink_interrupted
            real_unlink(shm)
            if not unlink_interrupted:
                unlink_interrupted = True
                raise first_error

        def interrupt_error_boundary():
            nonlocal error_boundary_interrupts
            if error_boundary_interrupts < 2:
                error_boundary_interrupts += 1
                raise KeyboardInterrupt(f"error boundary {error_boundary_interrupts}")

        def interrupt_step_boundary():
            nonlocal step_boundary_interrupts
            if unlink_interrupted and step_boundary_interrupts < 2:
                step_boundary_interrupts += 1
                raise SystemExit(f"step boundary {step_boundary_interrupts}")

        monkeypatch.setattr(SharedMemory, "unlink", unlink_then_fail)
        try:
            cleanup_error = worker_mod._close_unlink_shms(
                owner,
                _after_error=interrupt_error_boundary,
                _after_step=interrupt_step_boundary,
            )

            assert cleanup_error is first_error
            assert error_boundary_interrupts == 2
            assert step_boundary_interrupts == 2
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            monkeypatch.setattr(SharedMemory, "unlink", real_unlink)
            for shm in shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_protects_the_recursive_handoff_from_a_second_interrupt(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(2)
        shms = [owner.create(1), owner.create(1)]
        names = [shm.name for shm in shms]
        first_interrupt = KeyboardInterrupt("step boundary")
        second_interrupt = SystemExit("recursive handoff")
        step_interrupted = False
        handoff_interrupted = False
        first_seen = threading.Event()
        real_thread = threading.Thread

        class HandoffInterrupt(real_thread):
            def join(self, *args, **kwargs):
                nonlocal handoff_interrupted
                if not handoff_interrupted:
                    assert first_seen.wait(5.0)
                    handoff_interrupted = True
                    raise second_interrupt
                return super().join(*args, **kwargs)

        def interrupt_step_boundary():
            nonlocal step_interrupted
            if not step_interrupted:
                step_interrupted = True
                first_seen.set()
                raise first_interrupt

        monkeypatch.setattr(worker_mod.threading, "Thread", HandoffInterrupt)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner, _after_step=interrupt_step_boundary)

            assert cleanup_error is first_interrupt
            assert handoff_interrupted
            for name in names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        finally:
            for shm in shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    @pytest.mark.parametrize(
        ("operation", "interrupt_create_call"),
        (("comm_init", 1), ("domain_alloc", 1), ("domain_alloc", 2), ("domain_release", 1)),
    )
    def test_created_shm_is_owned_before_the_caller_can_register_it(
        self, monkeypatch, operation, interrupt_create_call
    ):
        worker = self._worker()
        worker._config = {"device_ids": [0]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        if operation == "domain_alloc":
            monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)

        real_init = SharedMemory.__init__
        create_calls = 0
        created: list[SharedMemory] = []
        interrupted_name = None
        first_interrupt = KeyboardInterrupt(f"{operation} create return")

        def interrupt_after_create(shm, *args, **kwargs):
            nonlocal create_calls, interrupted_name
            real_init(shm, *args, **kwargs)
            if kwargs.get("create"):
                create_calls += 1
                created.append(shm)
                if create_calls == interrupt_create_call:
                    interrupted_name = shm.name
                    raise first_interrupt

        monkeypatch.setattr(SharedMemory, "__init__", interrupt_after_create)
        handle = worker_mod.CommDomainHandle(
            name="d",
            workers=(0,),
            contexts={},
            allocation_id=7,
            _release_fn=lambda _released: None,
        )
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                if operation == "comm_init":
                    worker._ensure_comm_base()
                elif operation == "domain_alloc":
                    worker._allocate_domain(name="d", config=DomainConfig.capture((0,), 64, (), False, ()))
                else:
                    worker._release_domain_claimed(handle)

            assert caught.value is first_interrupt
            assert interrupted_name is not None
            with pytest.raises(FileNotFoundError):
                worker_mod.SharedMemory(name=interrupted_name)
        finally:
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            for shm in created:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_owner_unlinks_a_name_interrupted_before_ftruncate(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        first_interrupt = KeyboardInterrupt("before ftruncate")
        real_ftruncate = worker_mod.os.ftruncate

        monkeypatch.setattr(
            worker_mod.os,
            "ftruncate",
            lambda _fd, _size: (_ for _ in ()).throw(first_interrupt),
        )
        with pytest.raises(KeyboardInterrupt) as caught:
            owner.create(1)
        assert caught.value is first_interrupt

        shm = owner._slots[0].shm
        assert shm is not None
        name = shm.name
        monkeypatch.setattr(worker_mod.os, "ftruncate", real_ftruncate)

        assert worker_mod._close_unlink_shms(owner) is None
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)

    def test_shm_owner_unlinks_a_name_created_before_handle_publication(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        first_interrupt = KeyboardInterrupt("after shm_open")
        real_init = SharedMemory.__init__
        created = None

        def create_then_interrupt(shm, *args, **kwargs):
            nonlocal created
            real_init(shm, *args, **kwargs)
            created = shm
            raise first_interrupt

        monkeypatch.setattr(SharedMemory, "__init__", create_then_interrupt)
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                owner.create(1)
            assert caught.value is first_interrupt
            assert created is not None
            name = created.name
            monkeypatch.setattr(SharedMemory, "__init__", real_init)

            assert worker_mod._close_unlink_shms(owner) is None
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)
        finally:
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            if created is not None:
                created.close()
                try:
                    created.unlink()
                except FileNotFoundError:
                    pass

    @pytest.mark.skipif(worker_mod.os.name != "posix", reason="requires POSIX shm_open")
    def test_shm_owner_isolates_the_shm_open_to_fd_publication_gap(self):
        owner = worker_mod._SharedMemoryOwner(1)
        instructions = list(dis.get_instructions(SharedMemory.__init__))
        fd_stores = [
            index
            for index, instruction in enumerate(instructions)
            if instruction.opname == "STORE_ATTR" and instruction.argval == "_fd"
        ]
        assert fd_stores
        gap_offset = instructions[fd_stores[-1] - 1].offset
        interrupted = False
        first_interrupt = KeyboardInterrupt("after shm_open before fd publication")

        def interrupt_fd_publication(frame, event, _arg):
            nonlocal interrupted
            if frame.f_code is SharedMemory.__init__.__code__:
                frame.f_trace_opcodes = True
                if event == "opcode" and frame.f_lasti == gap_offset:
                    interrupted = True
                    sys.settrace(None)
                    raise first_interrupt
            return interrupt_fd_publication

        create_error = None
        leaked = False
        name = None
        try:
            sys.settrace(interrupt_fd_publication)
            try:
                owner.create(1)
            except BaseException as exc:  # noqa: BLE001
                create_error = exc
            finally:
                sys.settrace(None)

            shm = owner._slots[0].shm
            assert shm is not None
            name = shm.name
            cleanup_error = worker_mod._close_unlink_shms(owner)
            try:
                getattr(shared_memory_mod, "_posixshmem").shm_unlink(name)
            except FileNotFoundError:
                pass
            else:
                leaked = True

            assert create_error is None
            assert not interrupted
            assert cleanup_error is None
            assert not leaked
        finally:
            sys.settrace(None)
            if name is not None and not leaked:
                try:
                    getattr(shared_memory_mod, "_posixshmem").shm_unlink(name)
                except FileNotFoundError:
                    pass

    def test_shm_owner_never_unlinks_a_colliding_foreign_name(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        real_init = SharedMemory.__init__
        foreign = None
        collide = True

        def collide_once(shm, *args, **kwargs):
            nonlocal collide, foreign
            if collide:
                collide = False
                foreign = SharedMemory.__new__(SharedMemory)
                real_init(foreign, *args, **kwargs)
                raise FileExistsError(kwargs["name"])
            real_init(shm, *args, **kwargs)

        monkeypatch.setattr(SharedMemory, "__init__", collide_once)
        attached = None
        try:
            owned = owner.create(1)
            assert foreign is not None
            foreign_name = foreign.name
            assert owned.name != foreign_name

            assert worker_mod._close_unlink_shms(owner) is None
            attached = SharedMemory(name=foreign_name)
        finally:
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            if attached is not None:
                attached.close()
            if foreign is not None:
                foreign.close()
                try:
                    foreign.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_owner_collision_stays_unowned_when_the_handler_is_interrupted(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        real_init = SharedMemory.__init__
        foreign = None
        first_interrupt = KeyboardInterrupt("collision handler")

        def collide(shm, *args, **kwargs):
            nonlocal foreign
            foreign = SharedMemory.__new__(SharedMemory)
            real_init(foreign, *args, **kwargs)
            raise FileExistsError(kwargs["name"])

        source, first_line = inspect.getsourcelines(worker_mod._SharedMemoryOwner._create_in_helper)
        disarm_line = next(first_line + offset for offset, line in enumerate(source) if "slot.shm = None" in line)

        def interrupt_disarm(frame, event, _arg):
            if (
                frame.f_code is worker_mod._SharedMemoryOwner._create_in_helper.__code__
                and event == "line"
                and frame.f_lineno == disarm_line
            ):
                raise first_interrupt
            return interrupt_disarm

        monkeypatch.setattr(SharedMemory, "__init__", collide)
        attached = None
        try:
            threading.settrace(interrupt_disarm)
            with pytest.raises(KeyboardInterrupt) as caught:
                owner.create(1)
            assert caught.value is first_interrupt
            assert foreign is not None
            foreign_name = foreign.name

            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            worker_mod._close_unlink_shms(owner)
            attached = SharedMemory(name=foreign_name)
        finally:
            threading.settrace(cast(Any, None))
            monkeypatch.setattr(SharedMemory, "__init__", real_init)
            if attached is not None:
                attached.close()
            if foreign is not None:
                foreign.close()
                try:
                    foreign.unlink()
                except FileNotFoundError:
                    pass

    def test_shm_cleanup_closes_fd_after_an_interrupt_returning_from_mmap_close(self):
        owner = worker_mod._SharedMemoryOwner(1)
        shm = owner.create(1)
        fd = shm._fd
        underlying_mmap = shm._mmap
        first_interrupt = KeyboardInterrupt("mmap close return")

        class InterruptingMmap:
            interrupted = False

            @property
            def closed(self):
                return underlying_mmap.closed

            def close(self):
                if underlying_mmap.closed:
                    raise AssertionError("closed mmap was closed twice")
                underlying_mmap.close()
                if not self.interrupted:
                    self.interrupted = True
                    raise first_interrupt

        shm._mmap = InterruptingMmap()
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_interrupt
            with pytest.raises(OSError):
                worker_mod.os.fstat(fd)
        finally:
            if shm._buf is not None:
                shm._buf.release()
                shm._buf = None
            if not underlying_mmap.closed:
                underlying_mmap.close()
            try:
                worker_mod.os.close(fd)
            except OSError:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def test_shm_cleanup_does_not_retry_close_on_a_reused_fd(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        shm = owner.create(1)
        fd = shm._fd
        real_close = worker_mod.os.close
        sentinel_fd = worker_mod.os.open("/dev/null", worker_mod.os.O_RDONLY)
        first_interrupt = KeyboardInterrupt("fd close return")
        injected = False
        replacement_installed = False

        def close_then_reuse(close_fd):
            nonlocal injected, replacement_installed
            if close_fd == fd and not injected:
                injected = True
                real_close(close_fd)
                worker_mod.os.dup2(sentinel_fd, close_fd)
                replacement_installed = True
                raise first_interrupt
            real_close(close_fd)

        monkeypatch.setattr(worker_mod.os, "close", close_then_reuse)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_interrupt
            assert replacement_installed
            worker_mod.os.fstat(fd)
        finally:
            monkeypatch.setattr(worker_mod.os, "close", real_close)
            if replacement_installed:
                try:
                    real_close(fd)
                except OSError:
                    pass
            real_close(sentinel_fd)
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

    def test_shm_cleanup_does_not_retry_close_on_a_same_inode_reused_fd(self, monkeypatch):
        owner = worker_mod._SharedMemoryOwner(1)
        shm = owner.create(1)
        fd = shm._fd
        real_close = worker_mod.os.close
        duplicate_fd = worker_mod.os.dup(fd)
        first_interrupt = KeyboardInterrupt("fd close return")
        injected = False
        replacement_installed = False

        def close_then_reuse(close_fd):
            nonlocal injected, replacement_installed
            if close_fd == fd and not injected:
                injected = True
                real_close(close_fd)
                worker_mod.os.dup2(duplicate_fd, close_fd)
                replacement_installed = True
                raise first_interrupt
            real_close(close_fd)

        monkeypatch.setattr(worker_mod.os, "close", close_then_reuse)
        try:
            cleanup_error = worker_mod._close_unlink_shms(owner)

            assert cleanup_error is first_interrupt
            assert replacement_installed
            worker_mod.os.fstat(fd)
        finally:
            monkeypatch.setattr(worker_mod.os, "close", real_close)
            if replacement_installed:
                try:
                    real_close(fd)
                except OSError:
                    pass
            real_close(duplicate_fd)
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

    def test_domain_release_preserves_the_dispatch_interrupt_through_shm_cleanup(self, monkeypatch):
        worker = self._worker()
        first_interrupt = KeyboardInterrupt("dispatch join")
        monkeypatch.setattr(
            worker,
            "_dispatch_control_domain",
            lambda **_kwargs: (_ for _ in ()).throw(first_interrupt),
        )
        handle = worker_mod.CommDomainHandle(
            name="d",
            workers=(0,),
            contexts={},
            allocation_id=7,
            _release_fn=lambda _released: None,
        )

        created: list[SharedMemory] = []
        created_fds: list[int] = []
        real_init = SharedMemory.__init__

        def tracked_shared_memory(shm, *args, **kwargs):
            real_init(shm, *args, **kwargs)
            created.append(shm)
            created_fds.append(shm._fd)

        monkeypatch.setattr(SharedMemory, "__init__", tracked_shared_memory)
        real_close = worker_mod.os.close
        close_interrupted = False

        def interrupt_first_close(fd):
            nonlocal close_interrupted
            if created_fds and fd == created_fds[0] and not close_interrupted:
                close_interrupted = True
                raise SystemExit("shm close")
            return real_close(fd)

        monkeypatch.setattr(worker_mod.os, "close", interrupt_first_close)
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                worker._release_domain_claimed(handle)
            assert caught.value is first_interrupt
            assert close_interrupted
        finally:
            monkeypatch.setattr(worker_mod.os, "close", real_close)
            for shm in created:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_committed_domain_is_owned_before_reply_shm_teardown(self, monkeypatch):
        worker = self._worker()
        worker._config = {"device_ids": [0]}
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
        staged_shms: list[SharedMemory] = []

        def successful_dispatch(*, request_shms, reply_shms, **_kwargs):
            assert reply_shms is not None
            staged_shms.extend(request_shms.values())
            staged_shms.extend(reply_shms.values())
            reply_buf = reply_shms[0].buf
            assert reply_buf is not None
            worker_mod._DOMAIN_REPLY_HEADER.pack_into(reply_buf, 0, 1, 0xC7, 0xB000, 64, 0)

        monkeypatch.setattr(worker, "_dispatch_control_domain", successful_dispatch)
        real_close = worker_mod.os.close
        interrupted = False
        target_fd = None

        def remember_target_fd(*, request_shms, reply_shms, **kwargs):
            nonlocal target_fd
            successful_dispatch(request_shms=request_shms, reply_shms=reply_shms, **kwargs)
            target_fd = staged_shms[0]._fd

        def interrupt_first_close(fd):
            nonlocal interrupted
            if target_fd is not None and fd == target_fd and not interrupted:
                interrupted = True
                raise KeyboardInterrupt
            return real_close(fd)

        monkeypatch.setattr(worker, "_dispatch_control_domain", remember_target_fd)
        monkeypatch.setattr(worker_mod.os, "close", interrupt_first_close)
        try:
            with pytest.raises(KeyboardInterrupt):
                worker._allocate_domain(name="d", config=DomainConfig.capture((0,), 64, (), False, ()))

            handle = resources.live_domains["d"]
            assert worker._live_domains["d"] is handle
            assert handle.workers == (0,)
            assert resources.requires_ordered_cleanup
            assert interrupted
        finally:
            monkeypatch.setattr(worker_mod.os, "close", real_close)
            for shm in staged_shms:
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def test_an_interrupt_through_a_region_create_refuses_further_work(self):
        """The create releases the GIL, so an interrupt can land mid-flight.

        The child may still be finishing a region whose id would be written
        into a reply this frame is about to unlink — something on the chip that
        nothing here can name. An ordinary create failure is not that case: the
        child releases its own region before reporting one.
        """
        worker = self._worker()
        worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": [0]}
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._next_level_worker_ids = [0]
        worker._validate_worker_chip_id = cast(Any, lambda _wid: None)

        def _interrupted(*_args):
            raise KeyboardInterrupt

        worker._worker = cast(Any, SimpleNamespace(control_payload=_interrupted))
        with pytest.raises(KeyboardInterrupt):
            worker._create_worker_chip_region(0, 4096, 64)
        assert worker._delegated_session_fatal is not None
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_delegated_session_fatal("submit")

    def test_an_ordinary_region_create_failure_does_not_refuse_further_work(self):
        worker = self._worker()
        worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": [0]}
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._next_level_worker_ids = [0]
        worker._validate_worker_chip_id = cast(Any, lambda _wid: None)

        def _failed(_worker_type, _worker_id, _sub_cmd, payload, _timeout):
            from simpler.comm_provider import (
                RegionAllocationError,
                RegionControlErrorKind,
                RegionOperationKind,
                RegionPartKind,
            )
            from simpler.comm_provider_control import (
                DelegatedAllocateReply,
                DelegatedAllocateReplyTag,
                encode_reply,
                parse_request,
                publish_reply,
            )

            staged = bytearray(payload)
            envelope = parse_request(staged)
            error = RegionAllocationError(
                provisional_resource_id=7,
                control_kind=RegionControlErrorKind.BACKEND_FAILURE,
                failed_part=RegionPartKind.PAYLOAD,
                failed_operation=RegionOperationKind.MATERIALIZE,
                cleanup_debt_remaining=False,
                message="chip refused the region",
            )
            committed = encode_reply(
                DelegatedAllocateReply(
                    tag=DelegatedAllocateReplyTag.ERROR,
                    session_instance_id=envelope.session_instance_id,
                    transaction_id=envelope.transaction_id,
                    error=error,
                )
            )
            publish_reply(memoryview(staged), committed)
            return bytes(staged)

        worker._worker = cast(Any, SimpleNamespace(control_payload=_failed))
        from simpler.comm_provider import RegionAllocationError

        with pytest.raises(RegionAllocationError) as excinfo:
            worker._create_worker_chip_region(0, 4096, 64)
        assert "BACKEND_FAILURE" in str(excinfo.value)
        assert excinfo.value.cleanup_debt_remaining is False
        assert worker._ordered_cleanup_error is None, "an ordinary failure must not shut the worker"
        assert worker._delegated_session_fatal is None

    def test_a_region_rollback_that_cannot_release_refuses_further_work(self):
        """The id was never tracked, so no later cleanup can reclaim it.

        There is no handle for a fence to fail on, which is why the refusal is
        recorded here rather than left to one.
        """
        worker = self._worker()
        assert worker._ordered_cleanup_error is None

        # The shape _create_worker_chip_region's rollback reaches: the region exists
        # on the chip and the release for it failed.
        leaked = RuntimeError("create_worker_chip_region: rollback could not release region 4")
        with worker._hierarchical_start_cv:
            worker._ordered_cleanup_error = leaked

        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            with worker._control_reservation("malloc"):
                pass


class _StubOrch:
    def _run_cancel_cleanup_failed(self, run_id: int) -> bool:
        return False

    def _release_run(self, run_id: int) -> None:
        pass


class _WatchedSet(set):
    """A set that reports each discard to `on_discard` before performing it."""

    def __init__(self, source, on_discard):
        super().__init__(source)
        self._on_discard = on_discard

    def discard(self, item) -> None:
        self._on_discard(item)
        super().discard(item)


def _raiser(exc):
    def _raise(*args, **kwargs):
        raise exc

    return _raise


# ---------------------------------------------------------------------------
# Test: multiple SUB workers execute in parallel
# ---------------------------------------------------------------------------


class TestParallelSubWorkers:
    # test_parallel_wall_time was dropped: wall-clock timing assertions on
    # shared CI runners (macOS in particular) are too flaky — scheduling
    # jitter routinely pushes observed elapsed past a 0.9-factor-of-serial
    # threshold. Parallel SubWorker execution is still covered via
    # test_many_tasks_two_workers_all_complete (all tasks run) and the
    # scheduler's dispatch tests in tests/ut/cpp.
    pass


# ---------------------------------------------------------------------------
# Test: SUB submit returns None at the Python facade.
# ---------------------------------------------------------------------------


class TestSubmitReturnValue:
    def test_submit_returns_none(self):
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            captured = []

            def orch(o, args, cfg):
                result = o.submit_sub(handle)
                captured.append(result)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert captured == [None]
            assert _read_counter(counter_buf) == 1
        finally:
            counter_shm.close()
            counter_shm.unlink()


# ---------------------------------------------------------------------------
# Test: scope management (owned by Worker.run; user doesn't see scope_begin/end)
# ---------------------------------------------------------------------------


class TestScope:
    def test_scope_managed_by_run(self):
        counter_shm, counter_buf = _make_shared_counter()

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub(handle)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 1
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_user_nested_scope_runs_to_completion(self):
        """User opens a nested scope with ``with orch.scope():``; all tasks run."""
        counter_shm, counter_buf = _make_shared_counter()
        try:
            # Use one sub worker so the increments serialize — _increment_counter
            # is a non-atomic RMW and races across parallel SubWorker processes.
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                with o.scope():
                    o.submit_sub(handle)
                    o.submit_sub(handle)
                o.submit_sub(handle)  # back on outer-scope ring

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(counter_buf) == 3
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_user_nested_scope_binding_is_exposed(self):
        """The scope context manager and raw scope_begin / scope_end are bound."""
        from simpler.orchestrator import Orchestrator  # noqa: PLC0415

        assert hasattr(Orchestrator, "scope_begin")
        assert hasattr(Orchestrator, "scope_end")

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw.register(lambda args: None, kind="sub")
        hw.init()

        def orch(o, args, cfg):
            # Raw calls — match the chip runtime's rt_scope_begin / rt_scope_end.
            o.scope_begin()
            o.scope_end()
            # Context-manager form.
            with o.scope():
                pass
            # Mixed with submits.
            with o.scope():
                inner = o.alloc((32,), DataType.FLOAT32)
                assert inner.base != 0

        hw.run(hw.register(orch, kind="orch"))
        hw.close()

    def test_user_nested_scope_three_deep(self):
        """Three levels of nested scopes drain cleanly (no leaked refs)."""
        counter_shm, counter_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(counter_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub(handle)  # outer scope (ring 0)
                with o.scope():
                    o.submit_sub(handle)  # ring 1
                    with o.scope():
                        o.submit_sub(handle)  # ring 2
                        with o.scope():
                            o.submit_sub(handle)  # ring 3
                            with o.scope():
                                o.submit_sub(handle)  # clamps to ring 3

            hw.run(hw.register(orch, kind="orch"))
            hw.close()
            assert _read_counter(counter_buf) == 5
        finally:
            counter_shm.close()
            counter_shm.unlink()


# ---------------------------------------------------------------------------
# Test: orch.alloc — runtime-managed intermediate buffer lifecycle
# ---------------------------------------------------------------------------


class TestOrchAlloc:
    def test_only_zero_byte_alloc_returns_empty_buffer(self):
        worker = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        try:
            worker.init()

            def graph(orch, _args, _config):
                for allocate in (orch.alloc, worker.alloc_shared_tensor):
                    empty = allocate((0,), DataType.FLOAT32)
                    assert empty.base == empty.nbytes == 0
                    # This positive size fits uint64 before alignment but cannot back a buffer.
                    with pytest.raises(ValueError):
                        allocate((1073741823, 1073741825, 16), DataType.UINT8)

            worker.run(worker.register(graph, kind="orch"))
        finally:
            worker.close()

    def test_alloc_returns_valid_tensor(self):
        """alloc returns a Tensor whose data ptr is non-zero and writeable."""
        captured = []

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        handle = hw.register(lambda args: None, kind="sub")  # sub callable doesn't actually read
        hw.init()

        def orch(o, args, cfg):
            inter = o.alloc((64,), DataType.FLOAT32)
            ref = inter.tensor((64,), DataType.FLOAT32)
            captured.append((inter.base, ref.ndims, ref.shapes[0]))

            # Tag as OUTPUT in some submit so the synthetic alloc slot has a
            # downstream consumer (otherwise scope_end consumes alone — still fine).
            sub_args = TaskArgs()
            sub_args.add_tensor(ref, TensorArgType.INPUT)
            o.submit_sub(handle, sub_args)

        hw.run(hw.register(orch, kind="orch"))
        hw.close()

        assert len(captured) == 1
        data_ptr, ndims, shape0 = captured[0]
        assert data_ptr != 0
        assert ndims == 1
        assert shape0 == 64

    def test_alloc_dep_wires_via_tensormap(self):
        """INOUT producer -> alloc'd ptr -> INPUT consumer wires the dep."""
        marker_shm, marker_buf = _make_shared_counter()

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))
            producer_handle = hw.register(lambda args: _increment_counter(marker_shm.buf), kind="sub")
            consumer_handle = hw.register(lambda args: _increment_counter(marker_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                inter = o.alloc((128,), DataType.FLOAT32)

                # Producer writes into the alloc'd slab and must depend on
                # the alloc-slot (the creator) so the slab is not reclaimed
                # while the producer is still writing. That lifetime link
                # goes through INOUT — matching L2, only INPUT and INOUT
                # do TensorMap.lookup. Plain OUTPUT / OUTPUT_EXISTING are
                # pure inserts and would leave no dep on the alloc slot.
                p_args = TaskArgs()
                p_args.add_tensor(inter.tensor((128,), DataType.FLOAT32), TensorArgType.INOUT)
                o.submit_sub(producer_handle, p_args)

                # Consumer tags inter as INPUT — dep inference keys on the ref's
                # canonical identity (shared with the producer), dep wired automatically.
                c_args = TaskArgs()
                c_args.add_tensor(inter.tensor((128,), DataType.FLOAT32), TensorArgType.INPUT)
                o.submit_sub(consumer_handle, c_args)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            # Both ran (we don't assert order strictly — relies on dep enforcement
            # which we'd need a write-then-read assert to verify; counter==2 at
            # least confirms both fired and no deadlock).
            assert _read_counter(marker_buf) == 2
        finally:
            marker_shm.close()
            marker_shm.unlink()

    def test_alloc_unused_freed_at_scope_end(self):
        """alloc that's never tagged still consumes cleanly via scope ref."""
        hw = Worker(WorkerSpec(3))
        hw.init()

        def orch(o, args, cfg):
            o.alloc((16,), DataType.UINT8)
            o.alloc((32,), DataType.FLOAT32)
            # No submits using these — synthetic slots' fanout_total = 1 (scope only)
            # scope_end's release_ref alone hits the threshold (sim self + scope = 2 = total + 1).

        hw.run(hw.register(orch, kind="orch"))
        hw.close()
        # If munmap leaks or the slot doesn't reach CONSUMED, drain hangs above.

    def test_alloc_across_runs_does_not_leak(self):
        """Repeated runs each alloc + use; slots must be released between runs."""
        marker_shm, marker_buf = _make_shared_counter()

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args: _increment_counter(marker_shm.buf), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                inter = o.alloc((64,), DataType.FLOAT32)
                args = TaskArgs()
                args.add_tensor(inter.tensor((64,), DataType.FLOAT32), TensorArgType.INPUT)
                o.submit_sub(handle, args)

            root_entry = hw.register(orch, kind="orch")
            for _ in range(8):
                hw.run(root_entry)

            hw.close()
            assert _read_counter(marker_buf) == 8
        finally:
            marker_shm.close()
            marker_shm.unlink()


# ---------------------------------------------------------------------------
# Test: sub callable receives args blob correctly
# ---------------------------------------------------------------------------


class TestSubCallableArgs:
    def test_sub_callable_receives_tensor_metadata(self):
        """Sub callable receives MappedArgs with correct tensor count and shape."""
        from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited  # noqa: PLC0415

        result_shm, result_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def check_args(args):
                # Verify args decoded correctly: 1 tensor, shape (4,), and no scalars.
                if len(args) == 1 and args.scalar_count() == 0:
                    t = args[0]
                    if len(t.shapes) == 1 and t.shapes[0] == 4:
                        _increment_counter(result_shm.buf)

            handle = hw.register(check_args, kind="sub")
            hw.init()

            # Use a synthetic non-zero pointer — the sub callable only checks metadata (shapes),
            # never dereferences the buffer, so a FORK_SHM ref over a fake VA is enough.
            cref = wrap_fork_inherited(0xCAFE0000, 16, mint_owner_instance_id(), 1, "L3").tensor((4,), DataType.FLOAT32)

            def orch(o, args, cfg):
                sub_args = TaskArgs()
                sub_args.add_tensor(cref, TensorArgType.INPUT)
                o.submit_sub(handle, sub_args)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(result_buf) == 1, "Sub callable did not receive correct args"
        finally:
            result_shm.close()
            result_shm.unlink()

    def test_sub_callable_receives_scalar(self):
        """Sub callable receives TaskArgs with a scalar value."""
        result_shm, result_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def check_scalar(args):
                if args.scalar_count() == 1 and args.scalar(0) == 42:
                    _increment_counter(result_shm.buf)

            handle = hw.register(check_scalar, kind="sub")
            hw.init()

            def orch(o, args, cfg):
                sub_args = TaskArgs()
                sub_args.add_scalar(42)
                o.submit_sub(handle, sub_args)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(result_buf) == 1, "Sub callable did not receive correct scalar"
        finally:
            result_shm.close()
            result_shm.unlink()

    def test_sub_callable_empty_args(self):
        """Sub callable receives empty TaskArgs when no args submitted."""
        result_shm, result_buf = _make_shared_counter()
        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

            def check_empty(args):
                if args.tensor_count() == 0 and args.scalar_count() == 0:
                    _increment_counter(result_shm.buf)

            handle = hw.register(check_empty, kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub(handle)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read_counter(result_buf) == 1, "Sub callable did not receive empty args"
        finally:
            result_shm.close()
            result_shm.unlink()


# ---------------------------------------------------------------------------
# Test: _CTRL_REGISTER digest-owned child slots
# ---------------------------------------------------------------------------


@requires_sim_binaries
class TestChipChildCopyHandles:
    """An L3 copy names both ends by handle; the forked chip child resolves each one itself."""

    def test_round_trip_through_the_forked_chip_child(self, monkeypatch):
        # The device pointer the child's malloc returns is meaningful only in the child, and the
        # host backing is mapped at the owner's address only in the parent — so a round trip that
        # comes back byte-for-byte proves both ends resolved on the side that owns them.
        payload = bytes(range(64))
        with fake_chip_l3(monkeypatch) as hw:
            device = hw.device_memory(worker_id=0).malloc(64)
            src = hw.create_buffer(64)
            dst = hw.create_buffer(64)
            src_shm, dst_shm = src.shm, dst.shm
            assert src_shm is not None
            assert dst_shm is not None
            src_view, dst_view = src_shm.buf, dst_shm.buf
            assert src_view is not None
            assert dst_view is not None
            with src_view, dst_view:
                src_view[:64] = payload
                assert bytes(dst_view[:64]) != payload
                hw.copy_to(device, src)
                hw.copy_from(dst, device)
                assert bytes(dst_view[:64]) == payload


class TestChipMainLoopDigestRegister:
    """Direct white-box tests on _run_chip_main_loop dynamic registration."""

    @staticmethod
    def _build_mailbox():
        from simpler.worker import _IDLE, _OFF_STATE, _buffer_field_addr, _mailbox_store_i32  # noqa: PLC0415

        shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
        buf = shm.buf
        assert buf is not None
        # Loop reads the state field via a raw address (atomic_int32 in C++),
        # so we hand it the absolute address and let it cast back inside.
        state_addr = _buffer_field_addr(buf, _OFF_STATE)
        _mailbox_store_i32(state_addr, _IDLE)
        return shm, buf, state_addr

    @staticmethod
    def _send_ctrl_register(
        buf,
        state_addr,
        shm_name: str,
        *,
        payload_size: int,
        digest: bytes = b"\x07" * 32,
    ):
        """Stage a CTRL_REGISTER request and flip the state to CONTROL_REQUEST."""
        from simpler.worker import (  # noqa: PLC0415
            _CONTROL_REQUEST,
            _CTRL_OFF_ARG0,
            _CTRL_REGISTER,
            _CTRL_SHM_NAME_BYTES,
            _OFF_ARGS,
            _OFF_CALLABLE,
            _OFF_CONTROL_CALLABLE_HASH,
            _mailbox_store_i32,
        )

        struct.pack_into("Q", buf, _OFF_CALLABLE, _CTRL_REGISTER)
        struct.pack_into("Q", buf, _CTRL_OFF_ARG0, int(payload_size))
        assert len(digest) == 32
        buf[_OFF_CONTROL_CALLABLE_HASH : _OFF_CONTROL_CALLABLE_HASH + len(digest)] = digest
        encoded = shm_name.encode("utf-8")
        assert len(encoded) + 1 <= _CTRL_SHM_NAME_BYTES
        buf[_OFF_ARGS : _OFF_ARGS + len(encoded)] = encoded
        buf[_OFF_ARGS + len(encoded) : _OFF_ARGS + _CTRL_SHM_NAME_BYTES] = b"\x00" * (
            _CTRL_SHM_NAME_BYTES - len(encoded)
        )
        _mailbox_store_i32(state_addr, _CONTROL_REQUEST)

    @staticmethod
    def _send_ctrl_unregister(buf, state_addr, digest: bytes = b"\x07" * 32):
        from simpler.worker import (  # noqa: PLC0415
            _CONTROL_REQUEST,
            _CTRL_UNREGISTER,
            _OFF_CALLABLE,
            _OFF_CONTROL_CALLABLE_HASH,
            _mailbox_store_i32,
        )

        struct.pack_into("Q", buf, _OFF_CALLABLE, _CTRL_UNREGISTER)
        assert len(digest) == 32
        buf[_OFF_CONTROL_CALLABLE_HASH : _OFF_CONTROL_CALLABLE_HASH + len(digest)] = digest
        _mailbox_store_i32(state_addr, _CONTROL_REQUEST)

    @staticmethod
    def _wait_for_done_and_reset(buf, state_addr, timeout: float = 5.0):
        """Block until the loop publishes _CONTROL_DONE, then read the error
        code and reset the mailbox to _IDLE so the next round can start."""
        import time  # noqa: PLC0415

        from simpler.worker import (  # noqa: PLC0415
            _CONTROL_DONE,
            _IDLE,
            _OFF_ERROR,
            _mailbox_load_i32,
            _mailbox_store_i32,
        )

        deadline = time.monotonic() + timeout
        while _mailbox_load_i32(state_addr) != _CONTROL_DONE:
            if time.monotonic() > deadline:
                raise TimeoutError("loop did not publish CONTROL_DONE")
            time.sleep(0.001)
        err_code = struct.unpack_from("i", buf, _OFF_ERROR)[0]
        _mailbox_store_i32(state_addr, _IDLE)
        return err_code

    @staticmethod
    def _read_error_message(buf) -> str:
        raw = bytes(buf[MAILBOX_OFF_ERROR_MSG : MAILBOX_OFF_ERROR_MSG + MAILBOX_ERROR_MSG_SIZE])
        return raw.split(b"\x00", 1)[0].decode("utf-8", "replace")

    @staticmethod
    def _shutdown(state_addr):
        from simpler.worker import _SHUTDOWN, _mailbox_store_i32  # noqa: PLC0415

        _mailbox_store_i32(state_addr, _SHUTDOWN)

    @staticmethod
    def _spawn_loop(
        cw,
        buf,
        state_addr,
        registry=None,
        identity_table=None,
        identity_refs=None,
        *,
        chip_platform="",
        chip_runtime="",
        fork_inherited=True,
    ):
        from simpler.buffer import mint_owner_instance_id  # noqa: PLC0415
        from simpler.worker import _run_chip_main_loop  # noqa: PLC0415

        if registry is None:
            registry = {}
        if identity_table is None:
            identity_table = {}
        if identity_refs is None:
            identity_refs = {}
        t = threading.Thread(
            target=_run_chip_main_loop,
            args=(
                cw,
                buf,
                worker_mod._buffer_field_addr(buf, 0),
                state_addr,
                0,
                registry,
                identity_table,
                identity_refs,
                mint_owner_instance_id(),
            ),
            kwargs={
                "chip_platform": chip_platform,
                "chip_runtime": chip_runtime,
                "fork_inherited": fork_inherited,
                "provider_region_store": _chip_loop_provider_region_store(chip_platform=chip_platform),
            },
            daemon=True,
        )
        t.start()
        return t

    @pytest.mark.parametrize("fork_inherited", [True, False], ids=["fork", "exec"])
    def test_register_uses_payload_size_and_allocates_local_slot(self, fork_inherited):
        from unittest.mock import MagicMock  # noqa: PLC0415

        from simpler.task_interface import CoreCallable

        cw = MagicMock()
        code = bytes.fromhex("00f06140")
        child = CoreCallable.build(signature=[], binary=code)
        callable_obj = ChipCallable.build(signature=[], func_name="entry", binary=b"host", children=[(1, child)])
        digest = _chip_digest(callable_obj, platform="a5", runtime="host_build_graph")
        payload_shm = _chip_payload_shm(callable_obj)
        shm, buf, state_addr = self._build_mailbox()
        try:
            t = self._spawn_loop(
                cw, buf, state_addr, chip_platform="a5", chip_runtime="host_build_graph", fork_inherited=fork_inherited
            )
            try:
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    digest=digest,
                    payload_size=int(callable_obj.buffer_size()),
                )
                err = self._wait_for_done_and_reset(buf, state_addr)
                assert err == 0
                assert cw.unregister_callable.call_count == 0
                cw.register_callable_from_blob.assert_called_once()
                assert cw.register_callable_from_blob.call_args.args[0] == 0
            finally:
                self._shutdown(state_addr)
                t.join(timeout=2.0)
        finally:
            shm.close()
            shm.unlink()
            payload_shm.close()
            payload_shm.unlink()

    def test_register_reads_only_declared_payload_size(self):
        from unittest.mock import MagicMock  # noqa: PLC0415

        cw = MagicMock()
        cw.unregister_callable = MagicMock()
        cw.register_callable_from_blob = MagicMock()

        callable_obj = _unique_chip_callable(7)
        payload = ctypes.string_at(int(callable_obj.buffer_ptr()), int(callable_obj.buffer_size()))
        digest = _chip_digest(callable_obj)
        payload_shm = SharedMemory(create=True, size=len(payload) + 4096)
        payload_buf = payload_shm.buf
        assert payload_buf is not None
        try:
            payload_buf[: len(payload)] = payload
            payload_buf[len(payload) : len(payload) + 4096] = b"\xff" * 4096
        finally:
            payload_buf.release()
        shm, buf, state_addr = self._build_mailbox()
        try:
            t = self._spawn_loop(cw, buf, state_addr)
            try:
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    digest=digest,
                    payload_size=len(payload),
                )
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                cw.register_callable_from_blob.assert_called_once()
            finally:
                self._shutdown(state_addr)
                t.join(timeout=2.0)
        finally:
            shm.close()
            shm.unlink()
            payload_shm.close()
            payload_shm.unlink()

    def test_register_rejects_digest_descriptor_mismatch(self):
        from unittest.mock import MagicMock  # noqa: PLC0415

        cw = MagicMock()
        cw.unregister_callable = MagicMock()
        cw.register_callable_from_blob = MagicMock()

        callable_obj = _unique_chip_callable(7)
        wrong_digest = _chip_digest(_unique_chip_callable(8))
        payload_shm = _chip_payload_shm(callable_obj)
        shm, buf, state_addr = self._build_mailbox()
        registry = {}
        identity_table = {}
        identity_refs = {}
        try:
            t = self._spawn_loop(cw, buf, state_addr, registry, identity_table, identity_refs)
            try:
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    payload_size=int(callable_obj.buffer_size()),
                    digest=wrong_digest,
                )
                err = self._wait_for_done_and_reset(buf, state_addr)
                assert err == 1
                assert "HASHID_DESCRIPTOR_MISMATCH" in self._read_error_message(buf)
                cw.register_callable_from_blob.assert_not_called()
                cw.unregister_callable.assert_not_called()
                assert registry == {}
                assert identity_table == {}
                assert identity_refs == {}
            finally:
                self._shutdown(state_addr)
                t.join(timeout=2.0)
        finally:
            shm.close()
            shm.unlink()
            payload_shm.close()
            payload_shm.unlink()

    def test_duplicate_register_increments_ref_without_reprepare(self):
        from unittest.mock import MagicMock  # noqa: PLC0415

        cw = MagicMock()
        cw.unregister_callable = MagicMock()
        cw.register_callable_from_blob = MagicMock()

        callable_obj = _unique_chip_callable(7)
        digest = _chip_digest(callable_obj)
        payload_shm = _chip_payload_shm(callable_obj)
        payload_size = int(callable_obj.buffer_size())
        shm, buf, state_addr = self._build_mailbox()
        try:
            t = self._spawn_loop(cw, buf, state_addr)
            try:
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    payload_size=payload_size,
                    digest=digest,
                )
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    payload_size=payload_size,
                    digest=digest,
                )
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                assert cw.unregister_callable.call_count == 0
                assert cw.register_callable_from_blob.call_count == 1
            finally:
                self._shutdown(state_addr)
                t.join(timeout=2.0)
        finally:
            shm.close()
            shm.unlink()
            payload_shm.close()
            payload_shm.unlink()

    def test_unregister_removes_only_after_last_digest_ref(self):
        from unittest.mock import MagicMock  # noqa: PLC0415

        cw = MagicMock()
        cw.unregister_callable = MagicMock()
        cw.register_callable_from_blob = MagicMock()

        callable_obj = _unique_chip_callable(7)
        digest = _chip_digest(callable_obj)
        payload_shm = _chip_payload_shm(callable_obj)
        payload_size = int(callable_obj.buffer_size())
        shm, buf, state_addr = self._build_mailbox()
        try:
            t = self._spawn_loop(cw, buf, state_addr)
            try:
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    payload_size=payload_size,
                    digest=digest,
                )
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                self._send_ctrl_register(
                    buf,
                    state_addr,
                    shm_name=payload_shm.name,
                    payload_size=payload_size,
                    digest=digest,
                )
                assert self._wait_for_done_and_reset(buf, state_addr) == 0

                self._send_ctrl_unregister(buf, state_addr, digest=digest)
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                assert cw.unregister_callable.call_count == 0

                self._send_ctrl_unregister(buf, state_addr, digest=digest)
                assert self._wait_for_done_and_reset(buf, state_addr) == 0
                cw.unregister_callable.assert_called_once_with(0)
            finally:
                self._shutdown(state_addr)
                t.join(timeout=2.0)
        finally:
            shm.close()
            shm.unlink()
            payload_shm.close()
            payload_shm.unlink()


def test_a_failed_diagnostic_sidecar_write_fails_the_task_not_the_loop(tmp_path):
    """A rankN/dN write failure is this task's error, not the loop's.

    The sidecar is written while the task config is read, before anything the
    task itself does. An exception escaping there leaves ``_run_mailbox_loop``
    without publishing TASK_DONE or an error message, so the parent waits on a
    mailbox that never completes — a far worse outcome than the diagnostic
    artifact this path exists to produce.
    """
    from unittest.mock import MagicMock  # noqa: PLC0415

    # rank0 as a regular file makes os.makedirs("<prefix>/rank0/d0") raise,
    # while output_prefix itself stays a directory the host log setter accepts.
    (tmp_path / "rank0").write_text("")

    shm = SharedMemory(create=True, size=worker_mod.mailbox_size(worker_mod._BOOTSTRAP_SETS))
    buf = shm.buf
    assert buf is not None
    mailbox_addr = _mailbox_addr(shm)
    state_addr = mailbox_addr + _OFF_STATE
    frame_state_addr = mailbox_addr + worker_mod.MAILBOX_FRAME_SIZE + _OFF_STATE
    entry_offset = worker_mod.MAILBOX_RUN_ENTRY_TABLE_OFFSET
    entry_addr = mailbox_addr + entry_offset
    entry_generation = 3
    _mailbox_store_i32(state_addr, worker_mod._IDLE)

    digest = bytes([0x42]) * worker_mod.CALLABLE_HASH_DIGEST_BYTES
    # The run's identity goes on its run-state entry, the payload on a request frame, and the
    # frame's header is what binds the two. Published in that order, state word last.
    entry = buf[entry_offset : entry_offset + worker_mod.MAILBOX_RUN_ENTRY_STRIDE]
    try:
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_RUN_ID, 5)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_SLOT_ID, 0)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_LEASE_GENERATION, 11)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_DISPATCH_ID, 1)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_TASK_SLOT, 3)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_GROUP_INDEX, 0)
        struct.pack_into("=Q", entry, worker_mod._OFF_ENTRY_GROUP_SIZE, 1)
    finally:
        entry.release()
    _mailbox_store_i32(entry_addr + worker_mod._OFF_ENTRY_ACCEPTED, 0)
    _mailbox_store_u64(entry_addr + worker_mod._OFF_ENTRY_FRAME_CONSUMED_GENERATION, 0)
    _mailbox_store_i32(entry_addr + worker_mod._OFF_ENTRY_STATE, worker_mod._IDLE)
    _mailbox_store_u64(entry_addr + worker_mod._OFF_ENTRY_GENERATION, entry_generation)

    frame = buf[worker_mod.MAILBOX_FRAME_SIZE : 2 * worker_mod.MAILBOX_FRAME_SIZE]
    try:
        frame[worker_mod._OFF_TASK_CALLABLE_HASH : worker_mod._OFF_TASK_ARGS_BLOB] = digest
        struct.pack_into("=ii", frame, worker_mod._OFF_TASK_ARGS_BLOB, 0, 0)
        cfg_values = [0] * 8
        cfg_values[0] = 4  # enable_chip_swimlane
        worker_mod._CFG_FMT.pack_into(frame, worker_mod._OFF_CONFIG, *cfg_values, str(tmp_path).encode())
        worker_mod._PIPELINE_LEASE_FMT.pack_into(frame, worker_mod._OFF_PIPELINE_LEASE, 0, 0, 11)
        struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_ENTRY_INDEX, 0)
        struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_ENTRY_GENERATION, entry_generation)
        struct.pack_into("=Q", frame, worker_mod._OFF_FRAME_GENERATION, 1)
    finally:
        frame.release()

    thread = threading.Thread(
        target=worker_mod._run_chip_main_loop,
        args=(
            MagicMock(),
            buf,
            mailbox_addr,
            state_addr,
            0,
            {},
            {digest: 7},
            {digest: 1},
            worker_mod.mint_owner_instance_id(),
        ),
        kwargs={
            "chip_platform": "a2a3",
            "chip_runtime": "",
            "prepared": {7},
            "chip_rank": 0,
            "provider_region_store": _chip_loop_provider_region_store(chip_platform="a2a3"),
        },
        daemon=True,
    )
    try:
        _mailbox_store_i32(frame_state_addr, worker_mod._TASK_READY)
        thread.start()
        deadline = time.monotonic() + 5.0
        # The run terminates on its entry. The frame comes back before that and is reusable, so
        # waiting on the frame's own word would be waiting on transport, not on this run.
        while _mailbox_load_i32(entry_addr + worker_mod._OFF_ENTRY_STATE) != worker_mod._TASK_FAILED:
            assert time.monotonic() < deadline, "loop exited without publishing a terminal state"
            time.sleep(0.001)
        # The ACK is the child's last access to the frame, so observing it means every store into
        # the frame has already landed.
        assert _mailbox_load_u64(entry_addr + worker_mod._OFF_ENTRY_FRAME_CONSUMED_GENERATION) == 1, (
            "the request frame was not handed back"
        )
        assert _mailbox_load_i32(frame_state_addr) == worker_mod._IDLE

        entry = buf[entry_offset : entry_offset + worker_mod.MAILBOX_RUN_ENTRY_STRIDE]
        try:
            error_code = struct.unpack_from("i", entry, worker_mod._OFF_ENTRY_ERROR)[0]
            raw = bytes(
                entry[
                    worker_mod._OFF_ENTRY_ERROR_TEXT : worker_mod._OFF_ENTRY_ERROR_TEXT
                    + worker_mod.MAILBOX_ERROR_MSG_SIZE
                ]
            )
        finally:
            entry.release()
        assert error_code == 1
        assert raw.split(b"\x00", 1)[0].decode("utf-8", "replace").startswith("chip_process dev=0")
        assert not (tmp_path / "rank0" / "d0").exists()
        assert thread.is_alive()
    finally:
        _mailbox_store_i32(state_addr, worker_mod._SHUTDOWN)
        thread.join(5.0)
        assert not thread.is_alive()
        shm.close()
        shm.unlink()


def test_the_cpp_pre_bind_level_word_is_the_ladder_word_for_l3():
    """`host_span_names.h` hand-writes the L3 word a third time, as its pre-bind default.

    `WorkerLevel` is the source of truth and `strace_timing.py`'s copy is pinned to
    it by its own test, but the C++ default is pinned to nothing — so a level word
    could be renamed in Python while C++ keeps emitting the old one until a Worker
    binds the prefix. Every span emitted before that binding would carry the stale
    word, and no test would notice.

    Read in a child process on purpose: the prefix freezes on first bind, so any
    test in this process that constructed a Worker would leave the *bound* word
    here instead of the default. Passing an empty word binds nothing (the setter
    returns early) while the binding still reports what is currently in effect.
    """
    source = "from _task_interface import _set_host_span_level_prefix as bind; print(bind(''), end='')"
    completed = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, check=True, timeout=120)

    assert completed.stdout == WorkerLevel.node.name, (
        f"C++ pre-bind level word is {completed.stdout!r}, ladder says {WorkerLevel.node.name!r}"
    )


@pytest.mark.parametrize(
    ("recovery_required", "ccu_started", "activation_raises"),
    [
        (False, False, False),
        (True, False, False),
        (False, False, True),
        (True, False, True),
        (False, True, False),
        (True, True, False),
        (False, True, True),
    ],
    ids=[
        "native-stopped",
        "native-unconfirmed",
        "activation-stopped",
        "activation-unconfirmed",
        "ccu-started",
        "ccu-unconfirmed",
        "ccu-started-activation-raises",
    ],
)
def test_child_host_use_retirement_consumes_native_failure_proof(
    monkeypatch, request, recovery_required, ccu_started, activation_raises
):
    from unittest.mock import Mock

    imports = worker_mod.ImportRegistry
    uses = set()
    mappings = SimpleNamespace(
        acquire=lambda identity, _args: uses.add(identity),
        release=uses.discard,
        require_closed=lambda: None,
    )

    def with_host_mappings(context):
        registry = imports(context)
        registry.host_mappings = mappings
        return registry

    monkeypatch.setattr(worker_mod, "ImportRegistry", with_host_mappings)
    monkeypatch.setattr(
        _FakeChipRun, "_owner_recovery_required", property(lambda _self: recovery_required), raising=False
    )
    if ccu_started:
        harness = request.getfixturevalue("ccu_run_frames")
    else:
        harness = _TwoFrameLoopHarness()
        request.addfinalizer(harness.close)
    launch_error = RuntimeError("injected launch failure")
    if activation_raises:
        monkeypatch.setattr(_FakeChipRun, "activate", Mock(side_effect=launch_error))
    else:
        harness.cw.launch_errors[(0, 11)] = launch_error
    harness.publish(0, 1)
    harness.start()
    harness.wait_state(0, worker_mod._TASK_FAILED)
    assert bool(uses) == (recovery_required or ccu_started)
    expected = worker_mod.MAILBOX_ERROR_EXECUTION_UNCONFIRMED if recovery_required and not ccu_started else 1
    assert harness.error_code(0) == expected
    if ccu_started:
        assert [call.args[-1] for call in harness.cw.control_ccu_run_set.call_args_list] == [1]


@pytest.mark.parametrize("prepared", [False, True], ids=["queued", "prepared"])
@pytest.mark.parametrize("cleanup", ["released", "retained", "raises"])
def test_peer_cancel_before_activation_preserves_owner_proof(monkeypatch, prepared, cleanup):
    imports = worker_mod.ImportRegistry
    uses = set()
    releases = []

    def release(identity):
        releases.append(identity)
        uses.discard(identity)

    def with_host_mappings(context):
        registry = imports(context)
        registry.host_mappings = SimpleNamespace(
            acquire=lambda identity, _args: uses.add(identity), release=release, require_closed=lambda: None
        )
        return registry

    monkeypatch.setattr(worker_mod, "ImportRegistry", with_host_mappings)
    monkeypatch.setattr(_FakeChipRun, "_owner_recovery_required", property(lambda _run: cleanup != "released"))
    abandon = _FakeChipRun.abandon

    def abandon_with_cleanup(run):
        abandon(run)
        if cleanup == "raises":
            raise RuntimeError("unlaunched owner cleanup failed")

    monkeypatch.setattr(_FakeChipRun, "abandon", abandon_with_cleanup)
    harness = _TwoFrameLoopHarness(supports_concurrent_native_prepare=prepared)
    terminals = []
    store = worker_mod._mailbox_store_i32

    def observe_terminal(address, value):
        if address == harness.state_addr(1) and value in (worker_mod._TASK_DONE, worker_mod._TASK_FAILED):
            terminals.append(value)
        store(address, value)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe_terminal)
    try:
        harness.publish(0, 1)
        struct.pack_into("=Q", harness.buf, harness._entry_offset(0) + worker_mod._OFF_ENTRY_RUN_ID, 6)
        harness.start()
        assert harness.cw.launched[0].wait(5.0)
        harness.publish(1, 2, state=worker_mod._PREPARE_READY)
        harness.wait_state(1, worker_mod._FRAME_STAGED)
        target = next(run for run in harness.cw._runs if run.submission.slot_id == 1)
        assert (target.token is not None) is prepared
        target_identity = next(identity for identity in uses if identity.slot_id == 1)
        _mailbox_store_i32(target.peer_cancel_address, 1)
        _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
        harness.wait_state(1, worker_mod._TASK_FAILED)
        assert not harness.cw.launched[1].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(1)) == 0
        assert (target_identity in uses) is (cleanup != "released")
        expected = 1 if cleanup == "released" else worker_mod.MAILBOX_ERROR_EXECUTION_UNCONFIRMED
        assert harness.error_code(1) == expected
        assert releases.count(target_identity) == int(cleanup == "released")
        assert sum(event == ("finalize", 1) for event in harness.cw.events) == int(prepared)
        # A healthy predecessor remains in flight; cancellation is not its completion.
        if cleanup != "raises":
            assert not harness.cw.finalized[0].is_set()
            harness.cw.completed[0].set()
            harness.wait_state(0, worker_mod._TASK_DONE)
        harness.stop()
        assert terminals == [worker_mod._TASK_FAILED]
    finally:
        harness.close()


@contextlib.contextmanager
def _two_card_mailbox_worker():
    harnesses = (
        _TwoFrameLoopHarness(supports_concurrent_native_prepare=True),
        _TwoFrameLoopHarness(supports_concurrent_native_prepare=True),
    )
    native_worker = worker_mod._Worker(3, 1 << 20)
    try:
        for h in harnesses:
            native_worker.add_next_level_worker(h.mailbox_addr, worker_mod.mailbox_size(2), -1, 2, True)
            h.start()
        native_worker.configure_pipeline_depth(2)
        native_worker.init()
        yield harnesses[0], harnesses[1], native_worker.get_orchestrator()
    finally:
        with contextlib.suppress(BaseException):
            native_worker.close()
        harnesses[1].close()
        harnesses[0].close()


@pytest.mark.parametrize("grouped", [False, True], ids=["singles", "group"])
def test_local_chips_launch_independently_and_drain_on_peer_prepare_failure(monkeypatch, grouped):
    preparing = threading.Event()
    release = threading.Event()
    peer_cancelled = threading.Event()

    with _two_card_mailbox_worker() as (fast, slow, orch):
        observe = _FakeChipRun.observe

        def fail_prepare(_run):
            preparing.set()
            assert release.wait(10.0)
            raise worker_mod.RunPreparationRefused("second chip refused preparation")

        def observe_cancel(run):
            if run._lane is fast.cw and _mailbox_load_i32(run.peer_cancel_address):
                peer_cancelled.set()
            return observe(run)

        monkeypatch.setattr(slow.cw, "_prepare", fail_prepare)
        monkeypatch.setattr(_FakeChipRun, "observe", observe_cancel)
        task = orch._begin_run()
        orch._scope_begin()
        chip = (fast.digest, "CHIP_CALLABLE", "LOCAL_CHIP")
        completion = TaskCompletion()
        try:
            if grouped:
                orch.submit_next_level_group(
                    *chip, [TaskArgs(), TaskArgs()], CallConfig(), [1, 0], completion=completion
                )
            else:
                orch.submit_next_level(*chip, TaskArgs(), CallConfig(), 1, completion=completion)
                assert preparing.wait(5.0)
                orch.submit_next_level(*chip, TaskArgs(), CallConfig(), 0)
            orch._scope_end()
            orch._close_run_submission(task.id)
            assert preparing.wait(5.0)
            assert fast.cw.launched[0].wait(5.0)
            assert not completion.done
            release.set()
            assert peer_cancelled.wait(5.0)
        finally:
            release.set()
            fast.cw.completed[0].set()
        with pytest.raises(RuntimeError, match="second chip refused preparation"):
            orch._wait_run_for(task, 5.0)
        orch._release_run(task.id)
        with pytest.raises(RuntimeError, match="second chip refused preparation"):
            completion.wait(0)
        assert fast.cw.finalized[0].is_set() and not slow.cw.launched[0].is_set()


def test_parent_cancel_drains_launched_group_member_and_discards_unstarted_peer(monkeypatch):
    prepare_entered_1 = threading.Event()
    release_prepare_1 = threading.Event()
    terminals = ([], [])
    store = worker_mod._mailbox_store_i32
    entry_count = (worker_mod.mailbox_size(2) - worker_mod.MAILBOX_RUN_ENTRY_TABLE_OFFSET) // (
        worker_mod.MAILBOX_RUN_ENTRY_STRIDE
    )
    try:
        with _two_card_mailbox_worker() as (harness0, harness1, native_orch):
            entry_addrs = (
                {harness0.state_addr(i) for i in range(entry_count)},
                {harness1.state_addr(i) for i in range(entry_count)},
            )

            def observe_store(address, value):
                if address in entry_addrs[1] and value == worker_mod._FRAME_STAGED:
                    # Pause the second member just before its local activation check.
                    prepare_entered_1.set()
                    assert release_prepare_1.wait(5.0)
                for idx in (0, 1):
                    if address in entry_addrs[idx] and value in (worker_mod._TASK_DONE, worker_mod._TASK_FAILED):
                        terminals[idx].append(value)
                store(address, value)

            monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe_store)
            task = native_orch._begin_run()
            run_id = task.id
            native_orch._scope_begin()
            native_orch.submit_next_level_group(
                harness0.digest, "CHIP_CALLABLE", "LOCAL_CHIP", [TaskArgs(), TaskArgs()], CallConfig(), [0, 1]
            )
            native_orch._scope_end()
            native_orch._close_run_submission(run_id)
            assert harness0.cw.launched[0].wait(5.0) and prepare_entered_1.wait(5.0)

            native_orch._request_parent_cancel(run_id)
            release_prepare_1.set()
            harness0.cw.completed[0].set()
            with pytest.raises(RuntimeError):
                assert native_orch._wait_run_for(task, 5.0)
            native_orch._release_run(run_id)
            assert harness0.cw.finalized[0].is_set() and not harness1.cw.launched[0].is_set()
            assert terminals == ([worker_mod._TASK_DONE], [worker_mod._TASK_FAILED])
    finally:
        release_prepare_1.set()


@pytest.mark.parametrize("use_template", [False, True], ids=["members", "shared-template"])
def test_open_callback_receives_group_completion_after_both_chips(use_template):
    from uuid import uuid4

    with _two_card_mailbox_worker() as (first, last, orch):
        task = orch._begin_run()
        run_id = task.id
        orch._scope_begin()
        completion = TaskCompletion()
        chip = (first.digest, "CHIP_CALLABLE", "LOCAL_CHIP")
        if use_template:
            plan = GroupTaskArgs()
            plan.add_scalar([17, 41])
            group, _, _ = plan._local_group(
                [0, 1], [], uuid4().hex, None, worker_mod.ProvenanceTable(), worker_mod._RunBufferUses(), None
            )
            orch.submit_next_level_group(*chip, group, CallConfig(), [], completion=completion)
        else:
            members = [TaskArgs(), TaskArgs()]
            for args, value in zip(members, (17, 41)):
                args.add_scalar(value)
            orch.submit_next_level_group(*chip, members, CallConfig(), [0, 1], completion=completion)
        orch._scope_end()
        try:
            for harness, expected in ((first, 17), (last, 41)):
                assert harness.cw.launched[0].wait(5.0)
                assert harness.cw._runs[0].submission.args.scalar(0) == expected
            first.cw.completed[0].set()
            assert first.cw.finalized[0].wait(5.0)
            assert not completion.wait(0)
            last.cw.completed[0].set()
            assert completion.wait(5.0)
            assert last.cw.finalized[0].is_set()
        finally:
            first.cw.completed[0].set()
            last.cw.completed[0].set()
            orch._close_run_submission(run_id)
            assert orch._wait_run_for(task, 5.0)
            orch._release_run(run_id)
        assert completion.done


def test_two_card_mailbox_open_callback_receives_worker0_reply_before_returning():
    with _two_card_mailbox_worker() as (harness0, harness1, native_orch):
        task = native_orch._begin_run()
        run_id = task.id
        native_orch._scope_begin()
        native_orch.submit_next_level(harness0.digest, "CHIP_CALLABLE", "LOCAL_CHIP", TaskArgs(), CallConfig(), 0)
        assert harness0.cw.launched[0].wait(2.0), "worker 0 task did not launch before submission closed"
        harness0.cw.completed[0].set()
        native_orch._scope_end()
        native_orch._close_run_submission(run_id)
        assert native_orch._wait_run_for(task, 5.0)
        native_orch._release_run(run_id)
        assert not harness1.cw.launched[0].is_set()


@pytest.fixture
def peer_cancel_ccu_loop(monkeypatch):
    import simpler.ccu as ccu_mod

    harness = _TwoFrameLoopHarness()
    harness.cw.register_ccu_callable = lambda *_args: 17
    monkeypatch.setattr(worker_mod, "_require_base_communicator", lambda _handle: 1)
    monkeypatch.setattr(ccu_mod, "runtime_build_identity", lambda: (bytes(32), bytes(32)))
    try:
        harness.start()
        yield harness
    finally:
        harness.close()


def test_peer_cancel_on_initial_submission_does_not_reinsert_terminal_run(monkeypatch):
    harness = _TwoFrameLoopHarness()
    terminals = []
    store = worker_mod._mailbox_store_i32

    def observe_terminal(address, value):
        if address == harness.state_addr(0) and value in (worker_mod._TASK_DONE, worker_mod._TASK_FAILED):
            terminals.append(value)
        store(address, value)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe_terminal)
    try:
        harness.publish(0, 1)
        request = harness.mailbox_addr + harness._entry_offset(0) + worker_mod._OFF_ENTRY_PEER_CANCEL_REQUESTED
        _mailbox_store_i32(request, 1)
        harness.start()
        harness.wait_state(0, worker_mod._TASK_FAILED)
        assert not harness.cw.launched[0].is_set()
        assert _mailbox_load_i32(harness.accepted_addr(0)) == 0
        assert harness.cw._runs == []
        harness.stop()
        assert terminals == [worker_mod._TASK_FAILED]
    finally:
        harness.close()


@pytest.mark.parametrize("discard_fails", [False, True])
def test_peer_cancel_before_activation_discards_unstarted_ccu(monkeypatch, peer_cancel_ccu_loop, discard_fails):
    from unittest.mock import Mock

    harness = peer_cancel_ccu_loop
    reclaim = Mock()
    harness.cw.reclaim_stopped_ccu_owners = reclaim
    payload = worker_mod._CCU_DOMAIN_REQUEST.pack(8, 0, 9, harness.digest, 0)
    payload += struct.pack("<QIII2I", 7, 2, 0, 0, 0, 1)
    harness.publish_ccu_control(payload)
    harness.wait_control_state(worker_mod._CONTROL_DONE)
    assert struct.unpack_from("i", harness.buf, worker_mod._OFF_ERROR)[0] == 0
    _mailbox_store_i32(harness.mailbox_addr + _OFF_STATE, worker_mod._IDLE)
    harness.publish(0, 1)
    assert harness.cw.launched[0].wait(5.0)
    args = TaskArgs().with_ccu_bindings([(8, 17, 0)])
    monkeypatch.setattr(worker_mod, "read_args_from_blob", lambda *_args: args)
    controls = []
    harness.cw.prepare_ccu_run_set = lambda *_args: 71

    def control(_communicator, run_set, operation):
        controls.append((run_set, operation))
        if discard_fails:
            raise RuntimeError("CCU discard is unconfirmed")
        return 0

    harness.cw.control_ccu_run_set = control
    terminals = []
    store = worker_mod._mailbox_store_i32

    def observe_terminal(address, value):
        if address == harness.state_addr(1) and value in (worker_mod._TASK_DONE, worker_mod._TASK_FAILED):
            terminals.append(value)
        store(address, value)

    monkeypatch.setattr(worker_mod, "_mailbox_store_i32", observe_terminal)
    harness.publish(1, 2, state=worker_mod._PREPARE_READY)
    harness.wait_state(1, worker_mod._FRAME_STAGED)
    target = next(run for run in harness.cw._runs if run.submission.slot_id == 1)
    _mailbox_store_i32(target.peer_cancel_address, 1)
    _mailbox_store_i32(harness.state_addr(1), worker_mod._ACTIVATE)
    harness.wait_state(1, worker_mod._TASK_FAILED)
    assert not harness.cw.launched[1].is_set()
    if discard_fails:
        assert harness.cw.admission_stopped
        reclaim.assert_not_called()
        # The parent grants reclamation only after all peers have stopped.
        _mailbox_store_i32(harness.mailbox_addr + worker_mod._OFF_CCU_PEERS_STOPPED, 1)
    else:
        harness.cw.completed[0].set()
        harness.wait_state(0, worker_mod._TASK_DONE)
    harness.stop()
    assert terminals == [worker_mod._TASK_FAILED]
    assert controls == [(71, 7)]
    if discard_fails:
        reclaim.assert_called_once_with()
    else:
        reclaim.assert_not_called()


def test_public_run_identity_capacity_is_a_read_only_directory_limit():
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        platform="a2a3",
        runtime="host_build_graph",
        transport="mailbox",
    )
    # Querying directory capacity before init must not initialize devices or
    # claim that this many execution slots have been granted.
    assert worker.run_identity_capacity > 2
    with pytest.raises(AttributeError):
        worker.run_identity_capacity = 1


def test_public_run_identity_capacity_matches_bootstrap_grant_on_sim():
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        platform="a2a3sim",
        runtime="host_build_graph",
    )
    assert worker.run_identity_capacity == 2
