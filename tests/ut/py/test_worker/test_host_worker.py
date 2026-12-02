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

CPU tests of hierarchical dispatch, registry lifecycle, run handles and resource retirement.
"""

import _thread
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
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

import pytest
import simpler.orchestrator as orch_mod
import simpler.worker as worker_mod
from _task_interface import MAX_REGISTERED_CALLABLE_IDS  # pyright: ignore[reportMissingImports]
from simpler.callable_identity import (
    CallableHandle,
    build_chip_callable_descriptor,
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
)
from simpler.global_comm_domain import encode_domain_buffer_refs
from simpler.mpi_direct_topology import MpiDirectTopology, load_runtime_manifest_data
from simpler.task_interface import (
    ChipCallable,
    DataType,
)
from simpler.worker import (
    RunHandle,
    Worker,
)
from simpler.worker_level import WorkerLevel

from ._harness import (
    TEST_WALL_BUDGET_S,
    ObservedCondition,
    chip_callable,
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


def _roundtrip_py_callable_payload(target):
    from simpler.remote_l3_protocol import CallableKind, RemoteRegistryTarget, encode_register_callable_command
    from simpler.remote_l3_session import _prepare_register_callable

    registration = worker_mod._build_callable_registration(Worker(level=3, num_sub_workers=1), target)
    assert registration.payload is not None
    encoded = encode_register_callable_command(
        RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
        CallableKind.PYTHON_SERIALIZED,
        registration.digest,
        1,
        registration.payload,
    )
    _, _, _, fn = _prepare_register_callable(encoded, {})
    return fn


def _slot_for(worker: Worker, handle: CallableHandle) -> int:
    return worker._identity_registry[handle.digest].slot_id


@pytest.mark.parametrize("launch_depth", [1, 2])
def test_mpi_chip_rank_configures_native_launch_depth_before_init(monkeypatch, launch_depth):
    from simpler.mpi_direct_runtime import _create_rank_worker

    topology = MpiDirectTopology.local("a2a3sim", device_ids=[7], pipeline_depth=2, launch_depth=launch_depth)
    rank = _create_rank_worker(topology, topology.executors[0])
    chip = Mock()
    init = Mock()
    builder = Mock()
    monkeypatch.setattr("simpler_setup.runtime_builder.RuntimeBuilder", lambda _: builder)
    monkeypatch.setattr(worker_mod, "_ChipWorker", lambda: chip)
    monkeypatch.setattr(worker_mod, "_initialize_chip_runtime", init)
    rank._init_level2()
    if launch_depth > 1:
        chip.configure_launch_depth.assert_called_once_with(launch_depth)
    else:
        chip.configure_launch_depth.assert_not_called()
    assert init.call_args.args == (chip, 7, builder.get_binaries.return_value)
    assert init.call_args.kwargs["requested_pipeline_depth"] == 2


def test_mpi_chip_teardown_retries_only_domains_without_a_release_receipt():
    worker = Worker(level=2, platform="a2a3sim", runtime="tensormap_and_ringbuffer", _mpi_job_rank=True)
    chip = worker._chip_worker = Mock()
    owner = worker_mod.mint_owner_instance_id()
    worker._mpi_chip_domains = {
        i: SimpleNamespace(allocation_id=i, rank_count=1, domain_rank=0, owner=owner, device_ctx=8) for i in (2, 4)
    }
    worker._global_node_domains = {
        i: SimpleNamespace(command=SimpleNamespace(domain_id=i, generation=1)) for i in (6, 8)
    }
    visited = []
    failures = {2, 8}

    def release_local(_comm, allocation, _count, _rank):
        visited.append(allocation)
        if allocation in failures:
            raise RuntimeError("window cleanup failed")

    def release_global(cmd):
        visited.append(cmd.domain_id)
        if cmd.domain_id in failures:
            raise RuntimeError("global cleanup failed")
        worker._global_node_domains.pop(cmd.domain_id)

    chip.comm_abort_domain_windows.side_effect = release_local
    worker._release_global_domain_node = release_global
    with pytest.raises(RuntimeError, match=r"chip domain 2.*global domain 8"):
        worker._finalize_chip_resources()
    assert visited == [4, 2, 8, 6]
    assert set(worker._mpi_chip_domains) == {2} and set(worker._global_node_domains) == {8}
    chip.finalize.assert_not_called()
    failures.clear()
    worker._finalize_chip_resources()
    assert visited == [4, 2, 8, 6, 2, 8]
    chip.finalize.assert_called_once()
    assert not worker._mpi_chip_domains and not worker._global_node_domains


@pytest.mark.parametrize("depth", [1, 2, 3, 8, 64, 1024])
def test_a_chip_child_grants_the_depth_it_resolved(depth):
    """The grant is the resolved depth, on every route.

    It used to be conditional: a route that could not order one native submission behind another
    was handed a single set however wide the request, because the count also stood for the task
    frames a successor would occupy. Those are two separate numbers now — request frames are a
    fixed pool that carries hand-offs, and this count sizes the run-state entries a run holds —
    so joining and granting are no longer the same question, and nothing about the platform or
    the runtime enters this answer.
    """
    assert worker_mod._local_run_resource_set_count(depth) == depth


def test_a_grant_below_one_set_is_refused_rather_than_published():
    """There is no such thing as a chip child that can hold no run at all."""
    with pytest.raises(ValueError, match="at least one run-resource set"):
        worker_mod._local_run_resource_set_count(0)


@pytest.mark.parametrize("level", [1, 2])
def test_launch_depth_is_refused_below_the_admission_fifo(level):
    """The runs being ordered are a chip child's, and a Worker below the FIFO owns neither.

    The public L2 Worker therefore cannot reach the capability through configuration at all: the
    key is refused with an error rather than accepted and ignored, which is what keeps the native
    ``ChipWorker.configure_launch_depth`` entry the only other way in.
    """
    with pytest.raises(ValueError, match="requires a level >= 3 Worker"):
        worker_mod._validated_launch_depth({"launch_depth": 2}, level)


def test_launch_depth_comes_from_each_workers_own_config():
    """Nothing is inherited: a nested Worker's depth is read from its own config or defaults to one.

    Each L3 rank configures its own chip executors. An inner L3 with default settings keeps
    its serial launch depth even if the parent has requested two.
    """
    assert worker_mod._validated_launch_depth({"launch_depth": 2}, 3) == 2
    assert worker_mod._validated_launch_depth({}, 3) == 1
    assert worker_mod._validated_launch_depth({"pipeline_depth": 2}, 4) == 1


@pytest.mark.parametrize(
    ("resource_counts", "depths"),
    [
        # Below one: no run-resource set at all to publish a dispatch into.
        ([0], [2]),
        # Above the sets that child granted, so the extra run has no resources behind it.
        ([3], [2]),
        # Above the grant this Worker's MPI endpoint negotiated, so the extra run has no
        # run-state entry behind it.
        ([worker_mod._DEFAULT_PIPELINE_DEPTH_REQUEST + 1], [worker_mod._DEFAULT_PIPELINE_DEPTH_REQUEST + 1]),
        # One child's answer missing entirely.
        ([2], [2, 2]),
    ],
)
def test_a_chip_published_run_resource_count_the_parent_cannot_honour_fails_startup(resource_counts, depths):
    """A granted-set count that does not reconcile is a startup error, not a quietly clamped one.

    The parent sizes its run-state entry table from this number and admits exactly the runs it
    covers, so a disagreement about how many sets exist is a dispatch published into an entry the
    child never polls — which presents as a run that never completes rather than as an error.
    Refusing at startup is what keeps that from being the symptom.
    """
    worker = Worker(level=3, device_ids=[0], num_sub_workers=0, platform="a5", runtime="host_build_graph")
    with pytest.raises(RuntimeError, match="invalid run-resource counts|resource grants for"):
        worker._granted_chip_run_resource_sets(resource_counts, depths)


def test_a_reconciled_chip_resource_grant_is_taken_as_published():
    """Each child's own grant, in its own order: two children may resolve different depths."""
    worker = Worker(level=3, device_ids=[0, 1], num_sub_workers=0, platform="a5", runtime="host_build_graph")
    assert worker._granted_chip_run_resource_sets([2, 1], [2, 2]) == [2, 1]


def test_the_unobserved_completed_backlog_reads_zero_without_an_l2_chip_worker():
    """The backlog belongs to a bound L2 worker, so every other shape reports none.

    A level-3 worker owns no native run table, and a level-2 one reports nothing
    before `init` binds a ChipWorker. Both answer rather than raising: these are
    diagnostic reads a caller may make at any point in a worker's life, including
    while deciding whether that life has started.
    """
    hierarchical = Worker(level=3, device_ids=[0], num_sub_workers=0, platform="a5", runtime="host_build_graph")
    assert hierarchical.unobserved_completed_run_count == 0
    assert hierarchical.unobserved_completed_run_high_water == 0

    unbound = Worker(level=2, platform="a5", runtime="host_build_graph", device_id=0)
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

    worker = Worker(level=2, platform="a5", runtime="host_build_graph", device_id=0)
    worker._chip_worker = StubChipWorker()
    assert worker.unobserved_completed_run_count == 2
    assert worker.unobserved_completed_run_high_water == 7


@pytest.mark.parametrize(("automatic", "undersized"), [(False, False), (True, False), (False, True)])
def test_start_hierarchical_passes_each_chip_its_published_resource_grant(monkeypatch, automatic, undersized):
    topology = MpiDirectTopology.local("a2a3", device_ids=[0, 1])
    options = {} if automatic else {"pipeline_depth": 2}
    worker = Worker(level=3, platform="a2a3", runtime="host_build_graph", num_sub_workers=0, **options)
    native = Mock()
    directory = worker_mod._AUTOMATIC_IDENTITY_DIRECTORY_SETS
    depths = [directory, directory] if automatic else [2, 1 if undersized else 2]
    resources = [directory, directory] if automatic else [2, 1]
    native.add_remote_l3_mpi.side_effect = [(1, d, r) for d, r in zip(depths, resources, strict=True)]
    hub = Mock(session_snapshot=Mock(return_value=(False, "", ())))
    worker._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
    monkeypatch.setattr(worker, "_init_hierarchical", lambda: setattr(worker, "_worker", native))
    try:
        if undersized:
            with pytest.raises(RuntimeError, match="grants 1"):
                worker.init()
            native.init.assert_not_called()
            return
        worker.init()
        assert worker._mpi_chip_grants == {i: (d, r) for i, (d, r) in enumerate(zip(depths, resources, strict=True))}
        assert [call.args[0] for call in native.add_remote_l3_mpi.call_args_list] == [0, 1]
        if automatic:
            native.configure_pipeline_depth.assert_called_once_with(directory, 0, directory, initial_admission_depth=1)
        else:
            native.configure_pipeline_depth.assert_called_once_with(2, 0, 1)
        native.init.assert_called_once_with()
    finally:
        worker.close()


def test_start_hierarchical_seeds_the_logger_when_the_process_owns_no_chips(monkeypatch):
    worker = _registry_worker()
    events = []
    assert worker._mpi_direct_session is not None
    worker._mpi_direct_session.start_progress = lambda: events.append("MPI progress")
    monkeypatch.setattr(worker_mod._simpler_log, "get_current_config", lambda: 60)
    monkeypatch.setattr(
        worker_mod,
        "_initialize_host_log",
        events.append,
    )
    try:
        worker.init()
        assert events == [60, "MPI progress"]
        native = _registry_endpoint(worker)
        assert native.add_mpi_sub_worker.call_count == 1
    finally:
        worker.close()


def test_a_worker_above_l3_can_never_carry_device_ids():
    topology = MpiDirectTopology.from_dict(
        {
            "executor_ranks": [{"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim"}],
        }
    )
    parent = Worker(level=4, device_ids=[0])
    with pytest.raises(ValueError, match="L2 executor ranks"):
        parent._configure_mpi_direct(topology, 1, Mock())


@pytest.mark.parametrize("point", ["progress", "strong wait"])
def test_mpi_chip_failure_retires_staged_successor_without_launching_it(point):
    from simpler.mpi_chip_progress import MpiChipProgress
    from simpler.remote_l3_protocol import FrameType

    worker = Mock()
    worker._chip_worker.admissible_run_resource_sets = 3
    progress = MpiChipProgress(worker, Mock(), {"session_id": 7, "worker_id": 2}, 3)
    sent = []
    progress._send = lambda seq, kind, payload: sent.append((seq, kind, payload))
    active, staged, delivered = Mock(), Mock(), Mock()
    for native, is_launched, identity in ((delivered, True, 1), (active, True, 2), (staged, False, 3)):
        native.launched = is_launched
        native._execution_ended = is_launched
        native.preparation_disposition.value = 1
        native.lease_identity = (identity, 1, identity)
        native.done.return_value = is_launched
    good_run, failing_run, withdrawn_run = Mock(), Mock(), Mock()
    worker._stage_mpi_chip_task.side_effect = [
        (good_run, delivered),
        (failing_run, active),
        (withdrawn_run, staged),
    ]
    if point == "progress":
        active.done.side_effect = RuntimeError("device progress fault")
    else:
        failing_run.wait.side_effect = RuntimeError("device wait fault")
    for sequence in (1, 2, 3):
        progress.stage(sequence, sequence == 3, None, None, None, [], [], dispatch=None)
    progress.observe(1)
    progress.observe(2)
    progress.poll()
    progress.activate(3)
    good_run.wait.assert_called_once()
    staged.activate.assert_not_called()
    staged.abandon.assert_called_once()
    withdrawn_run.wait.assert_called_once()
    assert [seq for seq, kind, _ in sent if kind == FrameType.COMPLETION].count(1) == 1
    assert sorted(seq for seq, kind, _ in sent if kind == FrameType.COMPLETION) == [1, 2, 3]
    assert not progress.tasks and progress.failed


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


def _registry_worker(num_sub_workers=1, device_ids=()):
    """Exercise the real Worker registry against an observable MPI endpoint interface."""
    local = MpiDirectTopology.local("a2a3sim", device_ids=device_ids, num_sub_workers=num_sub_workers)
    topology, _ = load_runtime_manifest_data(local.runtime_manifest(1))
    worker = Worker(
        level=3,
        num_sub_workers=num_sub_workers,
        heap_ring_size=0,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        _mpi_rank_owner=topology.endpoint_owners[0][0],
    )
    hub = Mock(session_snapshot=Mock(return_value=(False, "", ())))
    worker._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
    native = Mock()
    native.add_remote_l3_mpi.return_value = (1, 1, 1)
    worker._init_hierarchical = lambda: setattr(worker, "_worker", native)
    return worker


def _registry_endpoint(worker: Worker) -> Mock:
    assert isinstance(worker._worker, Mock)
    return worker._worker


class TestLifecycle:
    def test_init_close_no_workers(self):
        hw = _registry_worker(0)
        hw.init()
        hw.close()

    def test_init_close_with_sub_workers(self):
        hw = _registry_worker(2)
        hw.init()
        hw.close()

    def test_context_manager(self):
        with Worker(level=3, num_sub_workers=1) as hw:
            hw.register(lambda args: None)
        # close() called by __exit__, no exception

    def test_l2_rejects_python_callable(self):
        hw = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        with pytest.raises(TypeError, match="level 2 only supports ChipCallable"):
            hw.register(lambda args: None)

    def test_close_releases_registered_callables(self):
        # close() must drop every Worker-held reference to registered callables.
        hw = _registry_worker(1)
        hw.init()
        handle = hw.register(lambda args: None)
        assert _slot_for(hw, handle) in hw._callable_registry
        assert hw._identity_registry and hw._live_handles
        hw.close()
        assert hw._callable_registry == {}
        assert hw._identity_registry == {}
        assert hw._live_handles == {}

    def test_register_python_fn_before_init_lands_in_snapshot(self):
        # init() is eager, so there is no init-before-start window. A Python
        # callable registered before init() is frozen into the startup snapshot
        # and sent to its SUB rank during init().
        hw = _registry_worker(1)
        handle = hw.register(lambda args: None)
        hw.init()
        try:
            assert _slot_for(hw, handle) in hw._callable_registry
        finally:
            hw.close()

    def test_pre_init_register_does_not_broadcast(self):
        # A registration issued before init() takes the pre-start snapshot path
        # and must not attempt a control broadcast — there is no started
        # hierarchy to broadcast to yet.
        hw = _registry_worker(1)

        register = Mock(wraps=hw._register_python_ranks)
        hw._register_python_ranks = register
        handle = hw.register(lambda args: None)
        register.assert_not_called()
        hw.init()
        try:
            assert _slot_for(hw, handle) in hw._callable_registry
        finally:
            hw.close()

    def test_prepare_python_fn_after_start_no_python_children_raises(self):
        hw = _registry_worker(0)
        hw.init()
        try:
            with pytest.raises(ValueError, match=r"\(needs a SUB or next-level child\)"):
                hw.register(lambda args: None)
        finally:
            hw.close()

    def test_prepare_waits_for_first_startup_then_uses_post_start_path(self):
        hw = _registry_worker(1)
        hw.init()
        try:
            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.INITIALIZING

            observed = {}

            def fake_post_start_register(target):
                observed["target"] = target
                observed["state"] = hw._lifecycle
                observed["hierarchical_started"] = hw._hierarchical_started
                return 7

            hw._post_start_register_python = fake_post_start_register
            result: list[object] = []
            errors: list[BaseException] = []
            wait_entered = threading.Event()
            original_wait = hw._hierarchical_start_cv.wait

            def wait_with_signal(timeout=None):
                wait_entered.set()
                return original_wait(timeout)

            hw._hierarchical_start_cv.wait = wait_with_signal

            def do_register():
                try:
                    result.append(hw.register(lambda args: None))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t = threading.Thread(target=do_register)
            t.start()
            assert wait_entered.wait(timeout=2.0)
            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.READY
                hw._hierarchical_start_cv.notify_all()
            t.join(timeout=2.0)

            assert not t.is_alive()
            assert errors == []
            assert result == [7]
            assert observed["state"] is worker_mod._Lifecycle.READY
            assert observed["hierarchical_started"] is True
        finally:
            if "original_wait" in locals():
                hw._hierarchical_start_cv.wait = original_wait
            hw.close()

    def test_unregister_waits_for_first_startup_then_uses_post_start_path(self):
        hw = _registry_worker(1)
        handle = hw.register(lambda args: None)
        hw.init()
        try:
            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.INITIALIZING

            observed = {}

            def unregister(digest, kind):
                observed.update(digest=digest, kind=kind, state=hw._lifecycle)
                return []

            hw._unregister_python_ranks = unregister
            errors: list[BaseException] = []
            wait_entered = threading.Event()
            original_wait = hw._hierarchical_start_cv.wait

            def wait_with_signal(timeout=None):
                wait_entered.set()
                return original_wait(timeout)

            hw._hierarchical_start_cv.wait = wait_with_signal

            def do_unregister():
                try:
                    hw.unregister(handle)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t = threading.Thread(target=do_unregister)
            t.start()
            assert wait_entered.wait(timeout=2.0)
            assert handle.digest in hw._identity_registry

            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.READY
                hw._hierarchical_start_cv.notify_all()
            t.join(timeout=2.0)

            assert not t.is_alive()
            assert errors == []
            assert observed["kind"] == handle.kind
            assert observed["digest"] == handle.digest
            assert observed["state"] is worker_mod._Lifecycle.READY
            assert handle.digest not in hw._identity_registry
        finally:
            if "original_wait" in locals():
                hw._hierarchical_start_cv.wait = original_wait
            hw.close()

    def test_register_during_initializing_waits_then_takes_post_start_path(self):
        # A register that races an in-progress startup epoch (INITIALIZING) must
        # block on the lifecycle condition rather than mutate the registry, then
        # resolve via the post-start broadcast path once the epoch commits READY.
        hw = _registry_worker(1)
        hw.init()
        try:
            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.INITIALIZING

            errors: list[BaseException] = []
            result: list[object] = []
            wait_entered = threading.Event()
            original_wait = hw._hierarchical_start_cv.wait

            def wait_with_signal(timeout=None):
                wait_entered.set()
                return original_wait(timeout)

            hw._hierarchical_start_cv.wait = wait_with_signal

            def do_register():
                try:
                    result.append(hw.register(lambda args: None))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t = threading.Thread(target=do_register)
            t.start()
            assert wait_entered.wait(timeout=2.0)
            # Still INITIALIZING: the register must be parked, not installed.
            assert len(hw._identity_registry) == 0

            with hw._hierarchical_start_cv:
                hw._lifecycle = worker_mod._Lifecycle.READY
                hw._hierarchical_start_cv.notify_all()
            t.join(timeout=2.0)

            assert not t.is_alive()
            assert errors == []
            assert len(result) == 1
        finally:
            if "original_wait" in locals():
                hw._hierarchical_start_cv.wait = original_wait
            hw.close()

    def test_prepare_chip_callable_after_init_succeeds(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            handle = hw.register(chip_callable())
            assert isinstance(handle, CallableHandle)
            native = _registry_endpoint(hw)
            assert native.remote_prepare_register.call_args.args[:3] == (0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE")
            native.remote_commit_register.assert_called_once_with(
                0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", handle.digest
            )

    def test_prepare_chip_callable_surfaces_chip_child_register_failure(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            native = _registry_endpoint(hw)
            native.remote_prepare_register.side_effect = RuntimeError("injected chip register failure")
            with pytest.raises(RuntimeError, match="injected chip register failure"):
                hw.register(chip_callable())
            assert native.remote_abort_register.call_count == 1
            assert not hw._callable_registry

    def test_prepare_chip_callable_at_cid_overflow_raises(self):
        # cid budget is enforced under the new dynamic-prepare path.
        # Pre-fill registry with lambdas pre-init, init, then attempt one
        # post-init ChipCallable prepare. A sub child gives the pre-registered
        # python callables an eligible dispatch target.
        #
        # This worker is chipless, so the post-init ChipCallable fails the
        # eligibility re-check before reaching the cid budget — eligibility
        # fires first by design (more actionable than "out of slots").
        hw = _registry_worker(1)
        try:
            for i in range(MAX_REGISTERED_CALLABLE_IDS):
                hw.register(_unique_py_callable(i))
            hw.init()
            with pytest.raises(ValueError, match=r"\(needs a chip device \(device_ids\)\)"):
                hw.register(chip_callable())
        finally:
            hw.close()

    def test_unregister_rejects_raw_slot_id(self):
        # Public unregister is handle-based. Raw slot ids are internal and
        # should not be accepted as a compatibility alias.
        hw = _registry_worker(0)
        hw.init()
        try:
            with pytest.raises(TypeError, match="CallableHandle returned by Worker.register"):
                hw.unregister(999)
        finally:
            hw.close()

    def test_unregister_chip_callable_after_init_succeeds(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            callable_obj = chip_callable()
            handle_a = hw.register(callable_obj)
            slot_a = _slot_for(hw, handle_a)
            hw.unregister(handle_a)
            assert slot_a not in hw._callable_registry
            native = _registry_endpoint(hw)
            native.remote_unregister.assert_called_once_with(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", handle_a.digest)
            handle_b = hw.register(callable_obj)
            assert _slot_for(hw, handle_b) == slot_a

    def test_prepare_chip_callable_broadcast_runs_without_registry_lock(self):
        hw = Worker(level=3, num_sub_workers=0, device_ids=[0])
        hw._lifecycle = worker_mod._Lifecycle.READY
        callable_obj = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        observed = {}

        def fake_post_init_register(target, digest, *, is_new):
            observed["target"] = target
            observed["digest"] = digest
            observed["is_new"] = is_new
            observed["locked"] = hw._registry_lock.locked()

        hw._post_init_register = fake_post_init_register

        handle = hw.register(callable_obj)

        slot = _slot_for(hw, handle)
        assert observed == {"target": callable_obj, "digest": handle.digest, "is_new": True, "locked": False}
        assert hw._callable_registry[slot] is callable_obj

    def test_register_child_chip_broadcast_runs_without_registry_lock(self):
        from simpler.worker import _build_callable_registration  # noqa: PLC0415

        hw = Worker(level=3, num_sub_workers=0, device_ids=[0])
        hw._lifecycle = worker_mod._Lifecycle.READY
        callable_obj = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        digest = _build_callable_registration(hw, callable_obj).digest
        observed = {}

        def fake_post_init_register(target, digest, *, is_new):
            observed["target"] = target
            observed["digest"] = digest
            observed["is_new"] = is_new
            observed["locked"] = hw._registry_lock.locked()

        hw._post_init_register = fake_post_init_register

        result = hw._register_child_chip(callable_obj, digest=digest)

        assert result is None
        assert observed == {
            "target": callable_obj,
            "digest": digest,
            "is_new": True,
            "locked": False,
        }
        slot = hw._identity_registry[digest].slot_id
        assert hw._callable_registry[slot] is callable_obj

    def test_register_child_chip_rejects_tombstone_active_identity(self):
        hw = Worker(level=3, num_sub_workers=0)
        callable_obj = _unique_chip_callable(3)
        digest = _chip_digest(callable_obj)
        hw._register_child_chip(callable_obj, digest=digest)
        state = hw._identity_registry[digest]
        hw._pending_unregister_cids.add(state.slot_id)

        with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
            hw._register_child_chip(callable_obj, digest=digest)

        assert state.ref_count == 1
        assert hw._identity_registry[digest] is state

    def test_startup_identity_snapshot_sends_each_python_registration_to_its_rank(self):
        hw = _registry_worker()
        target = _unique_py_callable(1)
        first = hw.register(target)
        second = hw.register(target)
        try:
            hw.init()
            assert first.digest == second.digest
            assert hw._identity_registry[first.digest].ref_count == 2
            native = _registry_endpoint(hw)
            dispatched = native.remote_register_sub.call_args_list
            assert len(dispatched) == 2
            assert all(call.args[:2] == (0, first.digest) for call in dispatched)
            native.remote_prepare_register.assert_not_called()
        finally:
            hw.close()

    def test_sub_control_uses_endpoint_session_timeout(self):
        hw = _registry_worker()
        try:
            hw.init()
            native = _registry_endpoint(hw)
            attach = native.add_mpi_sub_worker.call_args
            assert attach.args[:2] == (0, 1)
            assert hw._mpi_direct_session is not None
            assert attach.args[-1] == min(
                hw._mpi_direct_session.topology.session_timeout_s, hw._remote_session_timeout_s()
            )
        finally:
            hw.close()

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
            loaded = _roundtrip_py_callable_payload(target)
            assert callable(loaded)
            assert loaded(arg) == expected

    def test_python_unregister_child_failure_warns_pops_and_allows_reuse(self, capsys):
        hw = _registry_worker()
        handle = hw.register(_unique_py_callable(1))
        hw.init()
        try:
            slot = _slot_for(hw, handle)
            native = _registry_endpoint(hw)
            native.remote_unregister_sub.side_effect = RuntimeError("injected unregister failure")
            hw.unregister(handle)
            assert "injected unregister failure" in capsys.readouterr().err
            assert slot not in hw._callable_registry and slot not in hw._pending_unregister_cids
            reused = hw.register(_unique_py_callable(2))
            assert _slot_for(hw, reused) == slot
            native.remote_unregister_sub.assert_called_once_with(0, handle.digest)
            assert native.remote_register_sub.call_args.args[:2] == (0, reused.digest)
        finally:
            hw.close()

    def test_pending_unregister_cid_is_not_reused_until_broadcast_returns(self):
        hw = _registry_worker()
        handle = hw.register(lambda args: None)
        hw.init()

        broadcast_started = threading.Event()
        release_broadcast = threading.Event()
        errors: list[BaseException] = []

        def unregister(_worker_id, _digest):
            broadcast_started.set()
            assert release_broadcast.wait(timeout=_TEST_WALL_BUDGET_S)

        native = _registry_endpoint(hw)
        native.remote_unregister_sub.side_effect = unregister
        slot = _slot_for(hw, handle)

        def do_unregister():
            try:
                hw.unregister(handle)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=do_unregister)
        t.start()
        assert broadcast_started.wait(timeout=2.0)

        handle_during_unregister = hw.register(lambda args: None)
        assert _slot_for(hw, handle_during_unregister) != slot
        assert slot in hw._pending_unregister_cids

        release_broadcast.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert errors == []

        handle_after_unregister = hw.register(lambda args: None)
        assert _slot_for(hw, handle_after_unregister) == slot
        hw.close()

    def test_same_hashid_register_is_rejected_during_final_unregister(self):
        def target(args):
            return None

        hw = _registry_worker()
        handle = hw.register(target)
        hw.init()

        unregister_started = threading.Event()
        release_unregister = threading.Event()
        errors: list[BaseException] = []

        def unregister(_worker_id, _digest):
            unregister_started.set()
            assert release_unregister.wait(timeout=_TEST_WALL_BUDGET_S)

        native = _registry_endpoint(hw)
        native.remote_unregister_sub.side_effect = unregister
        slot = _slot_for(hw, handle)

        def do_unregister():
            try:
                hw.unregister(handle)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=do_unregister)
        t.start()
        assert unregister_started.wait(timeout=2.0)

        with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
            hw.register(target)

        release_unregister.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert errors == []

        handle_after_unregister = hw.register(target)
        assert _slot_for(hw, handle_after_unregister) == slot
        hw.close()

    def test_same_hashid_register_is_rejected_during_nonfinal_unregister(self):
        def target(args):
            return None

        hw = _registry_worker()
        first = hw.register(target)
        second = hw.register(target)
        hw.init()

        unregister_started = threading.Event()
        release_unregister = threading.Event()
        errors: list[BaseException] = []

        def unregister(_worker_id, _digest):
            unregister_started.set()
            assert release_unregister.wait(timeout=_TEST_WALL_BUDGET_S)

        native = _registry_endpoint(hw)
        native.remote_unregister_sub.side_effect = unregister
        slot = _slot_for(hw, first)

        def do_unregister():
            try:
                hw.unregister(first)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=do_unregister)
        t.start()
        assert unregister_started.wait(timeout=2.0)

        with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
            hw.register(target)
        assert hw._identity_registry[second.digest].ref_count == 1

        release_unregister.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert errors == []
        assert slot not in hw._pending_unregister_cids
        hw.close()

    def test_child_digest_unregister_tombstone_error_does_not_decrement_refcount(self):
        hw = Worker(level=3, num_sub_workers=0)
        handle = hw.register(lambda args: None)
        slot = _slot_for(hw, handle)
        state = hw._identity_registry[handle.digest]
        initial_ref_count = state.ref_count
        hw._pending_unregister_cids.add(slot)

        with pytest.raises(KeyError, match="UNREGISTER_TOMBSTONE_ACTIVE"):
            hw._unregister_child_digest(digest=handle.digest)

        assert state.ref_count == initial_ref_count
        assert hw._identity_registry[handle.digest] is state
        assert hw._callable_registry[slot] is state.target

    def test_sub_executor_checks_payload_digest_and_reference_counts(self):
        from simpler.mpi_sub_executor import MpiSubExecutor
        from simpler.remote_l3_protocol import (
            CallableKind,
            ControlName,
            RemoteRegistryTarget,
            encode_register_callable_command,
        )

        worker = Worker(level=3, num_sub_workers=1)
        registration = worker_mod._build_callable_registration(worker, _unique_py_callable(2))
        assert registration.payload is not None
        command = encode_register_callable_command(
            RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
            CallableKind.PYTHON_SERIALIZED,
            registration.digest,
            1,
            registration.payload,
        )
        executor = MpiSubExecutor()
        try:
            for invalid in (b"", b"bad", bytes(32) + command):
                with pytest.raises(ValueError):
                    executor._control(ControlName.REGISTER_SUB_CALLABLE, invalid)
            assert not executor._registrations
            for _ in range(2):
                executor._control(ControlName.REGISTER_SUB_CALLABLE, registration.digest + command)
            assert executor._registrations[registration.digest].references == 2
            executor._control(ControlName.UNREGISTER_SUB_CALLABLE, registration.digest)
            assert executor._registrations[registration.digest].references == 1
            executor._control(ControlName.UNREGISTER_SUB_CALLABLE, registration.digest)
            with pytest.raises(KeyError, match="not registered"):
                executor._control(ControlName.UNREGISTER_SUB_CALLABLE, registration.digest)
        finally:
            executor.close()

    def test_sub_fanout_undoes_prior_ranks_when_a_registration_times_out(self):
        hw = _registry_worker(2)
        hw.init()
        try:
            native = _registry_endpoint(hw)
            native.remote_register_sub.side_effect = [None, TimeoutError("SUB[1] timeout")]
            with pytest.raises(TimeoutError, match=r"SUB\[1\] timeout"):
                hw.register(_unique_py_callable(1))
            registrations = native.remote_register_sub.call_args_list
            assert [call.args[0] for call in registrations] == [0, 1]
            digest = registrations[0].args[1]
            assert registrations[1].args[1] == digest
            native.remote_unregister_sub.assert_called_once_with(0, digest)
            native.remote_prepare_register.assert_not_called()
            assert not hw._live_handles
        finally:
            hw.close()

    def test_nonserializable_dynamic_python_callable_does_not_consume_cid(self):
        lock = threading.Lock()
        hw = _registry_worker(1)
        hw.register(lambda args: None)
        hw.init()
        try:
            before = dict(hw._callable_registry)

            def captures_lock(args):
                lock.acquire(False)

            with pytest.raises(TypeError, match="lock"):
                hw.register(captures_lock)
            assert hw._callable_registry == before
        finally:
            hw.close()

    def test_duplicate_chip_prepare_commits_each_reference_without_new_slot(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            target = chip_callable()
            first, second = hw.register(target), hw.register(target)
            assert _slot_for(hw, first) == _slot_for(hw, second) == 0
            assert hw._identity_registry[first.digest].ref_count == 2
            native = _registry_endpoint(hw)
            assert native.remote_commit_register.call_args_list == [
                call(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", first.digest),
                call(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", first.digest),
            ]

    def test_duplicate_chip_prepare_partial_failure_preserves_existing_handle(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            target = chip_callable()
            first = hw.register(target)
            native = _registry_endpoint(hw)
            native.remote_prepare_register.side_effect = RuntimeError("second registration rejected")
            with pytest.raises(RuntimeError, match="second registration rejected"):
                hw.register(target)
            assert _slot_for(hw, first) == 0
            assert hw._identity_registry[first.digest].ref_count == 1
            assert first.digest not in hw._uncertain_hashids

    def test_chip_prepare_failure_rolls_back_handle_and_marks_uncertain_when_cleanup_fails(self):
        with _registry_worker(0, (0,)) as hw:
            hw.init()
            target = chip_callable()
            native = _registry_endpoint(hw)
            native.remote_prepare_register.side_effect = RuntimeError("register failed")
            native.remote_abort_register.side_effect = RuntimeError("rollback failed")
            with pytest.raises(RuntimeError, match="register failed"):
                hw.register(target)
            assert not hw._callable_registry and len(hw._uncertain_hashids) == 1
            with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
                hw.register(target)

    def test_unregister_middle_cid_reuses_hole(self):
        # `_allocate_cid` must fill the smallest hole, not append at
        # len(registry). The bug it guards against: fill slots 0/1/2,
        # unregister slot 1, next register would silently overwrite the
        # existing cid=2 under a `len(registry)` policy.
        hw = _registry_worker(1)
        hw.init()
        try:
            cb0 = _unique_py_callable(0)
            cb1 = _unique_py_callable(1)
            cb2 = _unique_py_callable(2)
            cb3 = _unique_py_callable(3)
            handle0 = hw.register(cb0)
            handle1 = hw.register(cb1)
            handle2 = hw.register(cb2)
            slot0 = _slot_for(hw, handle0)
            slot1 = _slot_for(hw, handle1)
            slot2 = _slot_for(hw, handle2)
            assert (slot0, slot1, slot2) == (0, 1, 2)
            hw.unregister(handle1)
            reused_handle = hw.register(cb3)
            assert _slot_for(hw, reused_handle) == 1, "hole at cid=1 should be reused before appending"
            # cid=2 entry must still be the original callable, not silently overwritten.
            assert hw._callable_registry[slot2] is cb2
            # Next register fills cid=3 since 0..2 are all occupied.
            next_handle = hw.register(_unique_py_callable(4))
            assert _slot_for(hw, next_handle) == 3
        finally:
            hw.close()

    def test_prepare_overflow_raises(self):
        # The AICPU side reserves a fixed-size orch_so_table_[MAX_REGISTERED_CALLABLE_IDS];
        # Worker.register must surface the bound at register-time, not later when
        # DeviceRunner::register_callable rejects the private slot.
        hw = _registry_worker(0)
        try:
            for i in range(MAX_REGISTERED_CALLABLE_IDS):
                hw.register(_unique_py_callable(i))
            with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
                hw.register(_unique_py_callable(MAX_REGISTERED_CALLABLE_IDS))
        finally:
            # init() was never called; close() is still safe (idempotent
            # against an uninitialised Worker).
            hw.close()


# ---------------------------------------------------------------------------
# Test: single independent SUB task executes and completes
# ---------------------------------------------------------------------------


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
            def __init__(self):
                self.failures_left = failures

            def _begin_run(self):
                events.append("begin")
                return 1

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

            def _wait_run(self, run_id):
                assert run_id == 1
                events.append("wait")
                raise RuntimeError("native graph failure")

            def _release_run(self, run_id):
                assert run_id == 1
                events.append("release")

        worker = Worker(level=3, num_sub_workers=0)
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
        timestamps = iter((100, 275))
        monkeypatch.setattr(worker_mod, "_host_spans_active", lambda: True)
        monkeypatch.setattr(worker_mod.time, "monotonic_ns", lambda: next(timestamps))
        monkeypatch.setattr(worker_mod, "_emit_host_span", lambda *args: emitted.append(args))

        def bad_graph(*_args):
            raise ValueError("bad graph")

        with pytest.raises(ValueError, match="bad graph"):
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        expected_name = f"{worker._host_span_prefix}.graph_build"
        assert emitted == [(expected_name, 1, 0, 0, 100, 175, "run_id=1 role=facade")]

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

        def bad_graph(*_args):
            raise graph_error

        with pytest.raises(ValueError) as excinfo:
            worker._submit_l3_locked(bad_graph, None, cast(Any, object()))

        assert excinfo.value is graph_error
        assert events == ["begin", "scope_begin", "scope_end", "fail", "fail"]
        assert not worker._accepted_run_handles
        assert len(worker._abandoned_run_handles) == 1
        assert worker._abandoned_run_handles[0]._keepalive is not None
        assert worker._ordered_cleanup_error is not None
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")

        worker.close()
        assert events[-1] == "close"
        assert not worker._abandoned_run_handles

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
            def __init__(self, lifecycle_cv):
                self.lifecycle_cv = lifecycle_cv
                self.cancellations = 0

            def _begin_run(self):
                return 1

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

        worker = Worker(level=3, num_sub_workers=0)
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

        worker = Worker(level=3, num_sub_workers=0)
        native_worker = NativeWorker()
        native_orch = NativeOrchestrator()
        worker._worker = cast(Any, native_worker)
        worker._orch = cast(Any, native_orch)
        handle = RunHandle(worker, 1, ())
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

    def test_run_delegates_to_submit_and_wait(self, monkeypatch):
        events: list[tuple] = []

        class FakeHandle:
            def wait(self):
                events.append(("wait",))

        def fake_submit(self, callable, args=None, config=None):
            events.append(("submit", callable, args, config))
            return FakeHandle()

        monkeypatch.setattr(Worker, "submit", fake_submit)
        worker = Worker(level=3, num_sub_workers=0)

        def callback(*_args):
            return None

        worker.run(callback, args="args", config="config")
        assert events == [("submit", callback, "args", "config"), ("wait",)]

    def test_serialization_drain_does_not_swallow_async_interrupt(self, monkeypatch):
        handle = RunHandle._completed(Worker(level=3, num_sub_workers=0))

        def interrupted_wait(_self, _timeout=None):
            raise KeyboardInterrupt

        monkeypatch.setattr(RunHandle, "wait", interrupted_wait)
        with pytest.raises(KeyboardInterrupt):
            handle._wait_for_serialization()

    def test_acceptance_wait_does_not_block_completion_waiter(self):
        acceptance_entered = threading.Event()
        acceptance_release = threading.Event()
        completion_entered = threading.Event()
        completion_release = threading.Event()

        class FakeWorker:
            def _wait_run_handle_accepted(self, run_id):
                assert run_id == 1
                acceptance_entered.set()
                assert acceptance_release.wait(5.0)

            def _wait_run_handle(self, run_id, timeout):
                assert run_id == 1
                completion_entered.set()
                assert completion_release.wait(5.0)
                return True

            def _finalize_run_handle(self, handle, run_id, error):
                return error

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, ())
        completion_thread = threading.Thread(target=handle.wait)
        acceptance_thread = threading.Thread(target=handle._wait_for_acceptance)
        completion_thread.start()
        assert completion_entered.wait(3.0)
        acceptance_thread.start()
        try:
            assert acceptance_entered.wait(3.0)
        finally:
            acceptance_release.set()
            completion_release.set()
            acceptance_thread.join(5.0)
            completion_thread.join(5.0)
        assert not acceptance_thread.is_alive()
        assert not completion_thread.is_alive()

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

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, ())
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

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, ())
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

        worker = Worker(level=3, num_sub_workers=0)
        chip_run = CompletedChipRun()
        worker._chip_runs[1] = chip_run
        worker._chip_run_touched_identities[1] = set()
        source_uses = (object(),)
        released_uses = []
        worker._chip_source_uses[1] = source_uses
        worker._device_buffer_source = SimpleNamespace(release=released_uses.append)
        keepalive = Keepalive()
        retained = weakref.ref(keepalive)
        handle = RunHandle(worker, 1, (keepalive,))
        worker._accepted_run_handles.add(handle)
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

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, ())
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

        handle = RunHandle(cast(Worker, FakeWorker.__new__(FakeWorker)), 1, ())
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

        hw = Worker(level=3, num_sub_workers=0)
        handle = RunHandle(hw, 1, ())
        hw._accepted_run_handles.add(handle)
        hw._orch = cast(object, type("FakeOrch", (), {"_release_run": lambda self, run_id: None})())
        hw._hierarchical_start_cv = cast(threading.Condition, OnceInterruptingCV(hw._hierarchical_start_cv))

        assert hw._finalize_run_handle(handle, 1, None) is interrupt
        assert not hw._accepted_run_handles

    def test_finalize_drains_after_a_post_step_interrupt_and_close_completes(self):
        interrupt = KeyboardInterrupt("post-step")
        released_refs: list[str] = []
        released_runs: list[int] = []

        class SlotRef:
            def _release_slot_ref(self):
                released_refs.append("released")

        class NativeOrchestrator:
            def _wait_run(self, run_id):
                assert run_id == 1

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        resources.remote_slot_refs.append(cast(Any, SlotRef()))
        handle = RunHandle(worker, 1, (object(),), resources)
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
            def _run_done(self, run_id):
                assert run_id == 1
                return False

            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._orch = cast(Any, NativeOrchestrator())
        handle = InterruptingHandle(worker, 1, ())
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
            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._orch = cast(Any, NativeOrchestrator())
        handle = InterruptingHandle(worker, 1, ())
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
            def _wait_run(self, run_id):
                assert run_id == 1

        worker = Worker(level=3, num_sub_workers=0)
        worker._worker = cast(Any, NativeWorker())
        worker._orch = cast(Any, NativeOrchestrator())
        keepalive = object()
        handle = RunHandle(worker, 1, (keepalive,))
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

    def test_wait_timeout_includes_acceptance_owner_handoff(self):
        native_waits: list[tuple[str, Any]] = []
        released_runs: list[int] = []

        class NativeOrchestrator:
            def _wait_run_for(self, run_id, timeout):
                assert run_id == 1
                native_waits.append(("timed", timeout))
                return True

            def _wait_run(self, run_id):
                assert run_id == 1
                native_waits.append(("untimed", None))

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._orch = cast(Any, NativeOrchestrator())
        handle = RunHandle(worker, 1, ())
        handle._accept_wait_in_progress = True
        worker._accepted_run_handles.add(handle)
        finished = threading.Event()
        errors: list[BaseException] = []

        def wait_with_expired_deadline() -> None:
            try:
                handle.wait(0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                finished.set()

        waiter = threading.Thread(target=wait_with_expired_deadline)
        waiter.start()
        try:
            assert finished.wait(0.5), "RunHandle.wait(0) ignored its deadline during acceptance handoff"
            assert len(errors) == 1
            assert isinstance(errors[0], TimeoutError)
            assert handle._accept_wait_in_progress
            assert not handle._wait_in_progress
            assert handle in worker._accepted_run_handles
            assert released_runs == []
        finally:
            handle._clear_acceptance_owner()
            waiter.join(5.0)

        handle.wait()
        assert native_waits[0][0] == "timed"
        assert native_waits[1] == ("untimed", None)
        assert released_runs == [1]
        worker.close()

    def test_finalizer_escape_after_retirement_preserves_cleanup_error(self):
        cleanup_error = RuntimeError("cleanup failed")
        boundary_error = KeyboardInterrupt("return boundary")
        native_waits: list[int] = []
        released_runs: list[int] = []

        class SlotRef:
            def _release_slot_ref(self):
                raise cleanup_error

        class NativeOrchestrator:
            def _wait_run(self, run_id):
                native_waits.append(run_id)

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        resources.remote_slot_refs.append(cast(Any, SlotRef()))
        handle = RunHandle(worker, 1, (), resources)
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

    def test_acceptance_wait_interrupted_after_election_is_re_electable(self):
        interrupt = KeyboardInterrupt("after acceptance election")
        nested_interrupt = SystemExit("while clearing acceptance election")
        native_waits: list[int] = []

        class InterruptingHandle(RunHandle):
            interrupt_clear = False

            def __setattr__(self, name, value):
                if name == "_accept_wait_in_progress" and value is False and self.interrupt_clear:
                    self.interrupt_clear = False
                    raise nested_interrupt
                return super().__setattr__(name, value)

        class FakeWorker:
            def _wait_run_handle_accepted(self, run_id):
                native_waits.append(run_id)

        handle = InterruptingHandle(cast(Worker, FakeWorker()), 1, ())
        interrupted = False

        def interrupt_after_election(phase: str) -> None:
            nonlocal interrupted
            if phase == "after_acceptance_election" and not interrupted:
                interrupted = True
                raise interrupt

        handle._wait_boundary_hook = interrupt_after_election
        handle.interrupt_clear = True

        with pytest.raises(KeyboardInterrupt) as caught:
            handle._wait_for_acceptance()

        assert caught.value is interrupt
        assert not handle._accept_wait_in_progress
        assert not handle._launch_accepted
        assert native_waits == []

        handle._wait_for_acceptance()

        assert native_waits == [1]
        assert handle._launch_accepted
        assert not handle._accept_wait_in_progress

    def test_acceptance_wait_interrupted_after_native_wait_stays_published(self):
        interrupt = KeyboardInterrupt("after acceptance wait")
        nested_interrupt = SystemExit("while publishing acceptance")
        native_waits: list[int] = []

        class InterruptingHandle(RunHandle):
            interrupt_publish = False

            def __setattr__(self, name, value):
                if name == "_accept_wait_in_progress" and value is False and self.interrupt_publish:
                    self.interrupt_publish = False
                    raise nested_interrupt
                return super().__setattr__(name, value)

        class FakeWorker:
            def _wait_run_handle_accepted(self, run_id):
                native_waits.append(run_id)

        handle = InterruptingHandle(cast(Worker, FakeWorker()), 1, ())
        interrupted = False

        def interrupt_after_wait(phase: str) -> None:
            nonlocal interrupted
            if phase == "after_acceptance_wait" and not interrupted:
                interrupted = True
                raise interrupt

        handle._wait_boundary_hook = interrupt_after_wait
        handle.interrupt_publish = True

        with pytest.raises(KeyboardInterrupt) as caught:
            handle._wait_for_acceptance()

        assert caught.value is interrupt
        assert native_waits == [1]
        assert handle._launch_accepted
        assert not handle._accept_wait_in_progress

        handle._wait_for_acceptance()
        assert native_waits == [1]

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
            def _wait_run(self, run_id):
                assert run_id == 1

            def _release_run(self, run_id):
                released_runs.append(run_id)

        worker = Worker(level=3, num_sub_workers=0)
        worker._worker = cast(Any, object())
        worker._orch = cast(Any, NativeOrchestrator())
        resources = worker_mod._RunResources()
        first_ref = SlotRef("first", interrupts=True)
        second_ref = SlotRef("second")
        resources.remote_slot_refs.extend([cast(Any, first_ref), cast(Any, second_ref)])
        keepalive = object()
        handle = RunHandle(worker, 1, (keepalive, first_ref, second_ref), resources)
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
            def __init__(self):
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

        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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

        worker = Worker(level=3, num_sub_workers=0)
        handle = InterruptingHandle(worker, 1, (object(),))
        handle.interrupt_terminal = True
        worker._accepted_run_handles.add(handle)
        worker._hierarchical_start_cv = cast(Any, OnceInterruptingCV(worker._hierarchical_start_cv))

        worker._abandon_unsettled_run(handle, str(cancellation_error), cancellation_error)

        assert handle._terminal
        assert not handle._wait_in_progress
        assert not handle._accept_wait_in_progress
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

        class NativeOrchestrator:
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

        worker = Worker(level=3, num_sub_workers=0)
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

        class NativeOrchestrator:
            def _release_run(self, run_id):
                raise AssertionError(f"ambiguous run {run_id} must stay owned until tree teardown")

        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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

        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        assert worker._worker is None and not worker._named_heap_backings

    def test_pending_domain_drain_does_not_clear_unclaimed_owners(self):
        class NoClearList(list):
            def clear(self):
                raise AssertionError("pending owners must stay published until backend success")

        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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

        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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
        rank sessions the in-flight release is still using, which is exactly what
        ``close()`` orders its domain sweep before ``_worker.close()`` to avoid.
        """
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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

    def test_allocate_domain_outside_graph_construction_is_rejected(self):
        worker = Worker(level=3, num_sub_workers=0)
        worker._worker = cast(Any, object())
        assert worker._building_run_resources is None

        with pytest.raises(RuntimeError, match="graph is being built"):
            worker._allocate_domain(name="d", workers=(0,), window_size=4096, buffers=[])


# ---------------------------------------------------------------------------
# Test: conditional serial degradation
#
# The whole-run FIFO orders tasks. It cannot order a run's *cleanup*, which
# happens after the native fence and reaches a child through MPI control
# rather than a TaskSlot. A run that acquires device-touching cleanup therefore
# degrades this worker to depth one for exactly that run; runs that only
# dispatch tasks keep the full pipeline depth.
# ---------------------------------------------------------------------------


class TestOrderedCleanupDegradation:
    @staticmethod
    def _worker():
        worker = Worker(level=3, num_sub_workers=0)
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

    @staticmethod
    def _orch(worker, device_ids=(0,)):
        """Bind a rank inventory and observe each MPI resource command after the run fence."""
        from unittest.mock import MagicMock

        from simpler.orchestrator import Orchestrator
        from simpler.remote_l3_protocol import ControlName

        if worker.level == 3:
            topology = MpiDirectTopology.local("a2a3sim", device_ids=device_ids)
        else:
            topology = MpiDirectTopology.from_dict(
                {
                    "controller_host": "localhost",
                    "executor_ranks": [{"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim"}],
                }
            )
        hub = Mock(session_snapshot=Mock(return_value=(False, "", ())))
        worker._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
        assert worker._mpi_direct_session is not None
        worker._mpi_direct_session.active = True
        worker._worker = MagicMock()
        worker._worker.remote_malloc.return_value = (
            0,
            9,
            1,
            int(worker_mod.RemoteAddressSpace.REMOTE_HOST),
            64,
            0,
            0,
            0,
        )
        worker._lifecycle = worker_mod._Lifecycle.READY

        native = MagicMock()

        def resource_control(worker_id, control, payload):
            if control == int(ControlName.ALLOC_CHIP_BUFFER):
                size, _exportable = struct.unpack("<QB", payload)
                native.malloc(worker_id, size)
                return struct.pack("<QQQQi", native.malloc.call_count, 1, 0, 0, device_ids[worker_id])
            return b""

        worker._worker.remote_resource_control.side_effect = resource_control
        orch = Orchestrator(native, worker)
        worker._orch = cast(Any, orch)
        return orch, native

    @staticmethod
    def _alloc(worker):
        return worker.alloc_child_tensor(0, (16,), DataType.FLOAT32)

    @pytest.mark.parametrize("admission_fails", [False, True])
    def test_control_inside_a_run_passes_admission_before_malloc(self, admission_fails):
        worker = Worker(level=3, num_sub_workers=0)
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
        """A task travels the ready queue and control travels the MPI command lane.

        Their order is undefined, and two such pairs on different chips can
        each hold the command lane the other is waiting for.
        """
        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            self._alloc(worker)  # before any submit: fine
            orch_mod._admit_task_submission(worker)
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                self._alloc(worker)
        assert native.malloc.call_count == 1

    def test_caught_submit_validation_failure_does_not_forbid_later_control(self):
        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker)

        with orch_mod._callback_run(7, worker):
            with pytest.raises(TypeError, match="expects a CallableHandle"):
                orch.submit_sub(object())
            self._alloc(worker)

        native.submit_sub.assert_not_called()
        native.malloc.assert_called_once()

    def test_native_submit_attempt_forbids_later_control_even_when_it_raises(self, monkeypatch):
        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker)
        monkeypatch.setattr(
            orch_mod,
            "_require_handle",
            lambda *_args, **_kwargs: (b"digest", "python", "LOCAL_PYTHON", ()),
        )
        native.submit_sub.side_effect = RuntimeError("native submit failed")

        with orch_mod._callback_run(7, worker):
            with pytest.raises(RuntimeError, match="native submit failed"):
                orch.submit_sub(object())
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                self._alloc(worker)

        native.submit_sub.assert_called_once()
        native.malloc.assert_not_called()

    def test_each_run_starts_with_no_submissions_of_its_own(self):
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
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

        Between "no run is in flight" and the MPI send, a submit can be
        admitted and dispatch a task that races it — which is the whole thing
        the check was for. The serializer submission holds is held here too.
        """
        worker = Worker(level=3, num_sub_workers=0)
        orch, _native = self._orch(worker)

        in_control = threading.Event()
        release_control = threading.Event()
        submit_entered = threading.Event()

        def _blocking_native_malloc(*_args):
            in_control.set()
            assert release_control.wait(5.0), "test never released the control call"
            return 0x1000

        _native.malloc.side_effect = _blocking_native_malloc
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
        worker = Worker(level=3, num_sub_workers=0)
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
        worker_a = Worker(level=3, num_sub_workers=0)
        worker_a._worker = cast(Any, object())
        worker_b = Worker(level=3, num_sub_workers=0)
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
        worker_a = Worker(level=3, num_sub_workers=0)
        worker_a._worker = cast(Any, object())
        worker_b = Worker(level=3, num_sub_workers=0)
        worker_b._worker = cast(Any, object())
        orch_b, _native_b = self._orch(worker_b)

        b_handle = RunHandle(worker_b, 1, (), worker_mod._RunResources())
        worker_b._accepted_run_handles.add(b_handle)

        with worker_a._control_reservation("Worker.malloc"):
            with pytest.raises(RuntimeError, match="still in flight"):
                self._alloc(worker_b)

    def test_a_nested_worker_callback_keeps_its_callers_ordering(self):
        """An L4 callback drives its child's run on its own thread.

        The inner frame belongs to the child, so control on the parent still
        finds the parent's frame rather than falling through to a reservation
        the parent's own open callback would deadlock on.
        """
        parent = Worker(level=4, num_sub_workers=0)
        parent._worker = cast(Any, object())
        child = Worker(level=3, num_sub_workers=0)
        child._worker = cast(Any, object())
        orch_parent, native_parent = self._orch(parent)
        orch_child, native_child = self._orch(child)

        with orch_mod._callback_run(5, parent):
            with orch_mod._callback_run(9, child):
                self._alloc(child)
                parent.remote_malloc(worker=0, nbytes=64)
        native_child.await_run_admission.assert_called_once_with(9)
        native_parent.await_run_admission.assert_called_once_with(5)

    def test_run_owned_control_rechecks_the_sticky_poison(self):
        """A callback can catch a rollback failure and carry on.

        Holding the FIFO head says nothing about whether this worker still has
        reclaimable device state, so the refusal is re-read on every call.
        """
        worker = Worker(level=3, num_sub_workers=0)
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
        worker = Worker(level=3, num_sub_workers=0)
        worker._worker = cast(Any, object())
        worker._ordered_cleanup_error = RuntimeError("region rollback leaked")

        with orch_mod._callback_run(7, worker):
            with pytest.raises(RuntimeError, match="no further work is admitted"):
                orch_mod._admit_task_submission(worker)

    def test_owner_less_control_is_refused_after_a_cleanup_failure(self):
        worker = Worker(level=3, num_sub_workers=0)
        orch, _native = self._orch(worker)

        worker._ordered_cleanup_error = RuntimeError("domain release failed")
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            self._alloc(worker)

    def test_an_mpi_query_takes_the_same_ordering_as_a_command(self):
        """`committed_device_memory` is a read, and it uses the same MPI endpoint.

        Answered from behind a run that is still allocating, the number
        describes neither the state before nor the state after.
        """
        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker)
        native.committed_device_memory.return_value = 4096

        with orch_mod._callback_run(11, worker):
            assert orch.committed_device_memory(0) == 4096
        native.await_run_admission.assert_called_once_with(11)

        handle = RunHandle(worker, 1, (), worker_mod._RunResources())
        worker._accepted_run_handles.add(handle)
        with pytest.raises(RuntimeError, match="still in flight"):
            orch.committed_device_memory(0)

    def test_device_memory_info_routes_logical_id_and_takes_control_ordering(self):
        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker, (0, 1))
        expected = SimpleNamespace(free_bytes=1024, total_bytes=2048)
        native.device_memory_info.return_value = expected

        with orch_mod._callback_run(12, worker):
            assert worker.device_memory_info(1) is expected

        native.device_memory_info.assert_called_once_with(1)
        native.await_run_admission.assert_called_once_with(12)

    def test_owner_less_control_is_refused_while_a_run_is_in_flight(self):
        worker = Worker(level=3, num_sub_workers=0)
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

        `alloc_child_tensor` / `free` / `copy_to` reach a child outside any TaskSlot,
        so each one issued inside a run must wait for that run to hold the FIFO head.
        """
        from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id  # noqa: PLC0415

        worker = Worker(level=3, num_sub_workers=0)
        orch, native = self._orch(worker)
        host = create_host_shared_buffer(16 * 4, mint_owner_instance_id(), buffer_id=1)

        try:
            with orch_mod._callback_run(7, worker):
                handle = self._alloc(worker)
                assert native.await_run_admission.call_count == 1

                worker.copy_to(handle, host)
                assert native.await_run_admission.call_count == 2

                worker.free(handle)
                assert native.await_run_admission.call_count == 3
            assert native.await_run_admission.call_args_list == [call(7), call(7), call(7)]
        finally:
            host.close()

    def test_the_thin_orchestrator_forward_does_not_double_gate(self):
        """`orch.free` delegates to the Worker, which owns the gate.

        Gating both layers would be harmless but would leave two choke points
        for one command; the fence is taken exactly once.
        """
        worker = Worker(level=3, num_sub_workers=0)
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

        worker = Worker(level=4, num_sub_workers=0)
        native = MagicMock()
        native.remote_malloc.return_value = (0, 1, 1, 2, 4, 0, 0, 0)
        worker._worker = native
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._require_remote_worker_started = cast(Any, lambda _wid: None)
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

    def test_interrupted_import_release_attempts_the_rest_without_losing_debt(self, monkeypatch):
        worker = Worker(level=4, num_sub_workers=0)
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
            return handle, owner

        interrupted, interrupted_owner = imported(1, 11)
        released, released_owner = imported(2, 22)
        blocked, blocked_owner = imported(3, 33)
        blocked._acquire_slot_ref()
        worker._pending_remote_import_releases.extend([interrupted, released, blocked])
        calls = []

        def release_import(handle):
            calls.append(handle.import_id)
            if handle is interrupted:
                raise interrupt

        monkeypatch.setattr(worker, "_send_remote_release_import", release_import)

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

    def test_post_rpc_import_retirement_interrupt_never_replays_the_debt(self, monkeypatch):
        worker = Worker(level=4, num_sub_workers=0)
        interrupt = KeyboardInterrupt("owner reference retirement")

        class Owner:
            def __init__(self, *, interrupts=False):
                self.interrupts = interrupts
                self.release_calls = 0

            def _release_import_ref(self):
                self.release_calls += 1
                if self.interrupts:
                    raise interrupt

        def imported(buffer_id, import_id, owner):
            return worker_mod.RemoteBufferHandle._from_imported_mapping(
                worker_id=1,
                owner_worker_id=0,
                buffer_id=buffer_id,
                generation=1,
                import_id=import_id,
                address_space=worker_mod.RemoteAddressSpace.REMOTE_WINDOW,
                nbytes=4,
                offset=0,
                owner_handle_ref=cast(Any, owner),
            )

        interrupted_owner = Owner(interrupts=True)
        released_owner = Owner()
        interrupted = imported(1, 11, interrupted_owner)
        released = imported(2, 22, released_owner)
        worker._pending_remote_import_releases.extend([interrupted, released])
        rpc_calls = []
        monkeypatch.setattr(worker, "_send_remote_release_import", lambda handle: rpc_calls.append(handle.import_id))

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
        worker = Worker(level=4, num_sub_workers=0)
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
    def _worker(device_ids=(0, 1, 2)):
        worker = _registry_worker(0, device_ids)
        worker._worker = Mock()
        assert worker._mpi_direct_session is not None
        worker._mpi_direct_session.active = True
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
        worker = self._worker()
        worker._config["platform"] = "a5sim"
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
                ) == (1, 0, 1)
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
            worker._allocate_domain(name="d", workers=members, window_size=64, buffers=[], workspace_mask=2)

        handle = resources.live_domains["d"]
        release_targets = members if unknown_reply else owners
        assert handle.workers == release_targets
        assert handle.contexts == {}, "failed initialization must not publish usable contexts"
        assert worker._live_domains["d"] is handle
        assert resources.requires_ordered_cleanup, "a leaked window did not degrade the successor"

        release_headers = {}
        abort_calls = []
        cw = SimpleNamespace(comm_abort_domain_windows=lambda *args: abort_calls.append(args))

        def capture_release(chip_id, _command, payload):
            raw = payload[8:]
            allocation, count, rank, abort, _nbuf = worker_mod._DOMAIN_REQ_HEADER.unpack(raw)
            release_headers[chip_id] = (allocation, count, rank, abort)
            chip = Worker(level=2, platform="a5sim", runtime="tensormap_and_ringbuffer")
            chip._chip_worker = cw
            chip._mpi_chip_comm_handle = 1
            if chip_id in owners:
                chip._mpi_chip_domains[allocation] = worker_mod._MpiChipDomain(payload[:8], allocation, rank, count)
            assert chip._release_mpi_chip_domain(payload[:8], raw) == allocation
            return b""

        monkeypatch.setattr(worker, "_dispatch_control_domain", Worker._dispatch_control_domain.__get__(worker))
        monkeypatch.setattr(worker, "_global_domain_control", capture_release)
        worker._release_domain_claimed(handle)
        assert not worker._comm_domain_alloc_errors
        assert (worker._comm_domain_error is not None) is (unknown_reply and not failed_rank_owns)

        assert release_headers == {
            chip: (handle.allocation_id, len(members), members.index(chip), 1) for chip in release_targets
        }

        assert sorted(abort_calls) == sorted(
            (1, handle.allocation_id, len(members), members.index(chip)) for chip in owners
        )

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

    @pytest.mark.parametrize("fault", ["short native window", "result conversion failed"])
    def test_chip_domain_retains_commit_if_native_result_cannot_be_published(self, fault):
        def allocate(*args, **kwargs):
            assert kwargs["workspace_mask"] == 0
            ctypes.c_uint64.from_address(args[5]).value = 1
            if fault == "result conversion failed":
                raise MemoryError(fault)
            return 0xC7, 0xB000, 3

        worker = Worker(level=2, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        chip = worker._chip_worker = Mock(comm_alloc_domain_windows=Mock(side_effect=allocate))
        owner = bytes.fromhex("0123456789abcdef")
        worker._mpi_chip_comm_config = (0, 1)
        worker._mpi_chip_comm_handle = 1
        request = worker_mod._DOMAIN_REQ_HEADER.pack(7, 1, 0, 64, 1) + struct.pack("<QI", 4, 0)
        owned, state, error = worker._alloc_mpi_chip_domain(owner, request, 0)
        assert owned == 1 and error and not state.backings
        expected = "chip domain window has 3 bytes; requested 64" if fault == "short native window" else fault
        assert error == expected
        release = worker_mod._DOMAIN_REQ_HEADER.pack(7, 1, 0, 1, 0)
        worker._release_mpi_chip_domain(owner, release)
        chip.comm_abort_domain_windows.assert_called_once_with(1, 7, 1, 0)

    @pytest.mark.parametrize("acknowledged", [False, True])
    def test_a_fully_failed_domain_allocation_owes_nothing(self, monkeypatch, acknowledged):
        worker = self._worker()
        worker._config["platform"] = "a5sim"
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
            worker._allocate_domain(name="d", workers=(0, 1, 2), window_size=64, buffers=[])

        if acknowledged:
            assert "d" not in resources.live_domains and "d" not in worker._live_domains
            assert not resources.requires_ordered_cleanup
        else:
            handle = resources.live_domains["d"]
            assert worker._live_domains["d"] is handle and handle.workers == (0, 1, 2)
            assert resources.requires_ordered_cleanup
        assert bool(worker._comm_domain_alloc_errors) is not acknowledged
        with pytest.raises(RuntimeError, match="no rank committed" if acknowledged else "admission stopped"):
            worker._allocate_domain(name="retry", workers=(0, 1, 2), window_size=64, buffers=[])
        assert len(attempted) == (2 if acknowledged else 1)

    def test_domain_fanout_launches_later_ranks_after_a_start_boundary_interrupt(self, monkeypatch):
        worker = self._worker()
        calls: list[int] = []
        monkeypatch.setattr(worker, "_global_domain_control", lambda chip_idx, _op, _payload: calls.append(chip_idx))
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

        retained = SimpleNamespace(_keepalive=object())
        handles = InterruptingHandleList(retained)
        cursor = worker_mod._AbandonedRunKeepaliveCursor(cast(Any, handles))

        cursor.drain()

        assert cursor.first_error is first_interrupt
        assert retained._keepalive is None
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

        monkeypatch.setattr(worker, "_global_domain_control", lambda chip, op, payload: release(chip, payload))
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

        monkeypatch.setattr(worker, "_global_domain_control", lambda chip, op, payload: release(chip, payload))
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
        worker = self._worker((0, 1))
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        calls: list[int] = []
        monkeypatch.setattr(worker, "_global_domain_control", lambda chip_idx, _op, _payload: calls.append(chip_idx))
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

    def test_comm_init_preserves_first_interrupt_and_marks_domain_unavailable(self, monkeypatch):
        worker = self._worker((0,))
        interrupt = KeyboardInterrupt("comm initialization interruption")
        calls = []
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
        monkeypatch.setattr(worker, "_global_domain_control", lambda rank, _op, _payload: calls.append(rank))
        start = worker_mod._start_and_join_threads

        def interrupted(items, target, **kwargs):
            start(items, target, **kwargs)
            raise interrupt

        monkeypatch.setattr(worker_mod, "_start_and_join_threads", interrupted)
        with pytest.raises(KeyboardInterrupt) as caught:
            worker._ensure_comm_base()
        assert caught.value is interrupt and worker._comm_domain_error is interrupt
        assert calls == [0] and not worker._comm_base_ready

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

    @pytest.mark.parametrize("operation", ("domain_alloc", "domain_release"))
    def test_shm_owner_retries_an_interrupt_at_cleanup_call_entry(self, monkeypatch, operation):
        worker = self._worker((0,))
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")

        if operation == "domain_alloc":
            monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)

            def commit_domain(*, reply_shms, mpi_refs, **_kwargs):
                mpi_refs[0] = encode_domain_buffer_refs([])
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
                if operation == "domain_alloc":
                    worker._allocate_domain(name="d", workers=(0,), window_size=64, buffers=[])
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

    @pytest.mark.parametrize("operation", ("domain_alloc", "domain_release"))
    def test_shm_lifecycle_defers_main_thread_interrupt_until_cleanup(self, monkeypatch, operation):
        worker = self._worker((0,))
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_comm_plan_rootinfo_path", lambda: "/tmp/comm-rootinfo")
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

        if operation == "domain_alloc":
            monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)

            def commit_domain(*, reply_shms, mpi_refs, **_kwargs):
                mpi_refs[0] = encode_domain_buffer_refs([])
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
                if operation == "domain_alloc":
                    worker._allocate_domain(name="d", workers=(0,), window_size=64, buffers=[])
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
        (("domain_alloc", 1), ("domain_alloc", 2), ("domain_release", 1)),
    )
    def test_created_shm_is_owned_before_the_caller_can_register_it(
        self, monkeypatch, operation, interrupt_create_call
    ):
        worker = self._worker((0,))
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
                    worker._allocate_domain(name="d", workers=(0,), window_size=64, buffers=[])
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
        worker = self._worker((0,))
        resources = worker_mod._RunResources()
        worker._building_run_resources = resources
        monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
        staged_shms: list[SharedMemory] = []

        def successful_dispatch(*, request_shms, reply_shms, mpi_refs, **_kwargs):
            mpi_refs[0] = encode_domain_buffer_refs([])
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
                worker._allocate_domain(name="d", workers=(0,), window_size=64, buffers=[])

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
        worker = self._worker((0,))
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._next_level_worker_ids = [0]
        worker._validate_worker_chip_id = cast(Any, lambda _wid: None)

        def _interrupted(*_args):
            raise KeyboardInterrupt

        worker._worker = cast(Any, SimpleNamespace(remote_resource_control=_interrupted))
        with pytest.raises(KeyboardInterrupt):
            worker._create_worker_chip_region(0, 4096, 64)
        assert worker._delegated_session_fatal is not None
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_delegated_session_fatal("submit")

    def test_an_ordinary_region_create_failure_does_not_refuse_further_work(self):
        worker = self._worker((0,))
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._next_level_worker_ids = [0]
        worker._validate_worker_chip_id = cast(Any, lambda _wid: None)

        def _failed(_worker_id, _sub_cmd, payload):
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

        worker._worker = cast(Any, SimpleNamespace(remote_resource_control=_failed))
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
            with worker._control_reservation("Worker.malloc"):
                pass


class _StubOrch:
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


# ---------------------------------------------------------------------------
def test_mpi_chip_sidecar_write_failure_reclaims_the_unlaunched_run(tmp_path):
    from contextlib import nullcontext

    from simpler.mpi_chip_progress import ChipDispatch
    from simpler.remote_l3_protocol import TaskDispatchIdentity

    path = tmp_path / "parent"
    path.write_bytes(b"regular file")
    dispatch = ChipDispatch(TaskDispatchIdentity(1, 2, 0, 0, 1), bytes(8), 0, 0, str(path / "capture"), bytes(32))
    native, run = Mock(), Mock()
    native.lease_identity = (0, 1, 2)
    run._run_id = 1
    owner = Mock(
        spec=Worker,
        _operation_lease=lambda _: nullcontext(),
        _resolve_handle=Mock(),
        _submit_l2_locked=Mock(return_value=run),
        _chip_runs={1: native},
    )
    with pytest.raises(OSError):
        Worker._stage_mpi_chip_task(owner, object(), object(), SimpleNamespace(output_prefix=""), dispatch)
    native.abandon.assert_called_once_with()
    run.wait.assert_called_once_with()
    native.activate.assert_not_called()
    assert path.read_bytes() == b"regular file"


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


@pytest.mark.parametrize("prepared", [False, True], ids=["validated", "prepared"])
@pytest.mark.parametrize("cleanup", ["released", "retained", "raises"])
@pytest.mark.parametrize("ccu", [False, True], ids=["chip", "ccu"])
def test_mpi_peer_cancel_before_activation_uses_native_ownership_proof(prepared, cleanup, ccu):
    from simpler.buffer import BackendKind
    from simpler.mpi_chip_progress import MpiChipProgress
    from simpler.remote_l3_protocol import Frame, FrameType

    worker, native, run, mission = Mock(), Mock(), Mock(), Mock()
    native._owner_recovery_required = cleanup != "released"
    native.launched = False
    native.preparation_disposition.value = 2 if prepared else 1
    native.lease_identity = (0, 1, 7)
    mission.started = False
    worker._mpi_ccu_terminal = False
    worker._stage_mpi_chip_task.return_value = (run, native)
    worker._stage_mpi_ccu_task.return_value = (run, native, mission)
    worker._chip_worker.admissible_run_resource_sets = 2
    if cleanup == "raises":
        native.abandon.side_effect = RuntimeError("chip owner is unconfirmed")
    backing = Mock()
    tensor = SimpleNamespace(buffer=SimpleNamespace(backend_kind=BackendKind.POSIX_SHM, identity=27))
    registry = worker._l2_import_registry.return_value
    frames = []
    conn = SimpleNamespace(send_frame=lambda header, payload: frames.append(Frame(header, payload)))
    progress = MpiChipProgress(worker, conn, {"session_id": 1, "worker_id": 0}, 2)
    progress.stage(7, True, None, None, None, [tensor], [backing], None, [(1, 2, 3)] if ccu else ())
    assert not progress.cancel(77)
    assert progress.cancel(7)
    progress.poll()
    progress.activate(7)
    native.activate.assert_not_called()
    native.abandon.assert_called_once_with()
    native.request_peer_cancel.assert_called_once_with()
    if ccu:
        mission.discard.assert_called_once_with()
        mission.begin.assert_not_called()
    assert registry.unregister.call_count == int(cleanup == "released")
    assert worker.release_buffer.call_count == int(cleanup == "released")
    assert [frame.header.frame_type for frame in frames] == [FrameType.TASK_PROGRESS, FrameType.COMPLETION]
    assert b"cancelled before activation" in frames[-1].payload
    assert not progress.tasks


@pytest.mark.parametrize(
    "point", ["chip activation", "chip wait", "mission begin", "mission finish", "mission discard"]
)
def test_mpi_ccu_failure_retains_started_mission_and_issues_one_completion(point):
    from simpler.buffer import BackendKind
    from simpler.mpi_chip_progress import MpiChipProgress
    from simpler.remote_l3_protocol import Frame, FrameType

    worker, native, run, mission = Mock(), Mock(), Mock(), Mock()
    worker._mpi_ccu_terminal = False
    worker._chip_worker.admissible_run_resource_sets = 2
    native._owner_recovery_required = False
    native.preparation_disposition.value = 2
    native.lease_identity = (0, 1, 7)
    native.launched = native._execution_ended = False
    mission.started = False

    def begin():
        mission.started = True
        if point == "mission begin":
            raise RuntimeError(point)

    def activate():
        if point == "chip activation":
            raise RuntimeError(point)
        native.launched = native._execution_ended = True

    mission.begin.side_effect = begin
    native.activate.side_effect = activate
    native.done.side_effect = lambda: native._execution_ended
    if point == "chip wait":
        run.wait.side_effect = RuntimeError(point)
    elif point == "mission discard":
        mission.discard.side_effect = RuntimeError(point)
    elif point == "mission finish":
        mission.finish.side_effect = RuntimeError(point)
    worker._stage_mpi_ccu_task.return_value = (run, native, mission)
    frames = []
    progress = MpiChipProgress(
        worker,
        SimpleNamespace(send_frame=lambda header, payload: frames.append(Frame(header, payload))),
        {"session_id": 1, "worker_id": 0},
        2,
    )
    tensor = SimpleNamespace(buffer=SimpleNamespace(backend_kind=BackendKind.POSIX_SHM, identity=27))
    progress.stage(7, True, None, None, None, [tensor], [Mock()], None, [(1, 2, 3)])
    if point == "mission discard":
        progress.cancel(7)
    else:
        progress.activate(7)
    progress.poll()
    assert len([frame for frame in frames if frame.header.frame_type == FrameType.COMPLETION]) == 1
    assert point.encode() in frames[-1].payload
    assert worker._mpi_ccu_terminal
    worker.release_buffer.assert_not_called()
    assert progress.failed and not progress.tasks
