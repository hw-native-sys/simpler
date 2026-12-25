# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import copy
import importlib
import os
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from multiprocessing import get_context, shared_memory
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import simpler.task_interface as task_interface_mod
import simpler.worker as worker_mod
from simpler._shared_memory import SharedMemoryAttachment
from simpler.buffer import AccessMode, AddressSpace, buffer_reference, wrap_vmm_window
from simpler.comm_domain import HostBufferMapping
from simpler.orchestrator import _callback_run
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
    CommTeardownDeferred,
    DataType,
    GlobalCommDomainHandle,
    TaskArgs,
)
from simpler.worker import Worker
from simpler.worker_spec import WorkerSpec


@pytest.fixture
def rejected_collective_scene(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "st/worker"
    monkeypatch.syspath_prepend(str(root))
    scene = importlib.import_module("collectives.allreduce.test_allreduce")
    assert scene.__file__ is not None
    assert Path(scene.__file__).resolve() == root / "collectives/allreduce/test_allreduce.py"
    return scene


@pytest.mark.parametrize(
    "damage, damaged_device",
    [
        (None, 3),
        ("sdk-alone", 3),
        ("foreign-pid", 3),
        ("stale", 3),
        ("wrong-orch", 3),
        ("wrong-scheduler", 3),
        ("wrong-sdk", 3),
        ("success", 3),
        ("missing", 3),
        ("wrong-orch", 5),
        ("missing", 5),
    ],
)
def test_rejected_collective_requires_owned_fault_and_strong_error(
    rejected_collective_scene, tmp_path, damage, damaged_device
):
    failure = (
        "chip_process dev=3: chip run: RuntimeError: chip run lane is poisoned: "
        "finalize_native_run failed with code 507018 "
        "(run_id=1 slot=0 generation=1 dispatch_id=1)"
    )
    fault = (
        "[mono_ns=123][T0x1][ERROR] copy_back_run_outputs_impl: [runtime_maker.cpp:1111] "
        "simpler runtime failed: orch_error_code=100801 sched_error_code=0 runtime_status=-100801\n"
    )
    logs = {}
    for device, pid in [(3, 111), (5, 222)]:
        source = tmp_path / f"host.{pid}.log"
        prefix = fault if damage == "stale" else "prior setup record\n"
        body = fault
        if device == damaged_device:
            if damage in ("sdk-alone", "stale"):
                body = "SDK error 507018\n"
            elif damage == "wrong-orch":
                body = body.replace("orch_error_code=100801", "orch_error_code=6")
            elif damage == "wrong-scheduler":
                body = body.replace("sched_error_code=0", "sched_error_code=100")
            elif damage == "foreign-pid":
                source = tmp_path / "host.999.log"
        source.write_text(prefix + body)
        logs[device] = (pid, source, len(prefix.encode()))
    if damage == "missing":
        logs[damaged_device][1].unlink()
    elif damage == "wrong-sdk":
        failure = failure.replace("507018", "507011")
    elif damage == "success":
        failure = "execution succeeded"
    copied = rejected_collective_scene._copy_rejected_rank_logs(logs, tmp_path / "captured")
    if damage is None:
        rejected_collective_scene._assert_rejected_domain_error(failure, "a2a3", copied)
    else:
        with pytest.raises(AssertionError):
            rejected_collective_scene._assert_rejected_domain_error(failure, "a2a3", copied)


def test_rejected_collective_keeps_sim_invalid_args_contract(rejected_collective_scene):
    rejected_collective_scene._assert_rejected_domain_error("run failed with code -100801", "a2a3sim", {})
    with pytest.raises(AssertionError):
        rejected_collective_scene._assert_rejected_domain_error("run failed with code 507018", "a2a3sim", {})


@pytest.mark.timeout(10)
def test_rejected_collective_reads_the_inherited_native_process_sink(
    rejected_collective_scene, drain_host_log, tmp_path
):
    from _task_interface import _host_log_directory  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from simpler.task_interface import _native_emit_host_log  # noqa: PLC0415

    directory = Path(_host_log_directory())
    read_fd, write_fd = os.pipe()
    worker_mod._initialize_host_log(defer_writer=True)
    try:
        pid = os.fork()
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        worker_mod._start_host_log_writer()
        raise
    if pid == 0:
        os.close(write_fd)
        try:
            assert os.read(read_fd, 1) == b"1"
            assert Path(_host_log_directory()) == directory
            worker_mod._start_host_log_writer()
            assert _native_emit_host_log(40, "collective_sink_control", "owned child host-log record")
            worker_mod._exit_after_host_log_flush(0)
        except BaseException:
            os._exit(1)
    os.close(read_fd)
    source = directory / f"host.{pid}.log"
    offset = source.stat().st_size if source.exists() else 0
    reaped = False
    poll = threading.Event()
    try:
        os.write(write_fd, b"1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            found, status = os.waitpid(pid, os.WNOHANG)
            if found == pid:
                reaped = True
                assert os.waitstatus_to_exitcode(status) == 0
                break
            poll.wait(0.001)
        assert reaped, "native host-log child did not exit"
    finally:
        os.close(write_fd)
        if not reaped:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        worker_mod._start_host_log_writer()
    captured = rejected_collective_scene._copy_rejected_rank_logs({3: (pid, source, offset)}, tmp_path / "owned")
    assert "[ERROR] collective_sink_control: owned child host-log record" in captured[3]["text"]


@contextmanager
def _domain_worker(level):
    child = Worker(
        level=3,
        l2_transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        device_ids=[0, 1],
        num_sub_workers=0,
        comm_profile="sim",
        global_device_ranks=[10, 20],
    )
    worker = child
    members = [1, 0]
    try:
        if level == 4:
            worker = Worker(level=4, num_sub_workers=0)
            node = worker.add_worker(child)
            members = [(node, 1), (node, 0)]
        deadline = time.monotonic() + 10 if level == "external-l3" else None
        worker.init(_startup_deadline=deadline)
        yield worker, members
    finally:
        if getattr(worker, "_expected_domain_debt", False):
            _close_with_domain_debt(worker)
        else:
            worker.close()


@pytest.fixture(params=[3, 4])
def domain_worker(request):
    with _domain_worker(request.param) as state:
        yield state


@pytest.fixture(scope="module")
def domain_group_callable():
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    source = Path(__file__).parent / "support/kernel_stream_success.cpp"
    binary = KernelCompiler("a2a3sim").compile_orchestration("tensormap_and_ringbuffer", str(source))

    def build(*directions):
        return ChipCallable.build(
            signature=list(directions), func_name="aicpu_orchestration_entry", binary=binary, children=[]
        )

    return build


def _request(members, **changes) -> dict[str, Any]:
    config = dict(
        name="tp",
        members=members,
        window_size=4096,
        buffers=[CommBufferSpec("payload", "uint8", 32, 64)],
        retain_after_run=True,
    )
    config.update(changes)
    return config


@pytest.mark.parametrize("level", [3, 4])
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_domain_rank_uses_caller_order_with_sparse_worker_ids(level, transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    children = []
    for device, (worker_id, chip_id) in enumerate(((25, 7), (7, 25))):
        chip = WorkerSpec(2, worker_id=worker_id if level == 3 else chip_id, device_id=device)
        children.append(chip if level == 3 else WorkerSpec(3, worker_id=worker_id, children=[chip]))
    members = [25, 7] if level == 3 else [(25, 7), (7, 25)]
    with Worker(WorkerSpec(level, children=children), platform="a2a3sim", transport=transport) as worker:
        worker.init()
        domain = _retained(worker, members)
        for rank, worker_id in enumerate((25, 7)):
            member = domain.member(rank)
            assert (member.domain_rank, member.global_device_rank) == (rank, 1 - rank)
            assert member.buffers["payload"].owner_worker_id == worker_id
            if level == 3:
                assert domain.workers[rank] == member.local_worker_id == worker_id
                if transport == "mailbox":
                    assert domain[worker_id] is domain.local_context(rank)
            else:
                assert (member.node_worker_id, member.local_worker_id) == members[rank]

        def write(orch, _args, _cfg):
            assert orch.get_or_allocate_domain(**_request(members)) is domain
            for rank in range(2):
                orch.copy_to_domain(domain, rank, bytes([rank + 1]), buffer="payload")

        def read(orch, _args, _cfg):
            for rank in range(2):
                assert orch.copy_from_domain(domain, rank, 1, buffer="payload") == bytes([rank + 1])

        write_entry = worker.register(write, kind="orch")
        read_entry = worker.register(read, kind="orch")
        with domain.request():
            worker.run(write_entry)
            worker.run(read_entry)
        domain.release()
        assert domain.freed


def _close_with_domain_debt(worker):
    worker._expected_domain_debt = True
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.close()
    assert not worker._cleanup_journal.empty and worker._worker is None
    assert not worker._chip_pids and not worker._next_level_pids
    assert not worker._chip_shms and not worker._next_level_shms


def _retained(worker, members):
    saved = []
    worker.run(
        worker.register(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))), kind="orch")
    )
    return saved[0]


def test_local_and_global_domains_share_one_reference_sequence():
    with _domain_worker(3) as (worker, members):
        node = worker._local_domain_node_id()

        def allocate(orch, _args, _cfg):
            global_domain = worker._allocate_global_domain(
                **_request(tuple((node, member) for member in members), name="global")
            )
            local_domain = orch.allocate_domain(**_request(members, name="local"))
            global_domain._config = local_domain._config  # Mark the directly built domain ready for lookup.
            assert global_domain.ref != local_domain.ref
            assert orch.get_domain(global_domain.ref) is global_domain
            assert orch.get_domain(local_domain.ref) is local_domain

        worker.run(worker.register(allocate, kind="orch"))


def test_explicit_empty_workspace_selection_round_trips_to_chip(domain_worker):
    worker, members = domain_worker
    saved = []
    request = _request(members, workspace_engines=[])
    worker.run(worker.register(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**request)), kind="orch"))
    assert saved[0]._config.workspace_mask() == 0
    worker.run(
        worker.register(lambda orch, _args, _cfg: saved.append(orch.get_or_allocate_domain(**request)), kind="orch")
    )
    assert saved[0] is saved[1]
    worker.run(
        worker.register(
            lambda orch, _args, _cfg: saved.append(orch.get_or_allocate_domain(**_request(members))), kind="orch"
        )
    )
    assert saved[0] is saved[2]


def _tensor_args(domain):
    args = TaskArgs()
    args.add_tensor(domain.member(0).buffers["payload"].tensor([8], DataType.UINT8))
    return args


def _authorize(worker, args, target):
    worker._prepare_buffer_references(args, None, target)
    worker._child_prov_check_dispatch_locked(args, target, api="test")


@contextmanager
def _race(first, second, entered, resume):
    errors = []

    def invoke(action):
        try:
            action()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=invoke, args=(action,)) for action in (first, second)]
    threads[0].start()
    try:
        assert entered.wait(5)
        threads[1].start()
        yield
    finally:
        resume.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()
    assert errors == []


@pytest.mark.parametrize("sizes", [(4,), (64, 16), (80, 64), (4096, 4096, 16, 16, 16)])
def test_unaligned_buffer_sizes_are_rejected_before_allocation(domain_worker, monkeypatch, sizes):
    worker, members = domain_worker
    specs = [CommBufferSpec(f"buffer_{i}", "uint8", size, size) for i, size in enumerate(sizes)]

    def unexpected_allocation(**_kwargs):
        pytest.fail("invalid buffer layout reached the allocation backend")

    monkeypatch.setattr(worker, "_allocate_domain", unexpected_allocation)
    monkeypatch.setattr(worker, "_allocate_global_domain", unexpected_allocation)

    def build(orch, _args, _cfg):
        for allocate in (orch.allocate_domain, orch.get_or_allocate_domain):
            with pytest.raises(ValueError, match="buffer_.*nbytes.*64"):
                allocate(**_request(members, window_size=16384, buffers=specs))
        assert worker.live_domains == {}
        assert tuple(spec.nbytes for spec in specs) == sizes

    worker.run(worker.register(build, kind="orch"))


def test_unaligned_window_size_is_rejected_before_allocation(domain_worker, monkeypatch):
    worker, members = domain_worker

    def unexpected_allocation(**_kwargs):
        pytest.fail("unaligned rank stride reached the allocation backend")

    monkeypatch.setattr(worker, "_allocate_domain", unexpected_allocation)
    monkeypatch.setattr(worker, "_allocate_global_domain", unexpected_allocation)

    def build(orch, _args, _cfg):
        for allocate in (orch.allocate_domain, orch.get_or_allocate_domain):
            with pytest.raises(ValueError, match="window_size.*64"):
                allocate(**_request(members, window_size=65))
        assert worker.live_domains == {}

    worker.run(worker.register(build, kind="orch"))


def test_caller_padded_buffers_keep_exact_offsets_and_logical_sizes(domain_worker):
    worker, members = domain_worker
    specs = [
        CommBufferSpec("signal", "int32", 1, 64),
        CommBufferSpec("payload", "uint8", 80, 128),
        CommBufferSpec("tail", "int32", 1, 64),
    ]

    def build(orch, _args, _cfg):
        with pytest.raises(ValueError, match="buffers exceed window_size"):
            orch.allocate_domain(**_request(members, window_size=192, buffers=specs))
        assert worker.live_domains == {}
        with orch.allocate_domain(**_request(members, window_size=256, buffers=specs)) as domain:
            for name, offset, nbytes in (("signal", 0, 64), ("payload", 64, 128), ("tail", 192, 64)):
                assert domain.buffer_range(name) == (offset, nbytes)
                if worker.level == 3:
                    for rank in range(len(members)):
                        context = domain.local_context(rank)
                        assert context.buffers[name].base == context.local_window_base + offset
                        assert context.buffers[name].base % 64 == 0
                        assert context.actual_window_size == 256
            orch.copy_to_domain(domain, 0, b"x" * 80, buffer="payload")
            assert orch.copy_from_domain(domain, 0, 80, buffer="payload") == b"x" * 80
            assert domain._config is not None
            assert [(spec.count, spec.nbytes) for spec in domain._config.specs()] == [(1, 64), (80, 128), (1, 64)]

    worker.run(worker.register(build, kind="orch"))


def test_reuse_snapshot_data_and_second_run_release(domain_worker):
    worker, members = domain_worker
    request = _request(members)
    saved = []

    def first(orch, _args, _cfg):
        handle = orch.get_or_allocate_domain(**request)
        assert type(handle) is CommDomainHandle is GlobalCommDomainHandle
        assert orch.get_or_allocate_domain(**request) is handle
        assert orch.get_domain("tp") is handle
        assert orch.get_domain(handle.ref) is handle and not handle.borrowed
        payload = handle.member(0).buffers["payload"]
        assert payload.tensor([8], DataType.UINT8).buffer.identity == payload.identity
        assert handle.buffers[0].dtype == "uint8" and handle.buffers[0].count == 32
        assert handle.requested_window_size == 4096
        assert handle.member(0).local_worker_id == 1
        assert [handle.member(rank).global_device_rank for rank in range(2)] == [20, 10]
        orch.copy_to_domain(handle, 0, b"retained", buffer="payload", offset=3)
        saved.append((handle, orch))

    worker.run(worker.register(first, kind="orch"))
    handle, orch = saved[0]
    allocation_count = worker._next_alloc_id
    assert not handle.released and not handle.freed
    assert worker.live_domains == {"tp": handle}
    for name in ("tp", "missing"):
        with pytest.raises(RuntimeError, match="callback"):
            orch.get_or_allocate_domain(**dict(request, name=name))
    # Mutating a caller-owned spec cannot rewrite the captured configuration.
    request["buffers"][0].dtype = "int8"

    def second(orch, _args, _cfg):
        with pytest.raises(ValueError, match="buffers"):
            orch.get_or_allocate_domain(**request)
        same = orch.get_or_allocate_domain(**_request(members))
        assert same is handle and worker._next_alloc_id == allocation_count
        assert orch.copy_from_domain(same, 0, 8, buffer="payload", offset=3) == b"retained"
        orch.release_domain(same)
        assert same.released and not same.freed
        with pytest.raises(KeyError):
            orch.get_domain("tp")
        with pytest.raises(RuntimeError, match="released"):
            same.member(0)

    worker.run(worker.register(second, kind="orch"))
    assert handle.freed and worker.live_domains == {}
    handle.release()


def test_configuration_conflicts_have_no_device_effect(domain_worker, monkeypatch):
    worker, members = domain_worker
    request = _request(members)
    mutations = [dict(members=list(reversed(members))), dict(window_size=8192), dict(retain_after_run=False)]
    for field, value in (
        ("name", "other"),
        ("dtype", "int8"),
        ("count", 8),
        ("nbytes", 128),
        ("load_from_host", True),
        ("store_to_host", True),
    ):
        specs = copy.deepcopy(request["buffers"])
        setattr(specs[0], field, value)
        mutations.append(dict(buffers=specs))

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**request)
        allocated = worker._next_alloc_id
        with pytest.raises(ValueError, match="already live"):
            orch.allocate_domain(**request)
        for mutation in mutations:
            with pytest.raises(ValueError, match="configuration differs"):
                orch.get_or_allocate_domain(**dict(request, **mutation))
        child = worker if worker.level == 3 else worker._next_level_workers[0]
        with monkeypatch.context() as patch:
            patch.setitem(child._config, "global_device_ranks", [30, 40])
            with pytest.raises(ValueError, match="topology"):
                orch.get_or_allocate_domain(**request)
        assert worker._next_alloc_id == allocated
        assert orch.get_domain("tp") is handle
        handle.release()

    worker.run(worker.register(build, kind="orch"))


def test_release_rebuild_does_not_remove_replacement(domain_worker):
    worker, members = domain_worker
    saved = []

    def build(orch, _args, _cfg):
        old = orch.allocate_domain(**_request(members))
        args, ref, identity = _tensor_args(old), old.ref, old.member(0).buffers["payload"].identity
        old.release()
        target = members[0] if worker.level == 3 else members[0][0]
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, args, target)
        new = orch.allocate_domain(**_request(members))
        assert old.domain_id != new.domain_id
        assert new.ref != ref and new.member(0).buffers["payload"].identity != identity
        with pytest.raises(KeyError):
            orch.get_domain(ref)
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, args, target)
        assert orch.get_domain("tp") is new
        saved.extend((old, new))

    worker.run(worker.register(build, kind="orch"))
    old, new = saved
    assert old.freed and not new.freed
    assert worker.live_domains == {"tp": new}
    worker.run(worker.register(lambda orch, _args, _cfg: orch.release_domain(orch.get_domain("tp")), kind="orch"))
    assert new.freed


def test_context_exit_and_worker_close(domain_worker):
    worker, members = domain_worker
    saved = []

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        with pytest.raises(LookupError):
            with orch.get_or_allocate_domain(**_request(members)) as same:
                assert same is handle
                raise LookupError("body failure")
        assert handle.released and not handle.freed
        saved.append(handle)
        saved.append(orch.allocate_domain(**_request(members)))

    worker.run(worker.register(build, kind="orch"))
    assert saved[0].freed and not saved[1].freed
    worker.close()
    assert saved[1].released and saved[1].freed
    extra_release_calls = 0
    orig_release = saved[1]._release_fn

    def unexpected_release(domain_handle):
        nonlocal extra_release_calls
        extra_release_calls += 1
        return orig_release(domain_handle)

    saved[1]._release_fn = unexpected_release
    saved[1].release()
    assert saved[1].freed and extra_release_calls == 0


def test_missing_lookup(domain_worker):
    worker, members = domain_worker

    def build(orch, _args, _cfg):
        with pytest.raises(KeyError):
            orch.get_domain("missing")
        orch.allocate_domain(**_request(members)).release()

    worker.run(worker.register(build, kind="orch"))


def test_post_allocation_failure_does_not_publish_an_incomplete_handle(monkeypatch):
    worker = Worker(
        l2_transport="mailbox",
        level=3,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        device_ids=[0],
        num_sub_workers=0,
    )
    try:
        worker.init()

        def fail_metadata(*_args):
            raise RuntimeError("metadata assembly failed")

        def build(orch, _args, _cfg):
            with monkeypatch.context() as patch:
                patch.setattr(worker_mod, "GlobalDomainMember", fail_metadata)
                with pytest.raises(RuntimeError, match="metadata assembly failed"):
                    orch.get_or_allocate_domain(**_request([0]))
            with pytest.raises(KeyError):
                orch.get_domain("tp")

        worker.run(worker.register(build, kind="orch"))
        assert worker.live_domains == {}
        worker.run(
            worker.register(
                lambda orch, _args, _cfg: orch.get_or_allocate_domain(**_request([0])).release(), kind="orch"
            )
        )
    finally:
        worker.close()


def test_failed_creation_stays_cleanup_owned_without_becoming_public(monkeypatch):
    worker = Worker(level=3, device_ids=[0], num_sub_workers=0)
    worker._worker = SimpleNamespace()
    worker._lifecycle = worker_mod._Lifecycle.READY
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    released = []
    failed = []
    first = True

    def in_memory_shms(_count, action, **kwargs):
        owner = SimpleNamespace(create=lambda size: SimpleNamespace(buf=bytearray(size)))
        result = action(owner)
        if kwargs.get("after_success"):
            kwargs["after_success"]()
        return result

    def dispatch(**kwargs):
        nonlocal first
        if kwargs["op"] == "release":
            released.append(kwargs["allocation_id"])
            return
        request = kwargs["request_shms"][0].buf
        count = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request)[4]
        reply = kwargs["reply_shms"][0].buf
        worker_mod._DOMAIN_REPLY_HEADER.pack_into(reply, 0, 1, 0xC0, 0x1000, 8192, count + 1 if first else count)
        if first:
            first = False
            failed.append(worker._live_domains["tp"])
        else:
            struct.pack_into("<Q", reply, worker_mod._DOMAIN_REPLY_HEADER.size, 0x1000)

    monkeypatch.setattr(worker_mod, "_run_with_owned_shared_memory", in_memory_shms)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
    request = dict(
        name="tp", members=[0], window_size=4096, buffers=[CommBufferSpec("x", "uint8", 4, 64)], retain_after_run=True
    )
    try:
        with _callback_run(1, worker):
            with pytest.raises(RuntimeError, match="reply buffer_count"):
                worker._comm_domain(**request, reuse=False)
            old = failed[0]
            assert worker.live_domains == {}
            with pytest.raises(KeyError):
                worker._get_domain("tp")
            assert old.released and not old.freed
            assert old in resources.pending_release_domains
            new = worker._comm_domain(**request, reuse=True)
            assert new.requested_window_size == 4096 and new.mapping_size == 8192
            assert new is not old and new._config is not None
            assert new.member(0).global_device_rank == 0
            assert new.allocation_id != old.allocation_id
            worker._execute_pending_domain_releases(resources)
            assert old.freed and released == [old.allocation_id]
            assert not new.released and not new.freed
            assert worker._get_domain("tp") is new
    finally:
        # Fake native objects contain no device allocations or operating-system mappings.
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()
        worker.close()


def test_nonretained_and_failed_retained_runs_are_closed(domain_worker):
    worker, members = domain_worker
    saved = []
    worker.run(
        worker.register(
            lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members, retain_after_run=False))),
            kind="orch",
        )
    )
    assert saved[0].released and saved[0].freed

    def failing(orch, _args, _cfg):
        saved.append(orch.get_or_allocate_domain(**_request(members)))
        raise LookupError("orchestration failed")

    with pytest.raises(LookupError, match="orchestration failed"):
        worker.run(worker.register(failing, kind="orch"))
    assert saved[1].released and saved[1].freed
    assert worker.live_domains == {}


def test_legacy_entrypoints_share_reuse_and_release(domain_worker):
    worker, members = domain_worker

    def noop(_orch, _args, _cfg):
        pass

    task = worker.register(noop) if worker.level >= 4 else None

    def build(orch, _args, _cfg):
        request = _request(members)
        if worker.level == 3:
            with pytest.raises(RuntimeError, match="L4"):
                orch.allocate_global_domain(**request)
            request["workers"] = request.pop("members")
            domain = orch.allocate_domain(**request)
        else:
            assert task is not None
            orch.submit_next_level(task, TaskArgs(), worker=members[0][0])
            with pytest.raises(TypeError, match="L3"):
                orch.allocate_domain(**dict(request, workers=request["members"], members=None))
            domain = orch.allocate_global_domain(**request)
            orch.copy_to_global_domain(domain, 0, b"legacy", buffer="payload")
            assert orch.copy_from_domain(domain, 0, 6, buffer="payload") == b"legacy"
        assert orch.get_or_allocate_domain(**_request(members)) is domain
        with pytest.raises(ValueError, match="already live"):
            orch.allocate_domain(**_request(members))
        orch.release_domain(domain)

    worker.run(worker.register(build, kind="orch"))


@pytest.mark.parametrize("release_api", ["handle", "orchestrator"])
def test_retained_domain_release_after_run(domain_worker, release_api, monkeypatch):
    worker, members = domain_worker
    saved = []
    worker.run(
        worker.register(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))), kind="orch")
    )
    domain = saved[0]
    release_calls = []
    backend_name = "_release_domain_claimed" if worker.level == 3 else "_release_global_domain_claimed"
    backend = getattr(worker, backend_name)

    def release_backend(handle):
        release_calls.append(handle)
        backend(handle)

    monkeypatch.setattr(worker, backend_name, release_backend)
    orch = worker._orch
    assert orch is not None
    release = domain.release if release_api == "handle" else lambda: orch.release_domain(domain)
    release()
    assert domain.released and domain.freed and worker.live_domains == {}
    domain.release()
    orch.release_domain(domain)
    orch.release_global_domain(domain)
    assert release_calls == [domain]


@pytest.mark.parametrize("writing", [False, True], ids=["read", "write"])
def test_success_held_domain_copy_is_rejected_before_use(domain_worker, writing):
    worker, members = domain_worker
    domain = _retained(worker, members)
    orch = worker._orch
    assert orch is not None
    orch.copy_to_domain(domain, 0, b"original", buffer="payload")

    def fail_completion(error):
        assert error is None
        raise RuntimeError("outer completion failed")

    def copy(current, _args, _cfg):
        if writing:
            current.copy_to_global_domain(domain, 0, b"modified", buffer="payload")
        else:
            current.copy_from_global_domain(domain, 0, 8, buffer="payload")

    predecessor = worker.submit(worker.register(lambda *_: None, kind="orch"), completion_callback=fail_completion)
    try:
        with pytest.raises(RuntimeError, match="success-held callback"):
            worker.submit(worker.register(copy, kind="orch"), success_predecessor=predecessor)
    finally:
        with pytest.raises(RuntimeError, match="outer completion failed"):
            predecessor.result()

    assert not domain.released
    assert orch.copy_from_domain(domain, 0, 8, buffer="payload") == b"original"


def test_global_domain_copy_cannot_block_behind_an_unresolved_successor():
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    with _domain_worker(4) as (worker, members):
        domain = _retained(worker, members)
        noop = worker.register(lambda *_: None, kind="orch")
        first = worker.submit(noop)
        held = worker.submit(noop, success_predecessor=first)

        def write(orch, _args, _cfg):
            orch.copy_to_domain(domain, 0, b"data", buffer="payload")

        write_entry = worker.register(write, kind="orch")
        with ThreadPoolExecutor(max_workers=1) as executor:
            submitted = executor.submit(worker.submit, write_entry)
            try:
                with pytest.raises(RuntimeError, match="earlier success predecessor"):
                    submitted.result(timeout=10)
            finally:
                first.result()
        worker.run(write_entry)
        held.result()


def test_retained_domain_serial_access_and_run_registration(domain_worker):
    worker, members = domain_worker
    saved = []
    worker.run(
        worker.register(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))), kind="orch")
    )
    domain = saved[0]
    orch = worker._orch
    assert orch is not None
    assert orch.get_domain("tp") is domain
    assert domain.member(0).local_worker_id == 1
    assert domain.buffer_range("payload") == (0, 64)
    if worker.level == 3:
        assert domain.local_context(0) is domain[1]
    orch.copy_to_domain(domain, 0, b"serial", buffer="payload")
    assert orch.copy_from_domain(domain, 0, 6, buffer="payload") == b"serial"
    if worker.level >= 4:
        orch.copy_to_global_domain(domain, 0, b"legacy", buffer="payload")
        assert orch.copy_from_global_domain(domain, 0, 6, buffer="payload") == b"legacy"
    assert not domain.released and not domain.freed

    def lookup(orch, _args, _cfg):
        current = orch.get_domain("tp")
        assert current is domain
        assert current.buffer_range("payload") == (0, 64)
        resources = worker._building_run_resources
        assert resources is not None
        assert not resources.requires_ordered_cleanup
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table.get("tp") is current

    worker.run(worker.register(lookup, kind="orch"))
    with domain as current:
        assert current is domain
    assert domain.freed


def test_domain_request_spans_runs_and_copies(domain_worker):
    worker, members = domain_worker
    domain = _retained(worker, members)
    orch = worker._orch
    assert orch is not None
    with domain.request() as current:
        assert current is domain
        with pytest.raises(RuntimeError, match="nested"):
            with domain.request():
                pytest.fail("nested request was admitted")
        orch.copy_to_domain(domain, 0, b"request", buffer="payload")
        entry_point = worker.register(lambda current, _args, _cfg: current.get_domain(domain.ref), kind="orch")
        for _ in range(2):
            worker.run(entry_point)
        assert orch.copy_from_domain(domain, 0, 7, buffer="payload") == b"request"
    with pytest.raises(RuntimeError, match="requires domain.request"):
        orch.copy_to_domain(domain, 0, b"outside", buffer="payload")
    assert orch.get_domain(domain.ref) is domain
    with domain.request():
        assert orch.copy_from_domain(domain, 0, 7, buffer="payload") == b"request"
    domain.release()
    assert domain.freed


def test_domain_request_rejects_another_thread_and_cached_tensor_use(domain_worker):
    worker, members = domain_worker
    domain = _retained(worker, members)
    cached_args = _tensor_args(domain)
    refusals = []

    def competing_request():
        try:
            with domain.request():
                refusals.append("unexpected request admission")
        except RuntimeError as error:
            refusals.append(str(error))
        try:
            worker._use_domains_for_identities(set(cached_args.identities()))
        except RuntimeError as error:
            refusals.append(str(error))

    with domain.request():
        thread = threading.Thread(target=competing_request)
        thread.start()
        thread.join(10)
        assert not thread.is_alive()
        assert len(refusals) == 2
        assert all("another active request" in message for message in refusals)
    domain.release()


@pytest.fixture
def group_worker():
    # Logical worker IDs are deliberately different from their registered storage slots.
    chips = [WorkerSpec(2, worker_id=25, device_id=0), WorkerSpec(2, worker_id=7, device_id=1)]
    with Worker(WorkerSpec(3, children=chips), platform="a2a3sim", transport="mailbox") as worker:
        worker.init()
        yield worker, [25, 7]


@pytest.mark.parametrize("denied", [0, 1], ids=["denied-first", "denied-last"])
@pytest.mark.parametrize("caught", [True, False], ids=["caught", "propagated"])
def test_rejected_group_preserves_domain_uses(group_worker, domain_group_callable, denied, caught):
    worker, members = group_worker
    reader = worker.register(domain_group_callable(ArgDirection.IN))
    domains = []

    def allocate(orch, _args, _cfg):
        for name, ranks in (("first", members), ("second", members[::-1])):
            domains.append(orch.allocate_domain(**_request(ranks, name=name)))

    worker.run(worker.register(allocate, kind="orch"))
    cached = [_tensor_args(domain) for domain in domains]

    def submit(orch, _args, _cfg):
        orch.submit_next_level_group(reader, cached, workers=members)

    def catch_rejection(orch, args, cfg):
        resources = worker._building_run_resources
        with pytest.raises(RuntimeError, match="requires domain.request"):
            submit(orch, args, cfg)
        assert not resources.live_domains and not resources.touched_identities
        allowed = 1 - denied
        orch.submit_next_level_group(reader, [cached[allowed]], workers=[members[allowed]])
        with pytest.raises(RuntimeError, match="requires domain.request"):
            submit(orch, args, cfg)
        domain = domains[allowed]
        assert resources.live_domains == {domain.name: domain}
        assert resources.touched_identities == set(cached[allowed].identities())

    submit_entry = worker.register(submit, kind="orch")
    with domains[denied].request():
        worker.run(submit_entry)
    if caught:
        worker.run(worker.register(catch_rejection, kind="orch"))
    else:
        with pytest.raises(RuntimeError, match="requires domain.request"):
            worker.run(submit_entry)
    with domains[denied].request():
        worker.run(submit_entry)


@pytest.fixture
def local_tmr_worker(monkeypatch):
    # Exercise the onboard parent and child ownership protocol with ordinary Host inputs.
    monkeypatch.setattr(worker_mod, "_L3_HOST_MAP_PLATFORMS", (*worker_mod._L3_HOST_MAP_PLATFORMS, "a2a3sim"))
    with _domain_worker(3) as state:
        yield state


@pytest.mark.parametrize("mode", ["single", "explicit", "spmd"])
def test_rejected_domain_releases_new_host_input(local_tmr_worker, domain_group_callable, mode):
    worker, members = local_tmr_worker
    reader = worker.register(domain_group_callable(ArgDirection.IN))
    guarded = worker.register(domain_group_callable(ArgDirection.IN, ArgDirection.SCALAR))
    domain = _retained(worker, members)
    with domain.request():
        pass

    fresh, prior = worker.create_buffer(64), worker.create_buffer(64)
    tensors = [buffer.tensor([8], DataType.UINT8) for buffer in (fresh, prior)]
    accepted = TaskArgs()
    accepted.add_tensor(tensors[1])
    if mode == "spmd":
        denied = task_interface_mod.SpmdTaskArgs()
        denied.add_tensor(tensors)
        denied.add_domain_context(domain)
    else:
        denied = [TaskArgs(), TaskArgs()]
        for rank, tensor in enumerate(tensors):
            denied[rank].add_tensor(tensor)
            denied[rank].add_domain_context(domain, rank)

    def submit(orch, _args, _cfg):
        orch.submit_next_level(reader, accepted, worker=members[1])
        with (
            patch.object(orch, "_o", wraps=orch._o) as native,
            pytest.raises(RuntimeError, match="requires domain.request"),
        ):
            if mode == "single":
                orch.submit_next_level(guarded, denied[0], worker=members[0])
            else:
                orch.submit_next_level_group(guarded, denied, workers=members)
        native.submit_next_level.assert_not_called()
        native.submit_next_level_group.assert_not_called()
        assert fresh._mapping_registration is None

    run = worker.submit(worker.register(submit, kind="orch"))
    try:
        with pytest.raises(RuntimeError, match="in-flight run"):
            worker.release_buffer(prior)
        worker.release_buffer(fresh)
        assert fresh.closed
    finally:
        run.wait()
        worker.release_buffer(prior)


@pytest.mark.parametrize("body_error", (False, True, "interrupted_wait"))
def test_domain_request_exit_keeps_ownership_until_related_run_wait(domain_worker, body_error):
    worker, members = domain_worker
    domain = _retained(worker, members)
    waiting, finish = threading.Event(), threading.Event()
    results = []

    class PendingRun:
        _resources = worker_mod._RunResources(request_domains={domain})
        interrupted = False

        def wait(self):
            if body_error == "interrupted_wait" and not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            waiting.set()
            assert finish.wait(10)
            with worker._hierarchical_start_cv:
                worker._accepted_run_handles.remove(self)

    pending = PendingRun()

    def request():
        try:
            with domain.request():
                with worker._hierarchical_start_cv:
                    worker._accepted_run_handles.add(pending)
                if body_error is True:
                    raise LookupError("request body failed")
        except BaseException as error:
            results.append(error)

    thread = threading.Thread(target=request)
    thread.start()
    try:
        assert waiting.wait(10)
        with pytest.raises(RuntimeError, match="another active request"):
            with domain.request():
                pytest.fail("successor admitted before request's Run completed")
    finally:
        finish.set()
        thread.join(10)
    assert not thread.is_alive()
    assert len(results) == int(bool(body_error))
    if body_error == "interrupted_wait":
        assert isinstance(results[0], KeyboardInterrupt)
        assert pending not in worker._accepted_run_handles
        with pytest.raises(RuntimeError, match="request cleanup is unconfirmed"):
            with domain.request():
                pytest.fail("interrupted request was reused")
        return
    if body_error is True:
        assert isinstance(results[0], LookupError)
    with domain.request():
        pass
    domain.release()


def test_accepted_callback_can_release_while_close_drains(domain_worker):
    worker, members = domain_worker
    saved = []
    request = _request(members, buffers=[CommBufferSpec(name, "uint8", 4, 64) for name in ("payload", "tail")])

    def allocate(orch, _args, _cfg):
        domain = orch.allocate_domain(**request)
        orch.copy_to_domain(domain, 0, b"abcdefgh", offset=60)
        saved.append(domain)

    worker.run(worker.register(allocate, kind="orch"))
    entered, resume = threading.Event(), threading.Event()
    errors = []

    def build(orch, _args, _cfg):
        entered.set()
        assert resume.wait(10)
        domain = orch.get_or_allocate_domain(**request)
        assert orch.get_domain("tp") is domain
        assert domain.member(0).local_worker_id == 1
        with pytest.raises(RuntimeError, match="READY"):
            with worker._operation_lease("fresh operation"):
                pass
        orch.copy_to_domain(domain, 0, b"copy", offset=62)
        assert orch.copy_from_domain(domain, 0, 8, offset=60) == b"abcopygh"
        domain.release()
        assert domain.released and not domain.freed

    def run():
        try:
            worker.run(worker.register(build, kind="orch"))
        except BaseException as exc:
            errors.append(exc)

    def resume_after_close_claim():
        try:
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(
                    lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
                )
            with pytest.raises(RuntimeError, match="READY"):
                worker.create_buffer(1)
            assert worker._orch is not None
            with _callback_run(0, object()), pytest.raises(RuntimeError, match="callback"):
                worker._orch.get_or_allocate_domain(**request)
        except BaseException as exc:
            errors.append(exc)
        finally:
            resume.set()

    runner = threading.Thread(target=run)
    observer = threading.Thread(target=resume_after_close_claim)
    runner.start()
    assert entered.wait(10)
    observer.start()
    try:
        # Native teardown belongs to the init-owner thread; close waits for the accepted callback.
        worker.close()
    finally:
        resume.set()
        runner.join(10)
        observer.join(10)
    assert not runner.is_alive() and not observer.is_alive()
    assert not errors
    assert saved[0].freed


def test_reuse_after_submission_has_no_device_control(domain_worker):
    from simpler.orchestrator import _admit_task_submission  # noqa: PLC0415

    worker, members = domain_worker

    def build(orch, _args, _cfg):
        domain = orch.allocate_domain(**_request(members))
        count = worker._next_alloc_id
        _admit_task_submission(worker)
        assert orch.get_or_allocate_domain(**_request(members)) is domain
        assert worker._next_alloc_id == count
        with pytest.raises(ValueError, match="configuration differs"):
            orch.get_or_allocate_domain(**_request(members, window_size=8192))
        if worker.level == 3:
            with pytest.raises(RuntimeError, match="direct device control"):
                orch.allocate_domain(**_request(members, name="new"))

    worker.run(worker.register(build, kind="orch"))


@pytest.mark.parametrize("use", ["cached", "release_inside", "failed", "copy_to", "copy_from"])
def test_cached_domain_use_enrolls_current_run(domain_worker, use):
    worker, members = domain_worker
    if use.startswith("copy") and worker.level != 3:
        pytest.skip("ordinary copy is an L3 API")
    domain = _retained(worker, members)
    args = _tensor_args(domain)
    host = worker.create_buffer(8) if use.startswith("copy") else None

    def consume(orch, _args, _cfg):
        if host is None:
            worker._record_submission_uses([args])
        elif use == "copy_to":
            orch.copy_to(domain.member(0).buffers["payload"], host, nbytes=8)
        else:
            orch.copy_from(host, domain.member(0).buffers["payload"], nbytes=8)
        if use in ("failed", "copy_to", "copy_from"):
            raise LookupError("consumer failed")
        if use == "release_inside":
            domain.release()
            assert domain.released and not domain.freed
            assert worker._building_run_resources.requires_ordered_cleanup

    consume_entry = worker.register(consume, kind="orch")
    if use in ("failed", "copy_to", "copy_from"):
        with pytest.raises(LookupError, match="consumer failed"):
            worker.submit(consume_entry)
        assert domain.released and domain.freed and worker.live_domains == {}
    else:
        run = worker.submit(consume_entry)
        table = run._resources.live_domains if worker.level == 3 else run._resources.live_global_domains
        assert run._resources.requires_ordered_cleanup is (use == "release_inside")
        if use == "release_inside":
            pending = (
                run._resources.pending_release_domains
                if worker.level == 3
                else run._resources.pending_release_global_domains
            )
            assert domain in pending and "tp" not in table
        else:
            assert table.get("tp") is domain
        domain.release()
        assert domain.released and not domain.freed
        run.wait()
        assert domain.freed


def test_release_admission_and_worker_ownership(domain_worker):
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415

    worker, members = domain_worker
    domain = _retained(worker, members)
    other = Worker(level=4, num_sub_workers=0)
    with pytest.raises(ValueError, match="creating Worker"):
        Orchestrator(worker._orch._o, other).release_domain(domain)
    scope = domain._release_scope

    def interrupt(_domain):
        raise KeyboardInterrupt("not admitted")

    domain._release_scope = interrupt
    with pytest.raises(KeyboardInterrupt, match="not admitted"):
        domain.release()
    assert not domain.released and not domain.freed
    domain._release_scope = scope
    domain.release()
    domain.release()
    assert domain.freed


@pytest.mark.parametrize("retained", [False, True])
def test_interrupted_pending_publication_preserves_owner(domain_worker, retained):
    worker, members = domain_worker
    saved = [_retained(worker, members)] if retained else []

    class InterruptedQueue(list):
        def append(self, _handle):
            raise KeyboardInterrupt("pending publication")

    def build(orch, _args, _cfg):
        domain = saved[0] if retained else orch.allocate_domain(**_request(members))
        if not retained:
            saved.append(domain)
        resources = worker._building_run_resources
        queue = "pending_release_domains" if worker.level == 3 else "pending_release_global_domains"
        setattr(resources, queue, InterruptedQueue())
        with pytest.raises(KeyboardInterrupt, match="pending publication"):
            domain.release()
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table.get("tp") is domain and resources.requires_ordered_cleanup
        assert domain.released and not domain.freed

    worker.run(worker.register(build, kind="orch"))
    assert saved[0].freed


@pytest.fixture(params=[3, 4])
def worker_with_domain_teardown_checks(request, monkeypatch):
    if request.param == 3:
        with _domain_worker(3) as state:
            yield state
        return

    peers = {}
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb") as writer, ExitStack() as mappings:
        with _domain_worker(4) as (worker, members):
            writer.close()
            commit = worker._commit_global_domain_buffers

            def attach_peer_windows(command, involved_nodes):
                for descriptor in command.descriptors:
                    name = descriptor.handle.decode("ascii")
                    peer = SharedMemoryAttachment.from_name(name)
                    mappings.callback(peer.close)
                    peers[name] = peer
                return commit(command, involved_nodes)

            monkeypatch.setattr(worker, "_commit_global_domain_buffers", attach_peer_windows)
            yield worker, members

        # The L3 can exit before its L2 children. Every fork inherits the write end.
        poller = select.poll()
        poller.register(reader, select.POLLHUP)
        assert poller.poll(10000), "chip descendants still hold the exit pipe"
        assert reader.read(1) == b""
        assert len(peers) == len(members)
        for name, peer in peers.items():
            with pytest.raises(FileNotFoundError):
                SharedMemoryAttachment.from_name(name).close()
            buf = peer.buf
            assert buf is not None
            buf[:4] = b"live"
            assert bytes(buf[:4]) == b"live"


@pytest.mark.parametrize("path", ["explicit", "automatic", "external", "failed_consumer", "close"])
@pytest.mark.parametrize("outcome", ["unknown", "completed"])
def test_failed_release_keeps_debt_without_blocking_tree_teardown(
    worker_with_domain_teardown_checks, monkeypatch, path, outcome
):
    worker, members = worker_with_domain_teardown_checks
    saved, calls, cached = [], [], []
    backend = "_release_domain_claimed" if worker.level == 3 else "_release_global_domain_claimed"
    original = getattr(worker, backend)
    mailboxes = tuple(shm.name for shm in (*worker._chip_shms, *worker._next_level_shms))

    def build(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request(members, retain_after_run=path != "automatic")))
        cached.append(_tensor_args(saved[0]))
        if path == "explicit":
            saved[0].release()

    def fail_consumer(orch, _args, _cfg):
        orch.get_domain("tp")
        raise RuntimeError("consumer failed")

    def release(domain):
        calls.append(domain)
        if outcome == "completed":
            original(domain)
        raise RuntimeError("backend release failed")

    try:
        build_entry = worker.register(build, kind="orch")
        if path in ("external", "failed_consumer", "close"):
            worker.run(build_entry)
        with monkeypatch.context() as patch:
            patch.setattr(worker, backend, release)
            with pytest.raises(
                RuntimeError, match="unconfirmed" if path == "close" else "consumer failed|release failed"
            ):
                if path == "external":
                    saved[0].release()
                elif path == "failed_consumer":
                    worker.run(worker.register(fail_consumer, kind="orch"))
                elif path == "close":
                    worker.close()
                else:
                    worker.run(build_entry)
            if path == "close":
                assert worker._worker is None and not worker._chip_pids and not worker._next_level_pids
        domain = saved[0]
        assert domain.released and not domain.freed
        target = members[0] if worker.level == 3 else members[0][0]
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, cached[0], target)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="unconfirmed"):
                worker.close()
            assert not domain.freed and not worker._cleanup_journal.empty
            assert worker._worker is None and not worker._chip_pids and not worker._next_level_pids
            for name in mailboxes:
                with pytest.raises(FileNotFoundError):
                    worker_mod.SharedMemory(name=name)
        assert calls == [domain]
    finally:
        if saved and not saved[0].freed and not worker._cleanup_journal.empty:
            _close_with_domain_debt(worker)


@pytest.mark.parametrize("pending", [False, True])
def test_interrupted_free_entry_remains_close_owned(worker_with_domain_teardown_checks, monkeypatch, pending):
    worker, members = worker_with_domain_teardown_checks
    saved = []

    def build(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request(members)))
        if pending:
            saved[0].release()

    def interrupt(_handle):
        raise RuntimeError("before free entry")

    boundary = "_free_domain_after_fence" if worker.level == 3 else "_free_global_domain_after_fence"
    try:
        build_entry = worker.register(build, kind="orch")
        if not pending:
            worker.run(build_entry)
            boundary = "_release_domain_now" if worker.level == 3 else "_release_global_domain_now"
        with monkeypatch.context() as patch:
            patch.setattr(worker, boundary, interrupt)
            with pytest.raises(RuntimeError, match="before free entry"):
                worker.run(build_entry) if pending else saved[0].release()
        assert saved[0].released and not saved[0].freed
        assert not worker._cleanup_journal.empty
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert not saved[0].freed and worker._worker is None
    finally:
        if saved and not saved[0].freed and not worker._cleanup_journal.empty:
            _close_with_domain_debt(worker)


@pytest.mark.parametrize("domain_worker", [4], indirect=True)
def test_confirmed_global_free_retires_interrupted_publication(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    original, calls = worker._release_global_domain_now, []

    def interrupt(handle):
        original(handle)
        calls.append(handle)
        raise KeyboardInterrupt("freed publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_release_global_domain_now", interrupt)
        with pytest.raises(KeyboardInterrupt, match="publication"):
            domain.release()
    assert not domain.freed and worker._global_domain_free_results[domain.domain_id] is None
    worker.close()
    assert domain.freed and calls == [domain] and worker._cleanup_journal.empty
    worker._defer_domain_retirement(domain)
    assert worker._cleanup_journal.drive_kinds({"domain-retirement"}) is None
    assert worker._cleanup_journal.empty


@pytest.mark.parametrize("conflict", [False, True])
def test_concurrent_creation_is_serialized(domain_worker, conflict):
    worker, members = domain_worker
    next_id = worker._next_alloc_id
    entered, resume, second_entered = threading.Event(), threading.Event(), threading.Event()
    saved = []

    def first(orch, _args, _cfg):
        entered.set()
        assert resume.wait(5)
        saved.append(orch.get_or_allocate_domain(**_request(members)))

    def second(orch, _args, _cfg):
        second_entered.set()
        with pytest.raises(ValueError, match="window_size") if conflict else nullcontext():
            saved.append(orch.get_or_allocate_domain(**_request(members, window_size=8192 if conflict else 4096)))

    with _race(
        lambda: worker.run(worker.register(first, kind="orch")),
        lambda: worker.run(worker.register(second, kind="orch")),
        entered,
        resume,
    ):
        assert not second_entered.wait(0.05)
    assert worker._next_alloc_id == next_id + 1
    assert len(saved) == (1 if conflict else 2)
    assert all(domain is saved[0] for domain in saved)


@pytest.mark.parametrize("operation", ["cached", "staging"])
def test_release_waits_for_use_publication_and_staging(domain_worker, monkeypatch, operation):
    worker, members = domain_worker
    domain = _retained(worker, members)
    args = _tensor_args(domain)
    entered, resume, released = threading.Event(), threading.Event(), threading.Event()

    def pause():
        entered.set()
        assert resume.wait(5)
        assert not domain.released and not domain.freed

    def consume(_orch, _args, _cfg):
        worker._record_submission_uses([args])
        pause()

    def release():
        domain.release()
        released.set()

    original = worker._orch._copy_domain_locked

    def copy(*args, **kwargs):
        pause()
        return original(*args, **kwargs)

    if operation == "staging":
        monkeypatch.setattr(worker._orch, "_copy_domain_locked", copy)

    def action():
        if operation == "cached":
            worker.run(worker.register(consume, kind="orch"))
        else:
            worker._orch.copy_to_domain(domain, 0, b"safe")

    with _race(action, release, entered, resume):
        assert not released.wait(0.05)
    assert released.is_set() and domain.freed


def test_domain_lookup_lease_drains_before_close(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    entered, resume = threading.Event(), threading.Event()
    original, found = worker._domain_serialization, []

    @contextmanager
    def pause():
        entered.set()
        assert resume.wait(5)
        with original():
            yield

    def observe_close():
        with worker._hierarchical_start_cv:
            assert worker._hierarchical_start_cv.wait_for(
                lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=5
            )
        assert found == []
        with pytest.raises(RuntimeError, match="READY"):
            worker._get_domain(domain.ref)
        resume.set()

    monkeypatch.setattr(worker, "_domain_serialization", pause)
    with _race(lambda: found.append(worker._get_domain(domain.ref)), observe_close, entered, resume):
        worker.close()
    assert found == [domain] and domain.freed


@pytest.mark.parametrize("level", [3, 4])
def test_close_only_scans_owned_comm_directories(monkeypatch, tmp_path, level):
    comm_root = tmp_path / "comm"
    comm_root.mkdir()
    scanned = tmp_path / "shared-directory-scan"
    unrelated = comm_root / "unrelated.txt"
    unrelated.write_text("other user's temporary file")
    other_worker = comm_root / "other-worker"
    other_worker.mkdir()
    other_marker = other_worker / "marker.ready"
    other_marker.touch()
    listdir, scandir = os.listdir, os.scandir

    def check_scan(path):
        if path in (comm_root, str(comm_root)):
            scanned.write_text(f"pid={os.getpid()}")
            raise AssertionError("shared communication directory must not be enumerated")

    def scoped_listdir(path="."):
        check_scan(path)
        return listdir(path)

    def scoped_scandir(path="."):
        check_scan(path)
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(worker_mod, "_COMM_ROOTINFO_DIR", str(comm_root))
        patch.setattr(os, "listdir", scoped_listdir)
        patch.setattr(os, "scandir", scoped_scandir)
        with _domain_worker(level) as (worker, members):
            domain = _retained(worker, members)

    assert not scanned.exists(), "a parent or child scanned the shared communication directory"
    assert domain.freed
    assert unrelated.read_text() == "other user's temporary file" and other_marker.is_file()
    assert set(comm_root.iterdir()) == {unrelated, other_worker}


@pytest.mark.parametrize("action", ["release", "lookup"])
@pytest.mark.parametrize("waiter", [False, True])
@pytest.mark.timeout(10)
def test_predecessor_destructor_can_access_domain(domain_worker, monkeypatch, action, waiter):
    worker, members = domain_worker
    saved, results = [], []

    def allocate(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request(members)))

    class DomainArgs(TaskArgs):
        def __del__(self):
            try:
                if action == "release":
                    saved[0].release()
                else:
                    assert worker.live_domains["tp"] is saved[0]
                results.append("done")
            except BaseException as exc:
                results.append(exc)

    first = worker.submit(worker.register(allocate, kind="orch"), DomainArgs())
    entered, resume = threading.Event(), threading.Event()

    def pause(phase):
        if phase == "after_election":
            entered.set()
            assert resume.wait(5)

    handoff = first._wait_for_handoff

    def resume_waiter():
        resume.set()
        handoff()

    noop = worker.register(lambda *_: None, kind="orch")
    if waiter:
        first._wait_boundary_hook = pause
        monkeypatch.setattr(first, "_wait_for_handoff", resume_waiter)
        with _race(first.wait, lambda: worker.submit(noop).wait(), entered, resume):
            pass
    else:
        worker.submit(noop).wait()
    first.wait()
    assert results == ["done"] and saved[0].freed == (action == "release")


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "identity",
        "generation",
        "extent",
        "access",
        "path",
        "backend",
        "target",
        "stale",
        "dispatcher",
        "local_dispatcher",
    ],
)
def test_logical_buffer_registration_and_automatic_sidecar(mutation):
    from simpler.buffer import BackendKind, CanonicalIdentity  # noqa: PLC0415
    from simpler.task_interface import (  # noqa: PLC0415
        RemoteAddressSpace,
        RemoteBufferHandle,
        RemoteTensorRef,
        TensorArgType,
        _remote_sidecar_for,
    )

    worker = Worker(level=4, num_sub_workers=0)
    actual = wrap_vmm_window(4096, 64, b"node-own", 7, "L3")
    reference = buffer_reference(actual, owner_worker_id=3, remote_ref=(41, 2))
    assert reference.identity == actual.identity and reference.nbytes == actual.nbytes
    assert reference.backend_kind == BackendKind.REMOTE_SIDECAR and reference.access == actual.access
    assert reference.base == 0 and reference.body == b"" and reference.owner_worker_path_id == 0
    assert reference.address_space == actual.address_space and replace(reference)._remote_ref == (41, 2)
    changes = {
        "identity": {"identity": CanonicalIdentity(b"forged!!", 7, 1)},
        "generation": {"identity": CanonicalIdentity(b"node-own", 7, 2)},
        "extent": {"nbytes": 65},
        "access": {"access": AccessMode.READ},
        "path": {"owner_worker_path_id": 1},
        "backend": {"backend_kind": BackendKind.VMM_WINDOW, "body": (4096).to_bytes(8, "little")},
    }
    if mutation == "local_dispatcher":
        reference = replace(reference, _remote_ref=None)
    with worker._child_prov_lock:
        worker._record_device_alloc(reference, domain_allocation_id=7)
    ordinary = RemoteBufferHandle._from_remote_allocation(
        worker_id=3,
        buffer_id=90,
        generation=5,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=64,
        remote_addr=8192,
        rkey_or_token=0,
    )
    args = TaskArgs()
    args.add_tensor(
        replace(reference, **changes.get(mutation, {})).tensor([4], DataType.UINT8, byte_offset=4),
        TensorArgType.INPUT if mutation == "access" else TensorArgType.INOUT,
    )
    args.add_tensor(RemoteTensorRef(ordinary, offset=8, shape=(4,), dtype=DataType.UINT8))
    args.add_scalar(19)
    sidecar = _remote_sidecar_for(args)
    assert sidecar is not None
    if mutation == "stale":
        worker._drop_domain_allocs(7)
    try:
        with worker._child_prov_lock:
            with (
                pytest.raises(ValueError, match="stale|registration|registered|dispatcher")
                if mutation
                else nullcontext()
            ):
                prepared = worker._prepare_buffer_references(
                    args, None if mutation == "dispatcher" else sidecar, 4 if mutation == "target" else 3
                )
                worker._child_prov_check_dispatch_locked(args, 3, api="test")
            if mutation is None:
                assert prepared is not None
                assert worker._prepare_buffer_references(args, sidecar, 3) == prepared
                assert _remote_sidecar_for(args) == sidecar and sidecar.tensors[0] is None
                assert args.tensor(0).buffer == reference.to_descriptor() and args.tensor(0).byte_offset == 4
                assert args.scalar(0) == 19 and args.tag(0) == TensorArgType.INOUT
                ordinary_sidecar = prepared.tensors[1]
                assert ordinary_sidecar is not None and ordinary_sidecar.handle is ordinary
                generated = prepared.tensors[0]
                assert generated is not None and generated.handle is None
                assert (generated.desc.buffer_id, generated.desc.generation, generated.desc.offset) == (41, 2, 4)
                reference._remote_ref = (999, 999)
                assert worker._prepare_buffer_references(args, sidecar, 3) == prepared
                read = replace(reference, access=AccessMode.READ)
                for tag in (TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT):
                    with pytest.raises(ValueError, match="access"):
                        TaskArgs().add_tensor(read.tensor([4], DataType.UINT8), tag)
                worker._record_device_alloc(read, domain_allocation_id=7)
                read_args = TaskArgs()
                read_args.add_tensor(read.tensor([4], DataType.UINT8), TensorArgType.INPUT)
                read_prepared = worker._prepare_buffer_references(read_args, replace(sidecar, tensors=(None,)), 3)
                assert read_prepared is not None
                read_sidecar = read_prepared.tensors[0]
                assert read_sidecar is not None and read_sidecar.present
    finally:
        worker.close()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("host_nbytes", [16, 32])
def test_domain_and_host_descriptors_cannot_alias_identity(reverse, separate, host_nbytes):
    from simpler.buffer import ImportContext, ImportRegistry, wrap_fork_inherited  # noqa: PLC0415
    from simpler.comm_endpoints import DEVICE_AICPU  # noqa: PLC0415
    from simpler.task_interface import _materialize_chip_task_args  # noqa: PLC0415

    domain = wrap_vmm_window(4096, 32, b"creator1", 1)
    host = wrap_fork_inherited(8192, host_nbytes, b"creator1", 1)
    ordered = (host, domain) if reverse else (domain, host)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=b"creator1"))

    def materialize(buffers):
        args = TaskArgs()
        for buffer in buffers:
            args.add_tensor(buffer.tensor([8], DataType.UINT8))
        return _materialize_chip_task_args(args, registry)

    try:
        if separate:
            assert materialize(ordered[:1]).tensor(0).data == (8192 if reverse else 4096)
        with pytest.raises(ValueError, match="different descriptor"):
            materialize(ordered[1:] if separate else ordered)
        assert materialize(ordered[:1]).tensor(0).data == (8192 if reverse else 4096)
    finally:
        registry.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_registered_views_resolve_and_revalidate_after_revocation(domain_worker):
    from simpler.buffer import ImportContext, ImportRegistry  # noqa: PLC0415
    from simpler.comm_endpoints import DEVICE_AICPU  # noqa: PLC0415
    from simpler.task_interface import _materialize_chip_task_args  # noqa: PLC0415

    worker, members = domain_worker
    domain = _retained(worker, members)
    actual = domain.local_context(0).buffers["payload"]
    logical = buffer_reference(actual)
    registry = ImportRegistry(
        ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=worker._owner_instance_id)
    )
    try:
        backing = worker._reexport(logical.to_descriptor())
        args = TaskArgs()
        for offset in (4, 12):
            args.add_tensor(backing.tensor([2], DataType.FLOAT32, byte_offset=offset))
        native = _materialize_chip_task_args(args, registry)
        assert (native.tensor(0).data, native.tensor(1).data) == (actual.base + 4, actual.base + 12)
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity == actual.identity
        with worker._child_prov_lock, pytest.raises(ValueError, match="wrong worker|stale"):
            worker._child_prov_check_dispatch_locked(args, 0, api="test")
        with pytest.raises(ValueError, match="registered backing"):
            worker._reexport(replace(logical, nbytes=logical.nbytes + 1).to_descriptor())
        domain.release()
        with pytest.raises(ValueError, match="stale"):
            worker._reexport(logical.to_descriptor())
    finally:
        registry.close()


@pytest.mark.parametrize("engines", [(), ("sdma",), ("rdma",)])
def test_checked_device_context_rejects_missing_urma(domain_worker, engines):
    worker, members = domain_worker

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        if worker.level != 3:
            with pytest.raises(KeyError):
                handle.device_context(0, workspace_engines=("urma",))
            return
        handle._config = replace(handle._config, workspace_engines=engines)
        with pytest.raises(ValueError, match="urma.*not initialized"):
            handle.device_context(handle.workers[0], workspace_engines=("urma",))

    worker.run(worker.register(build, kind="orch"))


@pytest.mark.parametrize("spmd", [False, True], ids=["explicit", "spmd"])
def test_group_context_use_waits_for_the_last_target(group_worker, domain_group_callable, spmd):
    worker, members = group_worker
    domain = _retained(worker, members)
    reader = worker.register(domain_group_callable(ArgDirection.IN, ArgDirection.SCALAR))
    context_only = worker.register(domain_group_callable(ArgDirection.SCALAR))
    # Both operands belong to the first worker. The context ranks themselves are valid.
    if spmd:
        invalid = task_interface_mod.SpmdTaskArgs()
        tensor = domain.member(0).buffers["payload"].tensor([8], DataType.UINT8)
        invalid.add_tensor([tensor, tensor])
        invalid.add_domain_context(domain)
        valid = task_interface_mod.SpmdTaskArgs()
        valid.add_domain_context(domain)
    else:
        invalid = [_tensor_args(domain), _tensor_args(domain)]
        valid = [TaskArgs(), TaskArgs()]
        for rank in range(2):
            invalid[rank].add_domain_context(domain, rank)
            valid[rank].add_domain_context(domain, rank)

    def reject(orch, _args, _cfg):
        orch.submit_next_level_group(reader, invalid, workers=members)

    def catch(orch, args, cfg):
        with pytest.raises(ValueError, match="logical rank 1|wrong worker"):
            reject(orch, args, cfg)
        assert not worker._building_run_resources.live_domains
        assert not worker._building_run_resources.touched_identities

    worker.run(worker.register(catch, kind="orch"))
    reject_entry = worker.register(reject, kind="orch")
    with pytest.raises(ValueError, match="logical rank 1|wrong worker"):
        worker.run(reject_entry)
    assert not domain.released

    def reuse(orch, _args, _cfg):
        orch.submit_next_level_group(context_only, valid, workers=members)
        assert worker._building_run_resources.live_domains == {domain.name: domain}

    worker.run(worker.register(reuse, kind="orch"))


def test_checked_device_context_validates_live_domain_and_scalar_use(domain_worker):
    worker, members = domain_worker
    if worker.level != 3:
        return
    saved = []

    def allocate(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        handle._config = replace(handle._config, workspace_engines=("urma",))
        saved.append(handle)
        target = handle.workers[0]
        assert handle.device_context(target, workspace_engines=("urma",)) == handle[target].device_ctx
        with pytest.raises(KeyError):
            handle.device_context(999, workspace_engines=("urma",))
        with pytest.raises(ValueError, match="distinct names"):
            handle.device_context(target, workspace_engines=("unknown",))

    worker.run(worker.register(allocate, kind="orch"))
    handle = saved[0]
    cached_args = TaskArgs()
    cached_args.add_scalar(17)
    cached_args.add_domain_context(handle, 0)

    def reuse(_orch, _args, _cfg):
        handle.device_context(handle.workers[0], workspace_engines=("urma",))
        sidecar = worker_mod._remote_sidecar_for(cached_args)
        pending = []
        bound, remaining = worker._bind_domain_contexts(cached_args, sidecar, handle.workers[0], pending)
        assert pending == [handle]
        assert remaining is None and bound.scalar(0) == 17
        assert bound.scalar(1) == handle.local_context(0).device_ctx
        assert cached_args.scalar(1) == 0
        with pytest.raises(ValueError, match="target chip"):
            worker._bind_domain_contexts(cached_args, sidecar, handle.workers[1], [])
        resources = worker._building_run_resources
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table[handle.name] is handle

    worker.run(worker.register(reuse, kind="orch"))
    handle.release()
    with pytest.raises(ValueError, match="stale or foreign"):
        worker._bind_domain_contexts(cached_args, worker_mod._remote_sidecar_for(cached_args), handle.workers[0], [])
    with pytest.raises(RuntimeError, match="released"):
        handle.device_context(handle.workers[0], workspace_engines=("urma",))


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize(("retained", "engines"), [(False, ()), (True, ()), (True, ("urma",))])
def test_native_host_retention_control(domain_worker, native_host_memory, monkeypatch, retained, engines):
    worker, members = domain_worker
    monkeypatch.setitem(worker._config, "platform", "a5")
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    owners = {}
    observed = []

    def allocate(_comm, _allocation_id, _ranks, rank, size, _commit, *, host_shm_name, retain_after_run=False, **_kw):
        owners[rank] = native_host_memory(name=host_shm_name, size=size)
        observed.append(retain_after_run)
        base = 0x100000 * (rank + 1)
        return base + size, base, size

    chip = SimpleNamespace(comm_alloc_domain_windows=allocate, comm_query_domain_fabric_handle=lambda *_: b"")

    def dispatch(*, workers, request_shms, reply_shms, op, allocation_id):
        if op == "release":
            for owner in owners.values():
                owner.close()
                owner.unlink()
            owners.clear()
            return
        for target in workers:
            with memoryview(bytearray(worker_mod.mailbox_size(1))) as mailbox:
                struct.pack_into(
                    "<32s32s",
                    mailbox,
                    worker_mod._OFF_ARGS,
                    request_shms[target].name.encode("ascii"),
                    reply_shms[target].name.encode("ascii"),
                )
                worker_mod._handle_ctrl_alloc_domain(chip, mailbox, base_comm_handle=1)

    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
    request = _request(
        sorted(members), retain_after_run=retained, memory_source=AddressSpace.HOST, workspace_engines=engines
    )
    worker.run(worker.register(lambda orch, *_: orch.allocate_domain(**request), kind="orch"))
    if retained:
        worker.live_domains[request["name"]].release()
    assert observed == [retained and not engines] * len(members)
    assert not owners


@pytest.mark.parametrize(
    ("domain_worker", "platform", "engines"),
    [(3, "a5", ()), (3, "a2a3", ()), (3, "a2a3", ("sdma",)), ("external-l3", "a2a3", ())],
    indirect=["domain_worker"],
)
@pytest.mark.parametrize("fail_second_import", [False, True])
def test_host_domain_wire_cpu_import_retention_and_rollback(
    domain_worker, monkeypatch, fail_second_import, native_host_memory, platform, engines
):
    worker, _members = domain_worker
    # Exercise real parent transactions with a host-only stand-in for the native child allocator.
    monkeypatch.setitem(worker._config, "platform", platform)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    owners = {}
    captured = []
    imports = []

    def dispatch(*, workers, request_shms, reply_shms, op, allocation_id):
        if op == "release":
            for owner in owners.values():
                owner.close()
                owner.unlink()
            owners.clear()
            return
        captured.append(worker._live_domains["host"])
        for chip in workers:
            request = request_shms[chip].buf
            identity, count, rank, size, buffer_count = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request)
            assert identity == allocation_id and rank == chip and count == 2
            mask = struct.unpack_from("<I", request, worker_mod._DOMAIN_WORKSPACE_MASK_OFFSET)[0]
            assert mask == (1 if engines else 0)
            tail = worker_mod._DOMAIN_REQ_HEADER.size + buffer_count * 8 + count * 4
            name = worker_mod._read_shm_name(request, tail)
            owners[chip] = native_host_memory(name=name, size=size)
            base = 0x100000 * (chip + 1)
            response = reply_shms[chip].buf
            worker_mod._DOMAIN_REPLY_HEADER.pack_into(response, 0, 1, base + size, base, size, buffer_count)
            struct.pack_into("<2Q", response, worker_mod._DOMAIN_REPLY_HEADER.size, base, base + 64)

    def import_mapping(name, size):
        if fail_second_import and imports:
            raise RuntimeError("injected CPU import failure")
        mapping = HostBufferMapping(name, size)
        imports.append(mapping)
        return mapping

    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
    monkeypatch.setattr(worker_mod, "HostBufferMapping", import_mapping)
    request = _request(
        [0, 1],
        name="host",
        workspace_engines=engines,
        memory_source=AddressSpace.HOST,
        buffers=[CommBufferSpec("prefix", "uint8", 64, 64), CommBufferSpec("table", "uint8", 64, 64)],
    )

    def allocate(orch, _args, _cfg):
        orch.get_or_allocate_domain(**request)

    allocate_entry = worker.register(allocate, kind="orch")
    if fail_second_import:
        with pytest.raises(RuntimeError, match="CPU import failure"):
            worker.run(allocate_entry)
        assert captured[0].released and captured[0].freed
        assert len(imports) == 1 and imports[0].buf is None
        assert owners == {}
        return

    worker.run(allocate_entry)
    domain = captured[0]
    offset, nbytes = domain.buffer_range("table")
    table = domain.member(1).buffers["table"]
    assert table.shm is domain.member(1).buffers["prefix"].shm
    with table.shm.buf[offset : offset + nbytes] as view:
        view[:] = bytes([37]) * 64
    assert bytes(owners[1].buf[64:128]) == bytes([37]) * 64
    assert bytes(owners[0].buf[64:128]) == bytes(64)
    worker.run(allocate_entry)
    assert captured == [domain]  # Reuse does not allocate or clear the backing.
    saved = domain.member(1).buffers["table"]
    with saved.shm.buf[offset : offset + nbytes] as view:
        assert bytes(view) == bytes([37]) * 64
    names = {mapping.name for mapping in imports}
    assert len(names) == 2
    if platform == "a2a3":
        prefix = worker_mod._shm_name(worker._shm_token, f"a3-{os.getpgrp():x}-")
        assert prefix is not None
        assert all(name.startswith(prefix) and len(name) <= 30 for name in names)
    domain.release()
    assert domain.freed and owners == {}
    assert all(mapping.buf is None for mapping in imports)
    assert saved.shm.buf is None
    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("phase", ["before_truncate", "before_reply", "after_reply"])
@pytest.mark.parametrize("platform", ["a5", "a2a3"])
def test_host_domain_creator_death_is_reclaimed_by_worker_close(
    domain_worker, monkeypatch, native_host_memory, phase, platform
):
    if not os.path.isdir("/dev/shm"):
        pytest.skip("namespace scanning requires Linux /dev/shm")
    posixshmem = pytest.importorskip("_posixshmem")
    worker, _members = domain_worker
    before_reply = phase != "after_reply"
    monkeypatch.setitem(worker._config, "platform", platform)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    foreign = native_host_memory(name=worker_mod._shm_name(uuid.uuid4().hex, "host-test"))
    names = []
    creators = []
    saved = []

    def dispatch(*, workers, request_shms, reply_shms, op, allocation_id):
        if op == "release":
            raise RuntimeError("Host window creator exited")
        for chip in workers:
            request = request_shms[chip].buf
            _identity, count, _rank, size, buffer_count = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request)
            tail = worker_mod._DOMAIN_REQ_HEADER.size + buffer_count * 8 + count * 4
            name = worker_mod._read_shm_name(request, tail)
            names.append(name)
            # Direct POSIX creation has no Python resource tracker, matching the native allocator.
            creator = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import os, sys, signal, _posixshmem; "
                    "fd = _posixshmem.shm_open('/' + sys.argv[1], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600); "
                    "os.ftruncate(fd, int(sys.argv[2])); os.close(fd); "
                    "print('ready', flush=True); signal.pause()",
                    name,
                    str(0 if phase == "before_truncate" else size),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            creators.append(creator)
            assert creator.stdout is not None
            assert select.select([creator.stdout], [], [], 10)[0]
            assert creator.stdout.readline().strip() == "ready"
            if not before_reply:
                base = 0x100000 * (chip + 1)
                response = reply_shms[chip].buf
                worker_mod._DOMAIN_REPLY_HEADER.pack_into(response, 0, 1, base + size, base, size, buffer_count)
                struct.pack_into("<Q", response, worker_mod._DOMAIN_REPLY_HEADER.size, base)
        if before_reply:
            for creator in creators:
                creator.kill()
                assert creator.wait(timeout=5) == -signal.SIGKILL
            raise RuntimeError("Host window creator exited before reply")

    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)

    def allocate(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request([0, 1], memory_source=AddressSpace.HOST)))

    try:
        allocate_entry = worker.register(allocate, kind="orch")
        if before_reply:
            with pytest.raises(RuntimeError, match="creator exited"):
                worker.run(allocate_entry)
        else:
            worker.run(allocate_entry)
            assert len(saved[0]._host_mappings) == 2
            for creator in creators:
                creator.kill()
                assert creator.wait(timeout=5) == -signal.SIGKILL
            borrowed = saved[0].member(0).buffers["payload"].shm
        assert len(names) == 2 and len(set(names)) == 2
        assert all(len(name) <= 30 for name in names)
        assert all(Path("/dev/shm", name).exists() for name in names)
        if before_reply:
            worker.close()
        else:
            _close_with_domain_debt(worker)
            assert borrowed.buf is None
        assert all(not Path("/dev/shm", name).exists() for name in names)
        assert Path("/dev/shm", foreign.name).exists()
    finally:
        for creator in creators:
            if creator.poll() is None:
                creator.kill()
            creator.wait(timeout=5)
            if creator.stdout is not None:
                creator.stdout.close()
        for name in names:
            try:
                posixshmem.shm_unlink("/" + name)
            except FileNotFoundError:
                pass


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("release_path", ["explicit", "automatic", "worker_close"])
def test_host_exports_fence_worker_domain_cleanup(domain_worker, native_host_memory, release_path):
    worker, members = domain_worker
    saved, views = [], []

    def allocate(orch, _args, _cfg):
        domain = orch.allocate_domain(**_request(members, retain_after_run=release_path != "automatic"))
        saved.append(domain)
        # The sim domain drives the real Worker lifecycle; CPU imports model
        # the Host windows without requiring an A5 allocator on a UT runner.
        for _ in members:
            owner = native_host_memory()
            domain._host_mappings.append(HostBufferMapping(owner.name, owner.size))
        views.append(np.ndarray((8,), dtype=np.int32, buffer=domain._host_mappings[-1].buf)[1:3])

    try:
        allocate_entry = worker.register(allocate, kind="orch")
        if release_path == "automatic":
            with pytest.raises(BufferError, match="export"):
                worker.run(allocate_entry)
        else:
            worker.run(allocate_entry)
            with pytest.raises(BufferError, match="export"):
                saved[0].release() if release_path == "explicit" else worker.close()
        domain = saved[0]
        assert not domain.released and not domain.freed
        assert worker._live_domains[domain.name] is domain
        assert domain.allocation_id not in worker._domain_free_results
        assert worker._worker is not None and worker._chip_pids
        assert worker._lifecycle is worker_mod._Lifecycle.READY
        with domain._host_mappings[0].buf as view:
            view[0] = 19
        views[0][0] = 23
        assert views[0][0] == 23
    finally:
        views.clear()
    if release_path == "explicit":
        domain.release()
    else:
        worker.close()
    assert domain.released and domain.freed
    assert not domain._host_mappings


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_worker_close_checks_exports_before_releasing_any_domain(domain_worker, native_host_memory):
    worker, members = domain_worker
    domains = []

    def allocate(orch, _args, _cfg):
        for name in ("borrowed", "unborrowed"):
            domain = orch.allocate_domain(**_request(members, name=name))
            owner = native_host_memory()
            domain._host_mappings.append(HostBufferMapping(owner.name, owner.size))
            domains.append(domain)

    worker.run(worker.register(allocate, kind="orch"))
    with domains[0]._host_mappings[0].buf:
        with pytest.raises(BufferError, match="export"):
            worker.close()
        assert all(not domain.released and not domain.freed for domain in domains)
        assert not worker._domain_free_results
        with domains[1]._host_mappings[0].buf as view:
            view[0] = 31
    worker.close()
    assert all(domain.freed for domain in domains)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_worker_close_rechecks_exports_created_by_admitted_run(domain_worker, native_host_memory):
    worker, members = domain_worker
    entered, resume = threading.Event(), threading.Event()
    domains, views, errors = [], [], []
    owner = native_host_memory()

    def allocate(orch, _args, _cfg):
        entered.set()
        assert resume.wait(10)
        domain = orch.allocate_domain(**_request(members))
        mapping = HostBufferMapping(owner.name, owner.size)
        domain._host_mappings.append(mapping)
        domains.append(domain)
        views.append(np.ndarray((8,), dtype=np.int32, buffer=mapping.buf)[1:3])

    def run():
        try:
            worker.run(worker.register(allocate, kind="orch"))
        except BaseException as exc:
            errors.append(exc)

    def resume_after_close_claim():
        try:
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(
                    lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
                )
        except BaseException as exc:
            errors.append(exc)
        finally:
            resume.set()

    runner = threading.Thread(target=run)
    observer = threading.Thread(target=resume_after_close_claim)
    runner.start()
    try:
        assert entered.wait(10)
        observer.start()
        with pytest.raises(BufferError, match="export"):
            worker.close()
        assert worker._lifecycle is worker_mod._Lifecycle.CLOSED
        assert not worker._teardown_attempted and worker._worker is not None
        assert not domains[0].released and not domains[0].freed
        assert worker._live_domains[domains[0].name] is domains[0]
        views[0][0] = 41
        assert views[0][0] == 41
    finally:
        resume.set()
        runner.join(10)
        if observer.ident is not None:
            observer.join(10)
        views.clear()
    assert not runner.is_alive() and not observer.is_alive() and not errors
    worker.close()
    assert domains[0].freed


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("abort_fails", [False, True])
def test_a3_host_domain_reclaims_backing_after_lost_reply(domain_worker, monkeypatch, native_host_memory, abort_fails):
    if abort_fails and not os.path.isdir("/dev/shm"):
        pytest.skip("namespace scanning requires Linux /dev/shm")
    worker, members = domain_worker
    monkeypatch.setitem(worker._config, "platform", "a2a3")
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    names = []
    released = []
    owners = {}

    def backing_exists(name):
        try:
            fd = getattr(shared_memory, "_posixshmem").shm_open(f"/{name}", os.O_RDONLY, 0)
        except FileNotFoundError:
            return False
        os.close(fd)
        return True

    def dispatch(*, workers, request_shms, reply_shms, op, allocation_id):
        if op == "release":
            released.extend(workers)
            if abort_fails:
                raise RuntimeError("injected Host abort failure")
            for chip in workers:
                owner = owners.pop(chip)
                owner.close()
                owner.unlink()
            return
        for chip in workers:
            request = request_shms[chip].buf
            _, rank_count, _, _, count = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request)
            mask = struct.unpack_from("<I", request, worker_mod._DOMAIN_WORKSPACE_MASK_OFFSET)[0]
            assert mask == 1
            tail = worker_mod._DOMAIN_REQ_HEADER.size + count * 8 + rank_count * 4
            assert len(request) >= tail + worker_mod._CTRL_SHM_NAME_BYTES
            name = worker_mod._read_shm_name(request, tail)
            names.append(name)
            assert not backing_exists(name)
            if chip == workers[0] or abort_fails:
                owners[chip] = native_host_memory(name=name)
        struct.pack_into("<Q", reply_shms[workers[0]].buf, 0, 1)
        if abort_fails:
            os.kill(worker._chip_pids[workers[1]], signal.SIGKILL)
        raise RuntimeError("injected Host registration failure")

    monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
    with pytest.raises(RuntimeError, match="injected Host registration failure"):
        worker.run(
            worker.register(
                lambda orch, _args, _cfg: orch.get_or_allocate_domain(
                    **_request(members, memory_source=AddressSpace.HOST, workspace_engines=("sdma",))
                ),
                kind="orch",
            )
        )
    assert len(set(names)) == len(members)
    assert released == members[:1]
    assert worker.live_domains == {}
    if abort_fails:
        assert all(backing_exists(name) for name in names)
        worker._expected_domain_debt = True
        with pytest.raises(RuntimeError, match="killed by signal"):
            worker.close()
    assert all(not backing_exists(name) for name in names)


class _DeferredDomainRelease:
    """Intercept per-rank release calls until the test allows the real RPC."""

    def __init__(self, native, gate=None):
        assert native is not None
        self._native = native
        self._gate = gate
        self._lock = threading.Lock()
        self.entered = threading.Event()
        self.call_count = 0
        self.deferred = True

    def control_release_domain(self, chip_idx, req_name):
        with self._lock:
            self.call_count += 1
            self.entered.set()
        if self._gate is not None:
            assert self._gate.wait(timeout=5.0)
        if self.deferred:
            raise CommTeardownDeferred(f"chip {chip_idx} busy")
        return self._native.control_release_domain(chip_idx, req_name)

    def __getattr__(self, name):
        return getattr(self._native, name)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_deferred_domain_release_is_retryable_without_poisoning_worker(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    release = _DeferredDomainRelease(worker._worker)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", release)
            with pytest.raises(CommTeardownDeferred):
                domain.release()
            assert not domain.freed
            assert domain.released
            with pytest.raises(RuntimeError, match="released"):
                domain[0]
            with pytest.raises(RuntimeError, match="released"):
                domain.device_context(members[0])
            assert domain._release_deferred
            assert domain.name in worker._live_domains
            assert domain.allocation_id not in worker._domain_free_results
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
            assert release.call_count == len(members)
            release.deferred = False
            domain.release()
        assert domain.freed
        assert worker.live_domains == {}
        assert worker._domain_free_results[domain.allocation_id] is None
        assert worker._comm_domain_error is None
        assert worker._ordered_cleanup_error is None
    finally:
        worker.close()


@pytest.mark.parametrize("auto_sweep", [False, True], ids=["explicit-in-run", "automatic-sweep"])
@pytest.mark.parametrize("retry_via_close", [False, True], ids=["explicit-retry", "close-retry"])
@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_run_end_sweep_deferred_domain_release_retries_and_admits_work(
    domain_worker, monkeypatch, auto_sweep, retry_via_close
):
    worker, members = domain_worker
    release = _DeferredDomainRelease(worker._worker)

    saved = []

    def allocate_in_run(orch, _args, _cfg):
        domain = orch.allocate_domain(**_request(members, retain_after_run=not auto_sweep))
        saved.append(domain)
        if not auto_sweep:
            domain.release()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", release)
        with pytest.raises(CommTeardownDeferred):
            worker.run(worker.register(allocate_in_run, kind="orch"))
        domain = saved[0]
        assert not domain.freed
        assert domain.released
        assert domain._release_deferred
        assert worker._ordered_cleanup_error is None
        assert worker._comm_domain_error is None
        assert release.call_count == len(members)
        assert worker._cleanup_journal.has_kind("domain-deferred")
        assert not worker._cleanup_journal.has_kind("domain-retirement")

        # Clean deferral during run-end sweep must not block subsequent worker admission.
        worker.run(worker.register(lambda orch, _args, _cfg: None, kind="orch"))

        release.deferred = False
        if not retry_via_close:
            domain.release()
            assert domain.freed
            assert worker.live_domains == {}
            assert worker._domain_free_results[domain.allocation_id] is None
            assert worker._cleanup_journal.empty
            assert release.call_count == 2 * len(members)
        worker.close()
        assert domain.freed
        assert worker._cleanup_journal.empty
        assert release.call_count == 2 * len(members)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_concurrent_domain_release_joins_single_gated_rpc(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    gate = threading.Event()
    release = _DeferredDomainRelease(worker._worker, gate)

    def run_pair():
        outcomes: list[object] = [None, None]
        done_events = [threading.Event(), threading.Event()]

        def caller(idx):
            try:
                domain.release()
                outcomes[idx] = "ok"
            except BaseException as exc:  # noqa: BLE001
                outcomes[idx] = exc
            finally:
                done_events[idx].set()

        t0 = threading.Thread(target=caller, args=(0,))
        t1 = threading.Thread(target=caller, args=(1,))
        t0.start()
        assert release.entered.wait(timeout=5.0)
        attempt = domain._active_release_attempt
        assert attempt is not None
        orig_done = attempt.done
        t1_waiting = threading.Event()

        class _DoneProxy:
            def set(self):
                orig_done.set()

            def wait(self, timeout=None):
                t1_waiting.set()
                return orig_done.wait(timeout=timeout)

        attempt.done = _DoneProxy()
        t1.start()
        assert t1_waiting.wait(timeout=5.0)
        assert not done_events[0].is_set()
        assert not done_events[1].is_set()
        gate.set()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not t0.is_alive() and not t1.is_alive()
        return outcomes

    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", release)
            round1 = run_pair()
            assert all(isinstance(item, CommTeardownDeferred) for item in round1), round1
            assert release.call_count == len(members)
            assert not domain.freed
            assert domain._release_deferred

            release.entered.clear()
            gate.clear()
            release.deferred = False
            round2 = run_pair()
            assert round2 == ["ok", "ok"]
            assert release.call_count == 2 * len(members)
            assert domain.freed
            assert not domain._release_deferred
    finally:
        gate.set()
        worker.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_concurrent_domain_release_preserves_per_attempt_outcome(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    gate = threading.Event()
    release = _DeferredDomainRelease(worker._worker, gate)
    t1_woke = threading.Event()
    release_t1 = threading.Event()

    outcomes: list[object] = [None, None, None]

    def caller(idx):
        try:
            domain.release()
            outcomes[idx] = "ok"
        except BaseException as exc:  # noqa: BLE001
            outcomes[idx] = exc

    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", release)
            t0 = threading.Thread(target=caller, args=(0,))
            t0.start()
            assert release.entered.wait(timeout=5.0)
            attempt = domain._active_release_attempt
            assert attempt is not None
            orig_done = attempt.done

            t1_waiting = threading.Event()

            class _DoneProxy:
                def set(self):
                    orig_done.set()

                def wait(self, timeout=None):
                    t1_waiting.set()
                    ok = orig_done.wait(timeout=timeout)
                    t1_woke.set()
                    assert release_t1.wait(timeout=5.0)
                    return ok

            attempt.done = _DoneProxy()
            t1 = threading.Thread(target=caller, args=(1,))
            t1.start()
            assert t1_waiting.wait(timeout=5.0)

            gate.set()
            t0.join(timeout=5.0)
            assert not t0.is_alive()
            assert t1_woke.wait(timeout=5.0)

            release.deferred = False
            t2 = threading.Thread(target=caller, args=(2,))
            t2.start()
            t2.join(timeout=5.0)
            assert not t2.is_alive()
            assert outcomes[2] == "ok"
            assert domain.freed

            release_t1.set()
            t1.join(timeout=5.0)
            assert not t1.is_alive()
            assert isinstance(outcomes[0], CommTeardownDeferred)
            assert isinstance(outcomes[1], CommTeardownDeferred)
            assert release.call_count == 2 * len(members)
    finally:
        gate.set()
        release_t1.set()
        worker.close()


@pytest.mark.parametrize("deferred_first", [True, False], ids=["defer-before-fatal", "fatal-before-defer"])
@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_mixed_rank_teardown_caches_terminal_primary_both_orders(domain_worker, monkeypatch, deferred_first):
    worker, members = domain_worker
    domain = _retained(worker, members)
    dw = worker._worker
    assert dw is not None
    first_done = threading.Event()

    class _MixedRankProxy:
        def __init__(self, inner):
            self._inner = inner

        def control_release_domain(self, chip_idx, req_name):
            if deferred_first:
                if chip_idx == 0:
                    first_done.set()
                    raise CommTeardownDeferred("chip 0 local run still active")
                assert first_done.wait(timeout=5.0)
                if chip_idx == 1:
                    raise RuntimeError("reclamation unconfirmed on rank 1")
                raise CommTeardownDeferred(f"chip {chip_idx} deferred")
            if chip_idx == 1:
                first_done.set()
                raise RuntimeError("reclamation unconfirmed on rank 1")
            assert first_done.wait(timeout=5.0)
            raise CommTeardownDeferred(f"chip {chip_idx} local run still active")

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", _MixedRankProxy(dw))
        with pytest.raises(RuntimeError) as exc_info:
            domain.release()
        message = str(exc_info.value)
        assert "primary error chip=1: reclamation unconfirmed on rank 1" in message
        assert "chip=0:" in message
        assert worker._comm_domain_error is exc_info.value
    assert worker._comm_domain_error is not None
    worker._expected_domain_debt = True


@pytest.mark.parametrize("defer_first", [True, False], ids=["defer-before-terminal", "terminal-before-defer"])
@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_mixed_cleanup_failure_precedes_domain_deferral_both_orders(domain_worker, monkeypatch, defer_first):
    worker, members = domain_worker

    def release_domains(orch, _args, _cfg):
        d1 = orch.allocate_domain(**_request(members, name="d1"))
        d1.release()
        if not defer_first:
            d2 = orch.allocate_domain(**_request(members, name="d2"))
            d2.release()

    with monkeypatch.context() as patch:
        orig_release_run = worker._orch._release_run

        def patched_free(handle):
            if defer_first:
                raise CommTeardownDeferred(f"{handle.name} deferred")
            if handle.name == "d1":
                raise RuntimeError("terminal domain reclamation failed")
            raise CommTeardownDeferred(f"{handle.name} deferred")

        def patched_release_run(run_id):
            orig_release_run(run_id)
            if defer_first:
                raise RuntimeError("native release boom")

        patch.setattr(worker, "_free_domain_after_fence", patched_free)
        patch.setattr(worker._orch, "_release_run", patched_release_run)
        with pytest.raises(RuntimeError) as exc_info:
            worker.run(worker.register(release_domains, kind="orch"))
        assert not isinstance(exc_info.value, CommTeardownDeferred)
        assert worker._ordered_cleanup_error is not None
        with pytest.raises(RuntimeError, match="ordered cleanup failed"):
            worker.run(worker.register(lambda orch, _args, _cfg: None, kind="orch"))
    if not defer_first:
        worker._expected_domain_debt = True


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_close_deferred_domain_release_keeps_transports_and_retries_cleanly(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    release = _DeferredDomainRelease(worker._worker)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", release)
        with pytest.raises(CommTeardownDeferred):
            worker.close()
        assert not domain.freed
        assert domain._release_deferred
        assert worker._ordered_cleanup_error is None
        assert worker._comm_domain_error is None
        assert worker._worker is not None
        assert worker._cleanup_journal.has_kind("domain-deferred")
        assert not worker._cleanup_journal.has_kind("domain-retirement")
        assert release.call_count == len(members)

        release.deferred = False
        worker.close()
        assert domain.freed
        assert worker._cleanup_journal.empty
        assert release.call_count == 2 * len(members)


def _install_deferred_release_gate(monkeypatch):
    ctx = get_context("fork")
    retired = ctx.Event()
    release_pids = ctx.Array("q", 5)
    run_loop = worker_mod._run_chip_main_loop

    def gated_loop(cw, *args, **kwargs):
        class ChipWithRetirementGate:
            def __getattr__(self, name):
                return getattr(cw, name)

            def comm_release_domain_windows(self, *release_args, **release_kwargs):
                with release_pids.get_lock():
                    release_pids[0] += 1
                    index = release_pids[0]
                    if index < len(release_pids):
                        release_pids[index] = os.getpid()
                if not retired.is_set():
                    raise CommTeardownDeferred("a URMA queue still has an active lease")
                return cw.comm_release_domain_windows(*release_args, **release_kwargs)

        return run_loop(ChipWithRetirementGate(), *args, **kwargs)

    monkeypatch.setattr(worker_mod, "_run_chip_main_loop", gated_loop)
    return retired, release_pids


def _inject_next_domain_free_interrupt(monkeypatch, interrupt: KeyboardInterrupt) -> None:
    original_join = threading.Thread.join

    def interrupt_release_join(thread, *args, **kwargs):
        if thread.name.startswith("simpler-domain-free-"):
            monkeypatch.setattr(threading.Thread, "join", original_join)
            raise interrupt
        return original_join(thread, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "join", interrupt_release_join)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("interrupt_join", [False, True], ids=["deferred", "interrupted-join"])
def test_l3_collective_deferral_retries_through_two_chip_mailboxes(monkeypatch, interrupt_join):
    # Inject the backend outcome in the forked children below the serve loop
    # and the C++ LocalMailboxEndpoint.
    retired, release_pids = _install_deferred_release_gate(monkeypatch)
    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)
        try:
            if interrupt_join:
                interrupt = KeyboardInterrupt("domain release join interrupted")
                _inject_next_domain_free_interrupt(monkeypatch, interrupt)
                with pytest.raises(KeyboardInterrupt) as observed:
                    domain.release()
                assert observed.value is interrupt
            else:
                with pytest.raises(CommTeardownDeferred, match="deferred across 2/2 chips"):
                    domain.release()
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert domain.released and not domain.freed
            assert worker._live_domains[domain.name] is domain
            assert worker._cleanup_journal.has_kind("domain-deferred")
            assert domain.allocation_id not in worker._domain_free_results
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
            with pytest.raises(RuntimeError, match="released"):
                domain[0]
            with pytest.raises(RuntimeError, match="released"):
                domain.device_context(members[0])

            retired.set()
            domain.release()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            assert not worker._cleanup_journal.has_kind("domain-deferred")
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
        finally:
            retired.set()


@pytest.mark.timeout(30)
def test_l3_close_interrupted_join_preserves_collective_deferral_retry(monkeypatch):
    retired, release_pids = _install_deferred_release_gate(monkeypatch)
    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)
        try:
            interrupt = KeyboardInterrupt("close release join interrupted")
            _inject_next_domain_free_interrupt(monkeypatch, interrupt)
            with pytest.raises(KeyboardInterrupt) as observed:
                worker.close()
            assert observed.value is interrupt
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert domain.released and not domain.freed
            assert domain._release_deferred
            assert worker._cleanup_journal.has_kind("domain-deferred")
            assert worker._worker is not None and worker._chip_pids
            assert worker._live_domains[domain.name] is domain
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None

            retired.set()
            worker.close()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            assert not worker._cleanup_journal.has_kind("domain-deferred")
            assert worker._worker is None and not worker._chip_pids
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
        finally:
            retired.set()


@pytest.mark.timeout(30)
@pytest.mark.parametrize("domain_scope", ["same-run", "retained-use"])
def test_l3_run_wait_interrupted_join_preserves_collective_deferral_retry(monkeypatch, domain_scope):
    retired, release_pids = _install_deferred_release_gate(monkeypatch)
    with _domain_worker(3) as (worker, members):
        saved = []
        retained_domain = _retained(worker, members) if domain_scope == "retained-use" else None

        def release_in_orch(orch, _args, _cfg):
            if retained_domain is None:
                dom = orch.allocate_domain(**_request(members, retain_after_run=False))
                saved.append(dom)
                dom.release()
            else:
                dom = orch.get_domain(retained_domain.name)
                saved.append(dom)
                dom.release()

        try:
            run = worker.submit(worker.register(release_in_orch, kind="orch"))
            domain = saved[0]
            interrupt = KeyboardInterrupt("run wait release join interrupted")
            _inject_next_domain_free_interrupt(monkeypatch, interrupt)
            with pytest.raises(KeyboardInterrupt) as observed:
                run.wait()
            assert observed.value is interrupt
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert domain.released and not domain.freed
            assert domain._release_deferred
            assert worker._cleanup_journal.has_kind("domain-deferred")
            assert domain.allocation_id not in worker._domain_free_results
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
            assert not worker._abandoned_run_handles

            retired.set()
            domain.release()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            assert not worker._cleanup_journal.has_kind("domain-deferred")
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
            worker.close()
        finally:
            retired.set()


@pytest.mark.timeout(30)
def test_l3_concurrent_release_interrupted_join_preserves_causes_and_retries(monkeypatch):
    retired, release_pids = _install_deferred_release_gate(monkeypatch)
    interrupt = KeyboardInterrupt("ctrl-c during concurrent deferred join")
    _inject_next_domain_free_interrupt(monkeypatch, interrupt)

    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)
        entered = threading.Event()
        proceed = threading.Event()
        t1_waiting = threading.Event()
        orig_release_now = worker._release_domain_now
        outcomes: list[object] = [None, None]

        def gated_release_now(handle):
            entered.set()
            assert proceed.wait(timeout=5.0)
            return orig_release_now(handle)

        @contextmanager
        def bypass_serialization(_handle):
            yield

        try:
            with monkeypatch.context() as patch:
                patch.setattr(worker, "_release_domain_now", gated_release_now)
                patch.setattr(domain, "_release_scope", bypass_serialization)

                def caller(idx):
                    try:
                        domain.release()
                        outcomes[idx] = "ok"
                    except BaseException as exc:  # noqa: BLE001
                        outcomes[idx] = exc

                t0 = threading.Thread(target=caller, args=(0,))
                t0.start()
                assert entered.wait(timeout=5.0)
                attempt = domain._active_release_attempt
                assert attempt is not None
                orig_done = attempt.done

                class _DoneProxy:
                    def set(self):
                        orig_done.set()

                    def wait(self, timeout=None):
                        t1_waiting.set()
                        return orig_done.wait(timeout=timeout)

                attempt.done = _DoneProxy()
                t1 = threading.Thread(target=caller, args=(1,))
                t1.start()
                assert t1_waiting.wait(timeout=5.0)
                proceed.set()
                t0.join(timeout=5.0)
                t1.join(timeout=5.0)
                assert not t0.is_alive() and not t1.is_alive()

            assert outcomes[0] is interrupt
            assert isinstance(outcomes[1], CommTeardownDeferred)
            assert outcomes[0].__cause__ is outcomes[1]
            assert isinstance(outcomes[1].__cause__, CommTeardownDeferred)
            assert "a URMA queue still has an active lease" in str(outcomes[1].__cause__)
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert not domain.freed
            assert domain._release_deferred
            assert domain._active_release_attempt is None
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None

            retired.set()
            domain.release()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            worker.close()
        finally:
            proceed.set()
            retired.set()


@pytest.mark.timeout(30)
def test_l3_domain_request_terminal_failure_outranks_interrupted_join():
    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)
        calls = 0
        terminal_error = RuntimeError("terminal second run boom")
        interrupt = KeyboardInterrupt("ctrl-c during domain request exit join")
        accepted_handles: Any = worker._accepted_run_handles

        class _ControlledHandle:
            def __init__(self) -> None:
                self._resources = SimpleNamespace(
                    request_domains=(domain,),
                    live_domains={},
                    live_global_domains={},
                )

            def wait(self) -> None:
                nonlocal calls
                calls += 1
                with worker._hierarchical_start_cv:
                    accepted_handles.discard(self)
                if calls == 1:
                    try:
                        raise CommTeardownDeferred("deferred across 2/2 chips")
                    except CommTeardownDeferred as deferred:
                        raise interrupt from deferred
                raise terminal_error

        handles = (_ControlledHandle(), _ControlledHandle())
        try:
            with pytest.raises(RuntimeError, match="terminal second run boom") as exc_info:
                with domain.request():
                    with worker._hierarchical_start_cv:
                        accepted_handles.update(handles)

            assert calls == 2
            assert exc_info.value is terminal_error
            assert domain._request_error is terminal_error
            assert not isinstance(domain._request_error, KeyboardInterrupt)
            assert not domain.freed
            assert worker._comm_domain_error is None
        finally:
            with worker._hierarchical_start_cv:
                for handle in handles:
                    accepted_handles.discard(handle)
            worker.close()


@pytest.mark.timeout(30)
def test_l3_domain_request_body_error_beats_interrupted_exit_drain(monkeypatch):
    retired, release_pids = _install_deferred_release_gate(monkeypatch)
    interrupt = KeyboardInterrupt("ctrl-c during domain request body failure unwind")
    _inject_next_domain_free_interrupt(monkeypatch, interrupt)

    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)
        body_error = RuntimeError("domain request body failed")

        def release_in_orch(orch, _args, _cfg):
            orch.get_domain(domain.name).release()

        try:
            with pytest.raises(RuntimeError, match="domain request body failed") as exc_info:
                with domain.request():
                    worker.submit(worker.register(release_in_orch, kind="orch"))
                    raise body_error

            assert exc_info.value is body_error
            assert domain._request_error is None
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert not domain.freed
            assert worker._comm_domain_error is None

            retired.set()
            domain.release()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            worker.close()
        finally:
            retired.set()


def test_l3_close_surfaces_deferred_run_interrupt_when_teardown_retry_succeeds(monkeypatch):
    worker = Worker(
        level=3,
        l2_transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        device_ids=[0, 1],
        num_sub_workers=0,
        comm_profile="sim",
        global_device_ranks=[10, 20],
    )
    members = [1, 0]
    interrupt = KeyboardInterrupt("ctrl-c during draining join before retry succeeds")
    worker.init()
    try:
        domain = _retained(worker, members)
        dw = worker._worker
        assert dw is not None
        calls = 0

        class _DeferOnceThenSucceed:
            def control_release_domain(self, chip_idx, req_name):
                nonlocal calls
                calls += 1
                if calls <= len(members):
                    raise CommTeardownDeferred(f"chip {chip_idx} busy")
                return dw.control_release_domain(chip_idx, req_name)

            def __getattr__(self, name):
                return getattr(dw, name)

        def release_in_orch(orch, _args, _cfg):
            orch.get_domain(domain.name).release()

        with monkeypatch.context() as patch:
            _inject_next_domain_free_interrupt(patch, interrupt)
            patch.setattr(worker, "_worker", _DeferOnceThenSucceed())
            worker.submit(worker.register(release_in_orch, kind="orch"))
            with pytest.raises(KeyboardInterrupt, match="ctrl-c during draining join") as exc_info:
                worker.close()
            assert exc_info.value is interrupt
            assert domain.freed
            assert worker._worker is None and not worker._chip_pids and not worker._chip_shms
    finally:
        try:
            worker.close()
        except KeyboardInterrupt as exc:
            if exc is not interrupt:
                raise


def test_cleanup_journal_drive_prioritizes_terminal_over_deferred_join_interrupt():
    journal = worker_mod.CleanupJournal()
    terminal_error = RuntimeError("terminal journal boom")

    def deferred_interrupt_cleanup():
        try:
            raise CommTeardownDeferred("deferred")
        except CommTeardownDeferred as deferred:
            raise KeyboardInterrupt("ctrl-c during journal retry") from deferred

    def terminal_cleanup():
        raise terminal_error

    journal.add_once("domain-deferred", "d1", deferred_interrupt_cleanup)
    journal.add_once("domain-deferred", "d2", terminal_cleanup)
    assert journal.drive() is terminal_error


@pytest.mark.timeout(30)
@pytest.mark.parametrize("body_fails", [False, True], ids=["release-deferred", "preserve-body-error"])
def test_l3_domain_request_exit_deferral_retries_across_two_ranks(monkeypatch, body_fails):
    ctx = get_context("fork")
    retired = ctx.Event()
    release_pids = ctx.Array("q", 5)
    run_loop = worker_mod._run_chip_main_loop

    def gated_loop(cw, *args, **kwargs):
        class ChipWithRetirementGate:
            def __getattr__(self, name):
                return getattr(cw, name)

            def comm_release_domain_windows(self, *release_args, **release_kwargs):
                with release_pids.get_lock():
                    release_pids[0] += 1
                    index = release_pids[0]
                    if index < len(release_pids):
                        release_pids[index] = os.getpid()
                if not retired.is_set():
                    raise CommTeardownDeferred("a URMA queue still has an active lease")
                return cw.comm_release_domain_windows(*release_args, **release_kwargs)

        return run_loop(ChipWithRetirementGate(), *args, **kwargs)

    monkeypatch.setattr(worker_mod, "_run_chip_main_loop", gated_loop)
    with _domain_worker(3) as (worker, members):
        domain = _retained(worker, members)

        def release_in_orch(orch, _args, _cfg):
            orch.get_domain(domain.name).release()

        try:
            body_error = RuntimeError("domain request failed")
            expected_type = RuntimeError if body_fails else CommTeardownDeferred
            expected_message = "domain request failed" if body_fails else "deferred across 2/2 chips"
            with pytest.raises(expected_type, match=expected_message) as observed:
                with domain.request():
                    worker.submit(worker.register(release_in_orch, kind="orch"))
                    if body_fails:
                        raise body_error
            if body_fails:
                assert observed.value is body_error
            assert release_pids[0] == 2
            first_round = set(release_pids[1:3])
            assert len(first_round) == 2 and 0 not in first_round and os.getpid() not in first_round
            assert domain._request_error is None
            assert domain._request_owner is None
            assert domain.released and not domain.freed
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
            with pytest.raises(RuntimeError, match="released"):
                domain[0]
            with pytest.raises(RuntimeError, match="released"):
                domain.device_context(members[0])

            retired.set()
            domain.release()
            assert release_pids[0] == 4
            assert set(release_pids[3:5]) == first_round
            assert domain.freed and not worker.live_domains
            assert worker._comm_domain_error is None
            assert worker._ordered_cleanup_error is None
        finally:
            retired.set()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_close_draining_deferred_run_succeeds_when_retry_succeeds(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    release = _DeferredDomainRelease(worker._worker)
    orig_teardown = worker._teardown_ready_tree

    def release_in_orch(orch, _args, _cfg):
        orch.get_domain(domain.name).release()

    def stop_deferring_before_retry():
        release.deferred = False
        return orig_teardown()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", release)
        patch.setattr(worker, "_teardown_ready_tree", stop_deferring_before_retry)
        run = worker.submit(worker.register(release_in_orch, kind="orch"))
        worker.close()
        worker.close()

    assert domain.freed and domain._release_complete and not domain._release_deferred
    assert worker._cleanup_journal.empty
    assert worker.live_domains == {}
    assert release.call_count == 2 * len(members)
    with pytest.raises(CommTeardownDeferred):
        run.wait()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("interrupt_join", [False, True], ids=["plain-deferral", "interrupted-join"])
def test_l3_close_draining_deferred_run_surfaces_terminal_retry_failure(domain_worker, monkeypatch, interrupt_join):
    worker, members = domain_worker
    domain = _retained(worker, members)
    dw = worker._worker
    assert dw is not None
    calls = 0

    class _DeferThenFail:
        def control_release_domain(self, chip_idx, req_name):
            nonlocal calls
            calls += 1
            if calls <= len(members):
                raise CommTeardownDeferred(f"chip {chip_idx} busy")
            raise RuntimeError("terminal retry boom")

        def __getattr__(self, name):
            return getattr(dw, name)

    def release_in_orch(orch, _args, _cfg):
        orch.get_domain(domain.name).release()

    with monkeypatch.context() as patch:
        if interrupt_join:
            _inject_next_domain_free_interrupt(patch, KeyboardInterrupt("ctrl-c during draining join"))
        patch.setattr(worker, "_worker", _DeferThenFail())
        run = worker.submit(worker.register(release_in_orch, kind="orch"))
        with pytest.raises(RuntimeError, match="terminal retry boom") as exc_info:
            worker.close()
        assert not isinstance(exc_info.value, CommTeardownDeferred)
        assert not isinstance(exc_info.value, KeyboardInterrupt)
        assert worker._worker is None and not worker._chip_pids and not worker._chip_shms

    assert not domain.freed
    assert not worker._cleanup_journal.has_kind("domain-deferred")
    assert worker._cleanup_journal.has_kind("domain-retirement")
    expected_run_exc = KeyboardInterrupt if interrupt_join else CommTeardownDeferred
    with pytest.raises(expected_run_exc):
        run.wait()
    worker._expected_domain_debt = True


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_release_interrupt_after_registration_wakes_waiter_and_retries(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    entered = threading.Event()
    interrupt_gate = threading.Event()
    orig_seal = task_interface_mod.seal_host_mappings
    outcomes: list[object] = [None, None]

    def interrupting_seal(mappings, *args, **kwargs):
        if len(list(mappings)) == 0 and not entered.is_set():
            entered.set()
            assert interrupt_gate.wait(timeout=5.0)
            raise KeyboardInterrupt("injected between registration and backend call")
        return orig_seal(mappings, *args, **kwargs)

    @contextmanager
    def bypass_serialization(_handle):
        yield

    try:
        with monkeypatch.context() as patch:
            patch.setattr(task_interface_mod, "seal_host_mappings", interrupting_seal)
            patch.setattr(domain, "_release_scope", bypass_serialization)

            def caller(idx):
                try:
                    domain.release()
                    outcomes[idx] = "ok"
                except BaseException as exc:  # noqa: BLE001
                    outcomes[idx] = exc

            t0 = threading.Thread(target=caller, args=(0,))
            t0.start()
            assert entered.wait(timeout=5.0)
            attempt = domain._active_release_attempt
            assert attempt is not None
            orig_done = attempt.done
            t1_waiting = threading.Event()

            class _DoneProxy:
                def set(self):
                    orig_done.set()

                def wait(self, timeout=None):
                    t1_waiting.set()
                    return orig_done.wait(timeout=timeout)

            attempt.done = _DoneProxy()
            t1 = threading.Thread(target=caller, args=(1,))
            t1.start()
            assert t1_waiting.wait(timeout=5.0)
            interrupt_gate.set()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            assert not t0.is_alive() and not t1.is_alive()
            assert isinstance(outcomes[0], KeyboardInterrupt)
            assert isinstance(outcomes[1], KeyboardInterrupt)
            assert domain._active_release_attempt is None
            assert not domain.freed

        domain.release()
        assert domain.freed
        assert worker.live_domains == {}
    finally:
        interrupt_gate.set()
        worker.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_concurrent_release_interrupt_during_done_set_wakes_waiter_once(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    entered = threading.Event()
    release_gate = threading.Event()
    t1_waiting = threading.Event()
    orig_release_now = worker._release_domain_now
    backend_rounds = 0
    set_calls = 0
    outcomes: list[object] = [None, None]

    def gated_release_now(handle):
        nonlocal backend_rounds
        backend_rounds += 1
        entered.set()
        assert release_gate.wait(timeout=5.0)
        return orig_release_now(handle)

    @contextmanager
    def bypass_serialization(_handle):
        yield

    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_release_domain_now", gated_release_now)
            patch.setattr(domain, "_release_scope", bypass_serialization)

            def caller(idx):
                try:
                    domain.release()
                    outcomes[idx] = "ok"
                except BaseException as exc:  # noqa: BLE001
                    outcomes[idx] = exc

            t0 = threading.Thread(target=caller, args=(0,))
            t0.start()
            assert entered.wait(timeout=5.0)
            attempt = domain._active_release_attempt
            assert attempt is not None
            orig_done = attempt.done

            class _DoneProxy:
                def set(self):
                    nonlocal set_calls
                    set_calls += 1
                    if set_calls == 1:
                        raise KeyboardInterrupt("injected during attempt.done.set()")
                    orig_done.set()

                def wait(self, timeout=None):
                    t1_waiting.set()
                    return orig_done.wait(timeout=timeout)

            attempt.done = _DoneProxy()
            t1 = threading.Thread(target=caller, args=(1,))
            t1.start()
            assert t1_waiting.wait(timeout=5.0)
            release_gate.set()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            assert not t0.is_alive() and not t1.is_alive()
            assert isinstance(outcomes[0], KeyboardInterrupt)
            assert outcomes[1] == "ok"
            assert backend_rounds == 1
            assert set_calls == 2
            assert domain._active_release_attempt is None
            assert domain.freed
            assert worker.live_domains == {}
    finally:
        release_gate.set()
        worker.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_deferred_then_terminal_failure_clears_deferred_journal_entry(domain_worker, monkeypatch):
    worker, members = domain_worker
    failing = _retained(worker, members)
    other: list[CommDomainHandle] = []
    worker.run(
        worker.register(
            lambda orch, _args, _cfg: other.append(orch.allocate_domain(**_request(members, name="other"))), kind="orch"
        )
    )
    surviving = other[0]
    dw = worker._worker
    assert dw is not None
    mode = "defer"

    class _DeferThenTerminal:
        def control_release_domain(self, chip_idx, req_name):
            if mode == "defer":
                raise CommTeardownDeferred(f"chip {chip_idx} busy")
            if mode == "fail":
                raise RuntimeError("terminal second attempt")
            return dw.control_release_domain(chip_idx, req_name)

        def __getattr__(self, name):
            return getattr(dw, name)

    worker._expected_domain_debt = True
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", _DeferThenTerminal())
        with pytest.raises(CommTeardownDeferred):
            failing.release()
        assert worker._cleanup_journal.has_kind("domain-deferred")

        mode = "fail"
        with pytest.raises(RuntimeError, match="terminal second attempt"):
            failing.release()
        assert not worker._cleanup_journal.has_kind("domain-deferred")
        assert worker._cleanup_journal.has_kind("domain-retirement")

    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.close()
    assert surviving.freed


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_close_mixed_deferred_and_terminal_domains_fences_buffers_until_retry(domain_worker, monkeypatch):
    worker, members = domain_worker
    dom_a = _retained(worker, members)
    created: list[CommDomainHandle] = []
    worker.run(
        worker.register(
            lambda orch, _args, _cfg: created.append(
                orch.allocate_domain(**_request(members, name="dom_b", retain_after_run=True))
            ),
            kind="orch",
        )
    )
    dom_b = created[0]
    buf = worker.create_buffer(16)
    assert worker._buffers

    orig_release_now = worker._release_domain_now
    calls = {"dom_a": 0, "dom_b": 0}
    block_a = True
    b_attempts = 0

    def selective_release_now(handle):
        nonlocal b_attempts
        if handle is dom_a:
            calls["dom_a"] += 1
            if block_a:
                raise CommTeardownDeferred("dom_a busy")
        elif handle is dom_b:
            calls["dom_b"] += 1
            b_attempts += 1
            if b_attempts == 1:
                raise CommTeardownDeferred("dom_b busy")
            raise RuntimeError("dom_b terminal retry boom")
        return orig_release_now(handle)

    worker._expected_domain_debt = True
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_release_domain_now", selective_release_now)
        with pytest.raises(CommTeardownDeferred):
            dom_a.release()
        with pytest.raises(CommTeardownDeferred):
            dom_b.release()
        calls["dom_a"] = 0
        calls["dom_b"] = 0

        with pytest.raises(RuntimeError, match="dom_b terminal retry boom"):
            worker.close()
        assert calls["dom_a"] == 1
        assert calls["dom_b"] == 1
        assert worker._worker is not None and worker._buffers and buf is not None

        block_a = False
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert dom_a.freed
        assert not worker._buffers
        assert worker._worker is None and not worker._chip_pids and not worker._chip_shms


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_close_unreleased_retained_domain_deferral_preserves_buffers_until_retry(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    _ = worker.create_buffer(16)
    dw = worker._worker
    assert dw is not None
    defer = True

    class _DeferUnreleased:
        def control_release_domain(self, chip_idx, req_name):
            if defer:
                raise CommTeardownDeferred(f"chip {chip_idx} busy")
            return dw.control_release_domain(chip_idx, req_name)

        def __getattr__(self, name):
            return getattr(dw, name)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker", _DeferUnreleased())
        with pytest.raises(CommTeardownDeferred):
            worker.close()
        assert not domain.freed
        assert domain._release_deferred
        assert worker._worker is not None and worker._buffers and worker._chip_pids

        defer = False
        worker.close()
        assert domain.freed
        assert not domain._release_deferred
        assert not worker._buffers
        assert worker._worker is None and not worker._chip_pids and not worker._chip_shms


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_pending_release_completion_does_not_clobber_concurrent_deferral(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    release = _DeferredDomainRelease(worker._worker)
    release.deferred = False
    entered = threading.Event()
    proceed = threading.Event()
    orig_release = domain._release_fn
    assert orig_release is not None

    def delayed_pending_release(handle):
        orig_release(handle)
        entered.set()
        assert proceed.wait(timeout=5.0)

    run = worker.submit(worker.register(lambda orch, _args, _cfg: orch.get_domain(domain.name), kind="orch"))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", release)
            patch.setattr(domain, "_release_fn", delayed_pending_release)
            t = threading.Thread(target=domain.release)
            t.start()
            assert entered.wait(timeout=5.0)

            release.deferred = True
            with pytest.raises(CommTeardownDeferred):
                run.wait()
            assert domain._release_deferred

            proceed.set()
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert domain._release_deferred and not domain._release_complete and not domain.freed

            release.deferred = False
            domain.release()
            assert domain.freed and not domain._release_deferred
    finally:
        proceed.set()
        worker.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_split_collective_deferral_and_success_is_terminal(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    dw = worker._worker
    assert dw is not None

    class _SplitDeferralBackend:
        def control_release_domain(self, chip_idx, req_name):
            if chip_idx == members[0]:
                raise CommTeardownDeferred(f"chip {chip_idx} busy")

        def __getattr__(self, name):
            return getattr(dw, name)

    worker._expected_domain_debt = True
    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", _SplitDeferralBackend())
            with pytest.raises(RuntimeError, match="failed on 1/2 chips") as exc_info:
                domain.release()
            assert not isinstance(exc_info.value, CommTeardownDeferred)
        assert worker._comm_domain_error is not None
        assert not domain._release_deferred
    finally:
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
def test_l3_global_domain_handle_deferral_uses_retryable_journal(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    res = worker_mod._RunResources()
    res.retired = True
    handle = GlobalCommDomainHandle(
        name="global_dom",
        members=(worker_mod.GlobalDomainMember(0, 0, members[0], 0),),
        buffers=(),
        domain_id=domain.allocation_id,
        generation=1,
        mapping_size=domain.mapping_size,
        retain_after_run=True,
        _release_fn=lambda candidate: worker._release_global_domain_handle(candidate, res),
        _release_scope=worker._domain_release_scope,
    )
    defer = True
    worker._live_global_domains[handle.name] = handle

    def fake_free(candidate):
        if defer:
            raise CommTeardownDeferred("global peer busy")
        candidate._mark_freed()
        return True

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_free_domain_after_fence", fake_free)
        with pytest.raises(CommTeardownDeferred):
            worker._release_global_domain_handle(handle, res)
        assert worker._ordered_cleanup_error is None
        assert worker._cleanup_journal.has_kind("domain-deferred")
        assert handle._release_deferred

        defer = False
        handle.release()
        assert handle.freed
        assert not worker._cleanup_journal.has_kind("domain-deferred")
    worker.close()
