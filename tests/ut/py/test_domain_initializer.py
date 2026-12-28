# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import simpler.worker as worker_mod
from simpler import Worker, WorkerSpec
from simpler.buffer import AddressSpace
from simpler.orchestrator import _admit_task_submission
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import ChipCallable, CommBufferSpec, DataType, TaskArgs, TensorArgType


@pytest.fixture(params=["a5", "a2a3"])
def host_domain_worker(request, monkeypatch, native_host_memory):
    platform = request.param
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    try:
        worker.init()
        monkeypatch.setitem(worker._config, "platform", platform)
        monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
        mappings = [{}, {}]
        owners = {}
        allocations = []

        def dispatch(*, workers, request_shms, reply_shms, op, allocation_id):
            if op == "release":
                for chip in workers:
                    if allocation_id in mappings[chip]:
                        worker_mod._release_native_windows(
                            native, request_shms[chip].name, 1, domain_imports=mappings[chip]
                        )
                    owner = owners.pop((allocation_id, chip), None)
                    if owner is not None:
                        owner.close()
                        owner.unlink()
                return
            allocations.append(allocation_id)
            for chip in workers:
                request = request_shms[chip].buf
                identity, count, rank, size, buffer_count = worker_mod._DOMAIN_REQ_HEADER.unpack_from(request)
                assert identity == allocation_id and workers[rank] == chip and count == 2
                if allocation_id in worker._domain_buffer_pins:
                    worker_mod._allocate_native_windows(
                        native,
                        request_shms[chip].name,
                        reply_shms[chip].name,
                        1,
                        mailbox=True,
                        domain_imports=mappings[chip],
                    )
                    continue
                tail = worker_mod._DOMAIN_REQ_HEADER.size + buffer_count * 8 + count * 4
                name = worker_mod._read_shm_name(request, tail)
                owners[allocation_id, chip] = native_host_memory(name=name, size=size)
                base = 0x100000 * (chip + 1)
                response = reply_shms[chip].buf
                worker_mod._DOMAIN_REPLY_HEADER.pack_into(response, 0, 1, base + size, base, size, buffer_count)
                struct.pack_into("<2Q", response, worker_mod._DOMAIN_REPLY_HEADER.size, base, base + 64)

        imports = []

        def allocate(_comm, _id, _ranks, rank, size, _commit, *, host_window_bases, **_kwargs):
            imports.append(tuple(ctypes.string_at(addr + 64, 1) if addr else None for addr in host_window_bases))
            if not host_window_bases[rank]:
                # Native abort is required even when the local import failed.
                ctypes.c_uint64.from_address(_commit).value = 1
                raise RuntimeError("initialization failed")
            base = 0x100000 * (rank + 1)
            return base + size, base, size

        native = SimpleNamespace(
            comm_alloc_domain_windows=allocate,
            comm_query_domain_fabric_handle=lambda *_: None,
            comm_abort_domain_windows=lambda *_: None,
            comm_release_domain_windows=lambda *_: None,
        )
        monkeypatch.setattr(worker, "_dispatch_control_domain", dispatch)
        config = dict(
            name="engram",
            members=[0, 1],
            window_size=4096,
            buffers=[CommBufferSpec("prefix", "uint8", 64, 64), CommBufferSpec("table", "uint8", 64, 64)],
            memory_source=AddressSpace.HOST,
            retain_after_run=True,
        )
        yield SimpleNamespace(
            worker=worker, request=config, owners=owners, allocations=allocations, imports=imports, mappings=mappings
        )
    finally:
        worker.close()


@pytest.mark.parametrize("async_engine", [False, True])
def test_borrowed_host_windows(host_domain_worker, async_engine):
    env = host_domain_worker
    worker = env.worker
    a5 = worker._config["platform"] == "a5"
    windows = {i: worker.create_buffer(192) for i in (0, 1)}
    for i, source in windows.items():
        with source.host_view() as view:
            view[:] = bytes([i + 1]) * len(view)
    replacement = worker.create_buffer(192)
    members = [0, 1] if async_engine and a5 else [1, 0]
    engines = ("urma" if a5 else "sdma",) if async_engine else ()
    request = dict(env.request, members=members, window_size=None, window_buffers=windows, workspace_engines=engines)
    seen = []

    def model(orch, *_):
        if not seen:
            domain = orch.allocate_domain(**request)
            seen.append(domain)
        else:
            domain = orch.get_or_allocate_domain(**dict(request, window_buffers=dict(reversed(windows.items()))))
            assert domain is seen[0]
            seen.append(domain)
            for other in ({0: replacement, 1: windows[1]}, {0: windows[1], 1: windows[0]}):
                with pytest.raises(ValueError, match="configuration differs: window_buffers"):
                    orch.get_or_allocate_domain(**dict(request, window_buffers=other))
        for rank, chip in enumerate(members):
            assert domain.local_context(rank).actual_window_size == 192
            with domain.member(rank).buffers["table"].shm.buf as view:
                assert view[64:128] == bytes([chip + 1]) * 64
                view[-1] = 42
        if len(seen) == 2:
            domain.release()
            assert domain.released and not domain.freed
            with pytest.raises(BufferError):
                windows[0].close()

    entry = worker.register(model, kind="orch")
    worker.run(entry)
    for close in (lambda: worker.release_buffer(windows[0]), windows[0].close, windows[0].shm.unlink):
        with pytest.raises(BufferError):
            close()
    worker.run(entry)
    assert len(env.allocations) == 1 and not env.owners
    both = a5 != async_engine
    assert env.imports == [
        tuple(bytes([chip + 1]) if both or i == rank else None for i, chip in enumerate(members)) for rank in range(2)
    ]
    assert seen[0].freed and not any(env.mappings)
    for source in windows.values():
        with source.host_view() as view:
            assert view[-1] == 42
        worker.release_buffer(source)


def test_two_domains_borrow_same_buffers(host_domain_worker):
    env = host_domain_worker
    worker = env.worker
    windows = {i: worker.create_buffer(4096) for i in range(2)}
    source = windows[0]
    with source.host_view() as view:
        view[64] = 42

    def model(orch, *_):
        first = orch.allocate_domain(**env.request, window_buffers=windows)
        orch.allocate_domain(**dict(env.request, name="second"), window_buffers=windows)
        first.release()
        assert first.released and not first.freed
        with pytest.raises(BufferError, match="engram.*second"):
            source.close()

    worker.run(worker.register(model, kind="orch"))
    with pytest.raises(BufferError, match=f"Host Buffer {source.identity.buffer_id}.*second") as error:
        worker.release_buffer(source)
    assert "engram" not in str(error.value)
    worker.live_domains["second"].release()
    with source.host_view() as view:
        assert view[64] == 42
    for buffer in windows.values():
        worker.release_buffer(buffer)


@pytest.mark.skipif(sys.platform != "linux", reason="Direct MPI Host FD staging requires Linux")
def test_borrowed_window_fd_transfer_failure(host_domain_worker, monkeypatch):
    env = host_domain_worker
    worker = env.worker
    windows = {i: worker._new_mpi_host_buffer(4096) for i in range(2)}
    sent, returned = [], []

    def control(chip, command, data):
        if command == ControlName.RELEASE_HOST_FD:
            returned.append(chip)
            return
        assert command == ControlName.IMPORT_HOST_FD
        sent.append(chip)
        if chip == 1:
            raise OSError("send failed")

    def model(orch, *_):
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", SimpleNamespace(local_host_control=control))
            patch.setattr(worker, "_mpi_host_links", {i: buf.shm for i, buf in windows.items()})
            orch.allocate_domain(**env.request, window_buffers=windows)

    with pytest.raises(RuntimeError, match="Host FD transfer to L2 1.*source rank.*send failed"):
        worker.run(worker.register(model, kind="orch"))
    assert sent[0] == 0 and sent[-1] == 1 and returned == sent[::-1]
    assert not env.allocations and not worker._domain_buffer_pins
    for buffer in windows.values():
        worker.release_buffer(buffer)


def test_borrowed_window_import_failure(host_domain_worker, monkeypatch):
    env = host_domain_worker
    worker = env.worker
    windows = {i: worker.create_buffer(4096) for i in range(2)}
    original = worker_mod._import_host_window

    def fail(slot, size, imports):
        if env.imports and slot[0].rstrip(b"\0") == windows[1].body:
            raise OSError("mmap failed")
        return original(slot, size, imports)

    def model(orch, *_):
        orch.allocate_domain(**env.request, window_buffers=windows)

    monkeypatch.setattr(worker_mod, "_import_host_window", fail)
    with pytest.raises(RuntimeError, match="Host window import failed on L2 1.*source rank 1.*OSError: mmap failed"):
        worker.run(worker.register(model, kind="orch"))
    assert len(env.imports) == 2 and env.imports[1][1] is None
    assert not any(env.mappings) and not worker._domain_buffer_pins and not worker.live_domains
    for buffer in windows.values():
        worker.release_buffer(buffer)


@pytest.mark.parametrize("lost_reply", [False, True])
def test_borrowed_window_partial_failure(host_domain_worker, monkeypatch, lost_reply):
    env = host_domain_worker
    worker = env.worker
    windows = {i: worker.create_buffer(4096) for i in range(2)}
    dispatch = worker._dispatch_control_domain
    releases = []
    handles = []
    with windows[1].host_view() as view:
        view[64] = 42

    def fail(**kwargs):
        dispatch(**kwargs)
        if kwargs["op"] == "release":
            releases.append(kwargs["workers"])
            return
        response = kwargs["reply_shms"][1].buf
        assert all(env.mappings) and env.imports[1][1] == b"*"
        handles.append(worker._live_domains["engram"])
        if not lost_reply:
            env.mappings[1].pop(kwargs["allocation_id"]).close()
        struct.pack_into("<Q", response, 0, 0 if lost_reply else worker_mod._DOMAIN_REPLY_REJECTED)
        raise RuntimeError("rank 1 allocation failed")

    def allocate(orch, *_):
        orch.allocate_domain(**env.request, window_buffers=windows)

    entry = worker.register(allocate, kind="orch")
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_dispatch_control_domain", fail)
        with pytest.raises(RuntimeError, match="rank 1 allocation failed"):
            worker.run(entry)
    assert releases == [(0,)] and not env.mappings[0]
    if lost_reply:
        assert not handles[0].freed and not worker.live_domains and env.mappings[1]
        for source in windows.values():
            with pytest.raises(BufferError):
                source.close()
            with pytest.raises(BufferError):
                worker.release_buffer(source)
        pins = worker._domain_buffer_pins[handles[0].allocation_id]
        unpin = pins.close
        pids = tuple(worker._chip_pids)
        assert len(pids) == 2

        def after_exit():
            assert all(not os.path.exists(f"/proc/{pid}") for pid in pids)
            env.mappings[1].pop(handles[0].allocation_id).close()
            unpin()

        monkeypatch.setattr(pins, "close", after_exit)
        worker.close()
        assert not any(env.mappings) and all(source.closed for source in windows.values())
        return
    assert not worker._domain_buffer_pins
    worker.run(entry)
    handle = worker.live_domains["engram"]
    assert env.imports[-1][1] == b"*"
    mark = type(handle)._mark_freed

    published = threading.Event()
    closing = threading.Event()

    def publish(domain):
        with pytest.raises(BufferError):
            windows[0].close()
        mark(domain)
        published.set()
        assert closing.wait(5)

    def close_after_publication():
        assert published.wait(5) and handle.freed
        closing.set()
        windows[0].close()

    monkeypatch.setattr(type(handle), "_mark_freed", publish)
    with ThreadPoolExecutor(1) as pool:
        closer = pool.submit(close_after_publication)
        handle.release()
        closer.result()
    worker.release_buffer(windows[1])


def test_invalid_window_buffers(host_domain_worker):
    env = host_domain_worker
    worker = env.worker
    original = worker.create_buffer(4096)
    closed = worker.create_buffer(4096)
    worker.release_buffer(closed)
    windows = {0: original, 1: worker.create_buffer(4096)}
    other = worker.create_buffer(128)
    unaligned = {i: worker.create_buffer(129) for i in (0, 1)}

    def model(orch, *_):
        for sources, size, error in (
            ({0: original, 1: original}, None, "distinct Buffers"),
            ({0: other, 1: original}, None, "equal nbytes"),
            (unaligned, None, "window_size must be a multiple of 64 bytes"),
            (windows, 128, "matching window_size"),
        ):
            with pytest.raises(ValueError, match=error):
                orch.allocate_domain(**dict(env.request, window_buffers=sources, window_size=size))
        for change in (
            dict(window_buffers={0: original}),
            dict(window_buffers={**windows, 2: other}),
            dict(window_buffers={0: closed, 1: original}),
            dict(window_buffers={0: foreign, 1: original}),
            dict(buffers=[CommBufferSpec("large", "uint8", 8192, 8192)]),
            dict(initializer=_fill),
            dict(bindings={}),
            dict(memory_source=AddressSpace.DEVICE),
        ):
            with pytest.raises(ValueError):
                orch.allocate_domain(**(env.request | {"window_buffers": windows} | change))

    with Worker(WorkerSpec(2, device_id=0), platform="a2a3sim") as other_worker:
        other_worker.init()
        foreign = other_worker.create_buffer(4096)
        worker.run(worker.register(model, kind="orch"))
    assert not env.allocations and not worker._domain_buffer_pins


def _fill(domain):
    offset, nbytes = domain.buffer_range("table")
    for rank in range(2):
        with domain.member(rank).buffers["table"].shm.buf[offset : offset + nbytes] as view:
            view[:] = bytes([rank + 17]) * nbytes


@pytest.mark.parametrize("retained", [False, True], ids=["initializer", "retained"])
def test_close_drains_admitted_host_access(host_domain_worker, retained):
    env = host_domain_worker
    worker = env.worker
    entered = threading.Event()
    domains = []

    def access(domain):
        domains.append(domain)
        entered.set()
        with worker._hierarchical_start_cv:
            assert worker._hierarchical_start_cv.wait_for(
                lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
            )
        _fill(domain)

    if retained:
        worker.run(worker.register(lambda orch, *_: orch.allocate_domain(**env.request), kind="orch"))

    def model(orch, *_):
        if retained:
            access(orch.get_domain("engram"))
        else:
            orch.allocate_domain(**env.request, initializer=access)

    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(worker.run, worker.register(model, kind="orch"))
        assert entered.wait(10)
        worker.close()
        run.result(timeout=10)
    assert domains[0].freed and not env.owners


@pytest.mark.parametrize("writing", [True, False], ids=["write", "read"])
def test_host_window_rejects_device_copy(host_domain_worker, monkeypatch, writing):
    env = host_domain_worker

    def unexpected_copy(*_):
        pytest.fail("Host window reached the native device copy")

    def model(orch, *_):
        domain = orch.allocate_domain(**env.request)
        window = domain.member(0).buffers["table"]
        staging = env.worker.create_buffer(64)
        with monkeypatch.context() as patch:
            native_type = type(env.worker._worker)
            patch.setattr(native_type, "copy_to", unexpected_copy)
            patch.setattr(native_type, "copy_from", unexpected_copy)
            patch.setattr(window, "shm", None)
            if writing:
                with pytest.raises(ValueError, match=r"Buffer\.shm\.buf"):
                    orch.copy_to_domain(domain, 0, b"test", buffer="table")
                with pytest.raises(ValueError, match=r"Buffer\.shm\.buf"):
                    env.worker.copy_to(window, staging)
            else:
                with pytest.raises(ValueError, match=r"Buffer\.shm\.buf"):
                    orch.copy_from_domain(domain, 0, 4, buffer="table")
                with pytest.raises(ValueError, match=r"Buffer\.shm\.buf"):
                    env.worker.copy_from(staging, window)

    env.worker.run(env.worker.register(model, kind="orch"))


@pytest.mark.parametrize("api", ["allocate_domain", "get_or_allocate_domain"])
def test_initializer_once_per_domain_instance(host_domain_worker, api):
    env = host_domain_worker
    initialized, seen = [], []

    def initialize(domain):
        assert len(domain.contexts) == 2 and len(domain._host_mappings) == 2
        _fill(domain)
        initialized.append(domain)

    def model(orch, _args, _config):
        create = getattr(orch, api) if not seen else orch.get_or_allocate_domain
        domain = create(**env.request, initializer=initialize)
        seen.append(domain)
        assert bytes(env.owners[domain.allocation_id, 1].buf[64:128]) == bytes([18]) * 64
        assert orch.get_domain("engram") is domain
        _admit_task_submission(env.worker)

    model_entry = env.worker.register(model, kind="orch")
    for _ in range(3):
        env.worker.run(model_entry)
    assert initialized == [seen[0]]
    assert all(domain is seen[0] for domain in seen)
    seen[0].release()
    seen.clear()
    env.worker.run(model_entry)
    assert len(initialized) == 2 and initialized[0] is not initialized[1]


def test_initializer_is_not_retained_or_compared_on_reuse(host_domain_worker):
    env = host_domain_worker

    class Loader:
        def __call__(self, domain):
            _fill(domain)

    loader = Loader()
    reference = weakref.ref(loader)
    env.worker.run(
        env.worker.register(
            lambda orch, *_: orch.get_or_allocate_domain(**env.request, initializer=reference()), kind="orch"
        )
    )
    del loader
    assert reference() is None

    def unexpected(_domain):
        pytest.fail("reuse must not invoke a replacement initializer")

    env.worker.run(
        env.worker.register(
            lambda orch, *_: orch.get_or_allocate_domain(**env.request, initializer=unexpected), kind="orch"
        )
    )
    env.worker.run(env.worker.register(lambda orch, *_: orch.get_or_allocate_domain(**env.request), kind="orch"))


def test_initializer_does_not_backfill_existing_domain(host_domain_worker):
    env = host_domain_worker
    env.worker.run(env.worker.register(lambda orch, *_: orch.allocate_domain(**env.request), kind="orch"))
    env.worker.run(
        env.worker.register(
            lambda orch, *_: orch.get_or_allocate_domain(
                **env.request, initializer=lambda _: pytest.fail("existing domain")
            ),
            kind="orch",
        )
    )


@pytest.mark.parametrize("api", ["allocate_domain", "get_or_allocate_domain"])
def test_initializer_failure_rolls_back_all_ranks(host_domain_worker, api):
    env = host_domain_worker
    saved = []

    def fail(domain):
        saved.append(domain)
        _fill(domain)
        raise ValueError("checkpoint truncated")

    with pytest.raises(ValueError, match="checkpoint truncated"):
        env.worker.run(
            env.worker.register(lambda orch, *_: getattr(orch, api)(**env.request, initializer=fail), kind="orch")
        )
    assert saved[0].freed and saved[0].released
    assert not env.owners and "engram" not in env.worker.live_domains
    env.worker.run(
        env.worker.register(lambda orch, *_: orch.get_or_allocate_domain(**env.request, initializer=_fill), kind="orch")
    )
    assert len(env.allocations) == 2


@pytest.mark.parametrize(
    "operation",
    [
        "lookup",
        "reuse",
        "release",
        "context",
        "submit",
        "run",
        "register",
        "unregister",
        "control",
        "scope_begin",
        "scope_end",
        "scope",
        "alloc",
        "shared_alloc",
        "submit_next_level",
        "submit_next_level_group",
        "submit_sub",
        "submit_sub_group",
    ],
)
def test_initializer_reentry_is_rejected_without_breaking_fill(host_domain_worker, operation):
    env = host_domain_worker
    entry = env.worker.register(lambda *_: None, kind="orch")

    def model(orch, *_):
        def initialize(domain):
            actions = {
                "lookup": lambda: orch.get_domain("engram"),
                "reuse": lambda: orch.get_or_allocate_domain(**env.request),
                "release": domain.release,
                "context": lambda: domain.device_context(0),
                "submit": lambda: _admit_task_submission(env.worker),
                "run": lambda: env.worker.run(entry),
                "register": lambda: env.worker.register(lambda *_: None, kind="orch"),
                "unregister": lambda: env.worker.unregister(entry),
                "control": lambda: orch.alloc_child_tensor(0, (64,), DataType.UINT8),
                "scope_begin": orch.scope_begin,
                "scope_end": orch.scope_end,
                "scope": lambda: orch.scope().__enter__(),
                "alloc": lambda: orch.alloc([64], DataType.UINT8),
                "shared_alloc": lambda: env.worker.alloc_shared_tensor((64,), DataType.UINT8),
                "submit_next_level": lambda: orch.submit_next_level(None, TaskArgs(), worker=0),
                "submit_next_level_group": lambda: orch.submit_next_level_group(None, [TaskArgs()], workers=[0]),
                "submit_sub": lambda: orch.submit_sub(None),
                "submit_sub_group": lambda: orch.submit_sub_group(None, [TaskArgs()]),
            }
            with pytest.raises(RuntimeError, match="initializ"):
                actions[operation]()
            _fill(domain)

        orch.get_or_allocate_domain(**env.request, initializer=initialize)

    env.worker.run(env.worker.register(model, kind="orch"))


@pytest.mark.parametrize("bad", [False, 123, object()])
def test_initializer_type_is_checked_before_allocation(host_domain_worker, bad):
    env = host_domain_worker
    with pytest.raises(TypeError, match="initializer"):
        env.worker.run(
            env.worker.register(
                lambda orch, *_: orch.get_or_allocate_domain(**env.request, initializer=bad), kind="orch"
            )
        )
    assert not env.allocations


def test_initializer_rejects_device_source_before_allocation(host_domain_worker):
    env = host_domain_worker
    request = dict(env.request, memory_source=AddressSpace.DEVICE)
    with pytest.raises(ValueError, match="Host-source"):
        env.worker.run(
            env.worker.register(lambda orch, *_: orch.allocate_domain(**request, initializer=_fill), kind="orch")
        )
    assert not env.allocations


def test_initializer_must_complete_synchronously(host_domain_worker):
    env = host_domain_worker

    async def asynchronous(_domain):
        pass

    with pytest.raises(TypeError, match="synchronous"):
        env.worker.run(
            env.worker.register(
                lambda orch, *_: orch.allocate_domain(**env.request, initializer=asynchronous), kind="orch"
            )
        )
    assert not env.allocations


@pytest.mark.parametrize("operation", ["submit", "shared_alloc"])
def test_caught_initializer_failure_cannot_continue(host_domain_worker, operation):
    env = host_domain_worker

    def model(orch, *_):
        def fail(_domain):
            raise ValueError("broken loader")

        with pytest.raises(ValueError, match="broken loader"):
            orch.allocate_domain(**env.request, initializer=fail)
        with pytest.raises(RuntimeError, match="initializ"):
            if operation == "submit":
                _admit_task_submission(env.worker)
            else:
                env.worker.alloc_shared_tensor((64,), DataType.UINT8)

    env.worker.run(env.worker.register(model, kind="orch"))
    assert not env.owners


@pytest.mark.parametrize("caught", [False, True])
def test_failed_initializer_keeps_live_export_owned(host_domain_worker, caught):
    env = host_domain_worker
    saved, views = [], []

    def fail(domain):
        saved.append(domain)
        views.append(domain.member(0).buffers["table"].shm.buf)
        raise ValueError("loader failed with a live view")

    def model(orch, *_):
        if caught:
            with pytest.raises(ValueError, match="loader failed"):
                orch.get_or_allocate_domain(**env.request, initializer=fail)
            with pytest.raises(RuntimeError, match="initializ"):
                orch.get_domain("engram")
        else:
            orch.get_or_allocate_domain(**env.request, initializer=fail)

    try:
        with pytest.raises((ValueError, BufferError, RuntimeError)) as error:
            env.worker.run(env.worker.register(model, kind="orch"))
        assert "loader failed" in str(error.value) or "export" in str(error.value)
        domain = saved[0]
        assert not domain.freed and not domain.released
        assert env.worker._live_domains["engram"] is domain and len(env.owners) == 2
        assert "engram" not in env.worker.live_domains
        with pytest.raises(RuntimeError, match="initialization failed"):
            domain.member(0)
        assert bytes(views[0][:4]) == bytes(4)
    finally:
        for view in views:
            view.release()
        views.clear()
    env.worker.close()
    assert domain.freed and not env.owners


def test_initializer_return_value_failure_rolls_back(host_domain_worker):
    env = host_domain_worker
    with pytest.raises(TypeError, match="return None"):
        env.worker.run(
            env.worker.register(
                lambda orch, *_: orch.allocate_domain(**env.request, initializer=lambda _: 1), kind="orch"
            )
        )
    assert not env.owners


def test_initializer_not_called_for_configuration_mismatch(host_domain_worker):
    env = host_domain_worker
    env.worker.run(
        env.worker.register(lambda orch, *_: orch.get_or_allocate_domain(**env.request, initializer=_fill), kind="orch")
    )
    with pytest.raises(ValueError, match="configuration differs"):
        env.worker.run(
            env.worker.register(
                lambda orch, *_: orch.get_or_allocate_domain(
                    **dict(env.request, window_size=8192), initializer=lambda _: pytest.fail("configuration mismatch")
                ),
                kind="orch",
            )
        )
    assert len(env.allocations) == 1


def test_nonretained_domain_initializes_on_each_creation(host_domain_worker):
    env = host_domain_worker
    calls = []
    request = dict(env.request, retain_after_run=False)
    entry_point = env.worker.register(
        lambda orch, *_: orch.get_or_allocate_domain(
            **request, initializer=lambda domain: calls.append(domain.domain_id)
        ),
        kind="orch",
    )
    for _ in range(2):
        env.worker.run(entry_point)
        assert not env.owners
    assert len(calls) == 2 and calls[0] != calls[1]


@pytest.mark.parametrize("caught", [False, True])
def test_initializer_cannot_release_buffer_before_serializer(host_domain_worker, monkeypatch, caught):
    env = host_domain_worker
    buffer = env.worker.create_buffer(64)

    def check_release():
        def unexpected_lock():
            pytest.fail("initializer buffer release reached the already-held serializer")

        with monkeypatch.context() as patch:
            patch.setattr(env.worker._submit_mu, "exclusive", unexpected_lock)
            with pytest.raises(RuntimeError, match="initializ"):
                env.worker.release_buffer(buffer)
        assert not buffer.closed

    def model(orch, *_):
        def initialize(domain):
            if caught:
                raise ValueError("broken loader")
            check_release()
            _fill(domain)

        if caught:
            with pytest.raises(ValueError, match="broken loader"):
                orch.allocate_domain(**env.request, initializer=initialize)
            check_release()
        else:
            orch.allocate_domain(**env.request, initializer=initialize)

    env.worker.run(env.worker.register(model, kind="orch"))
    env.worker.release_buffer(buffer)
    assert buffer.closed


@pytest.mark.parametrize("as_array", [False, True], ids=["memoryview", "numpy"])
def test_initializer_returned_export_does_not_block_rollback(host_domain_worker, as_array):
    env = host_domain_worker
    references = []

    def bad_result(domain):
        view = domain.member(0).buffers["table"].shm.buf
        result = np.frombuffer(view, dtype=np.uint8) if as_array else view
        references.append(weakref.ref(result))
        return result

    with pytest.raises(TypeError, match="return None") as caught:
        env.worker.run(
            env.worker.register(
                lambda orch, *_: orch.allocate_domain(**env.request, initializer=bad_result), kind="orch"
            )
        )
    try:
        # Retain the exception to prove runtime-owned traceback locals cannot pin the export.
        released = references[0]() is None
        assert released
        assert not env.owners and not env.worker.live_domains
        env.worker.run(
            env.worker.register(lambda orch, *_: orch.allocate_domain(**env.request, initializer=_fill), kind="orch")
        )
    finally:
        traceback.clear_frames(caught.value.__traceback__)


def test_initializer_submits_domain_tensor_in_same_orchestration(host_domain_worker, monkeypatch):
    env = host_domain_worker
    # The host registry is real; intercept device installation and the final native submit.
    monkeypatch.setattr(
        type(env.worker._worker), "broadcast_control_all", lambda *args, **kwargs: [SimpleNamespace(ok=True)]
    )
    entry = env.worker.register(ChipCallable.build(signature=[], func_name="consume_table", binary=b"x", children=[]))
    calls, initialized = [], []

    def initialize(domain):
        _fill(domain)
        initialized.append(domain.domain_id)

    def model(orch, *_):
        domain = orch.get_or_allocate_domain(**env.request, initializer=initialize)
        buffer = domain.member(1).buffers["table"]
        args = TaskArgs()
        args.add_tensor(buffer.tensor((64,), DataType.UINT8), TensorArgType.INPUT)

        def native_submit(*call):
            assert bytes(env.owners[domain.allocation_id, 1].buf[64:128]) == bytes([18]) * 64
            submitted = call[3]
            assert submitted.tensor(0).buffer == buffer.to_descriptor()
            assert submitted.tensor(0).byte_offset == 0
            assert tuple(submitted.tensor(0).shapes) == (64,)
            assert submitted.tag(0) == TensorArgType.INPUT
            calls.append(call)

        with monkeypatch.context() as patch:
            patch.setattr(orch, "_o", SimpleNamespace(submit_next_level=native_submit))
            orch.submit_next_level(entry, args, worker=1)

    model_entry = env.worker.register(model, kind="orch")
    for _ in range(2):
        env.worker.run(model_entry)
    assert len(initialized) == 1 and len(calls) == 2
    for call in calls:
        assert call[0] == entry.digest
        assert call[1:3] == ("CHIP_CALLABLE", "LOCAL_CHIP")
        assert call[5] == 1
