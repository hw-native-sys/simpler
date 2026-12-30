# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""SubWorker domain controls with CPU storage in place of ACL and MPI."""

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import _task_interface as native
import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer import MappedArgs, wrap_device_malloc
from simpler.buffer_export import BufferImportError, _AllocationInfo
from simpler.comm_domain import CommDomainRef
from simpler.mpi_direct_runtime import _execute_subworker_task
from simpler.orchestrator import Orchestrator, _callback_run
from simpler.remote_l3_protocol import ControlName, DomainContextBinding, RemoteTaskArgsWire
from simpler.subworker_domain import owner_control
from simpler.subworker_windows import SubWorkerDomains, header, pack_export, unpack_header
from simpler.task_interface import CommTeardownDeferred, TaskArgs, _remote_sidecar_for
from simpler.worker import _Lifecycle, _RunResources


@pytest.fixture
def tree(monkeypatch, request):
    ids = getattr(request, "param", (3, 7))
    children = [WorkerSpec(3, worker_id=i, children=[WorkerSpec(2, device_id=i)]) for i in ids]
    children += [WorkerSpec(kind="sub", worker_id=i) for i in reversed(ids)]
    root = Worker(WorkerSpec(4, children=children), transport="mpi", platform="a5")
    owners = [
        Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=i)]), platform="a5", transport="mailbox") for i in ids
    ]
    exports = []
    buffers = []
    for i, owner in enumerate(owners):
        monkeypatch.setattr(owner, "_lifecycle", _Lifecycle.READY)
        monkeypatch.setattr(owner, "_vmm_request", Mock())
        size = (128, 129)[i] if len(ids) == 2 else (128, 127, 130)[i]
        buf = wrap_device_malloc(4096, size, owner._owner_instance_id, 1)
        buffers.append(buf)
        owner._record_device_alloc(buf)
        owner._vmm_buffers[buf.identity] = _AllocationInfo(
            4096, 0, 4096, owner.topology.workers[0].device_id, superpod_id=2, fabric_handle=bytes([i]) * 128
        )
        exports.append(owner.export_buffer(buf))
    members = root.topology.subworkers
    windows = dict(zip(members, exports))
    tables = {root._subworker_slot(node.worker_id): SubWorkerDomains() for node in members}
    active = {}
    writes = []
    events = []

    def import_window(device, fabric, size, token):
        assert token not in active
        active[token] = len(active) + 1
        return active[token]

    def unmap(handle):
        key = next(k for k, v in active.items() if v == handle)
        del active[key]

    def sub_request(slot, command, data):
        if command == ControlName.BORROW_L3_DEVICE_EXPORT:
            if not unpack_header(data)[1]:
                events.append(("return", slot))
                assert not active
            return owner_control(owners[slot], data)
        assert command == ControlName.SUB_DOMAIN
        events.append(("map" if unpack_header(data)[1] else "unmap", slot))
        try:
            tables[slot].control(data)
        except RuntimeError as error:
            # A completed MPI control error is distinct from a disconnected transport.
            raise native._DeviceLeaseRejected(str(error)) from error

    monkeypatch.setattr(native, "_bind_fabric_device", lambda device: Mock())
    monkeypatch.setattr(native, "_fabric_import_device", lambda pod: 3)
    monkeypatch.setattr(native, "_buffer_import_fabric", import_window)
    monkeypatch.setattr(native, "_buffer_close_vmm", unmap)
    monkeypatch.setattr(native, "_buffer_fabric_put", lambda *args: writes.append(args))
    monkeypatch.setattr(root, "_worker", SimpleNamespace(remote_domain_control=sub_request))
    monkeypatch.setattr(root, "_lifecycle", _Lifecycle.READY)
    resources = _RunResources()
    root._building_run_resources = resources
    with _callback_run(1, root):
        yield SimpleNamespace(
            root=root,
            members=members,
            owners=owners,
            tables=tables,
            exports=exports,
            buffers=buffers,
            windows=windows,
            events=events,
            writes=writes,
            active=active,
            resources=resources,
            orch=Orchestrator(Mock(), root),
            request=dict(name="kv", members=members, window_buffers=windows, retain_after_run=True),
        )
    root._building_run_resources = None


def test_rank_order_and_stale_bindings(tree):
    domain = tree.orch.allocate_domain(**tree.request)
    assert domain.workers == (7, 3)
    assert [member.global_device_rank for member in domain.members] == [0, 1]
    assert tree.orch.get_or_allocate_domain(**tree.request) is domain
    assert len(tree.active) == 4
    assert domain.requested_window_size == 128
    with pytest.raises(ValueError, match="batch_put"):
        tree.orch.copy_to_domain(domain, 0, b"data")
    with pytest.raises(ValueError, match="batch_put"):
        tree.orch.copy_from_domain(domain, 0, 4)
    for owner, exported in zip(tree.owners, tree.exports):
        with pytest.raises(BufferError, match="consumers"):
            owner.release_export(exported)
        with pytest.raises(RuntimeError, match="external"):
            owner.close()
        tokens = owner._buffer_exports[exported.token].domain_consumers[domain.ref]
        assert len(tokens) == 2 and exported.token not in tokens
    with pytest.raises(ValueError, match="differs"):
        tree.orch.get_or_allocate_domain(**{**tree.request, "members": tree.members[::-1]})
    other = dict(tree.windows)
    other[tree.members[0]] = replace(tree.exports[0], token=123)
    with pytest.raises(ValueError, match="differs at window_buffers"):
        tree.orch.get_or_allocate_domain(**{**tree.request, "window_buffers": other})
    task = TaskArgs()
    task.add_domain_context(domain, 0)
    sidecar = _remote_sidecar_for(task)
    assert sidecar is not None
    bindings = sidecar.domain_contexts
    tree.orch._bind_sub_domains(bindings, 3)
    config = domain._config
    domain._config = replace(config, topology=())
    with pytest.raises(ValueError, match="misdirected"):
        tree.orch._bind_sub_domains(bindings, 3)
    domain._config = config
    with pytest.raises(ValueError, match="misdirected"):
        tree.orch._bind_sub_domains(bindings, 2)
    with pytest.raises(ValueError, match="directed"):
        tree.orch._bind_sub_domains(bindings, None)
    with pytest.raises(ValueError, match="stale"):
        tree.orch._bind_sub_domains([replace(bindings[0], generation=2)], 3)
    tree.orch.release_domain(domain)
    with pytest.raises(ValueError, match="stale"):
        tree.orch._bind_sub_domains(bindings, 3)
    assert not domain.freed and len(tree.active) == 4
    tree.root._retire_run_domains(tree.resources)
    assert domain.freed and not tree.active
    for owner, exported in zip(tree.owners, tree.exports):
        owner.release_export(exported)


def test_wrong_members_and_unsupported_backend(tree):
    for members in (tree.members * 2, (tree.members[0], tree.root.topology.workers[0]), (tree.members[0], 1)):
        with pytest.raises(ValueError):
            tree.orch.allocate_domain(**{**tree.request, "members": members})
    with pytest.raises(ValueError):
        tree.orch.allocate_domain(**tree.request, workspace_engines=["rdma"])
    mutable = replace(tree.exports[0], fabric_handle=bytearray(128))
    with pytest.raises(TypeError, match="immutable"):
        tree.orch.allocate_domain(**{**tree.request, "window_buffers": {**tree.windows, tree.members[0]: mutable}})
    session = tree.root._mpi_direct_session
    tree.root._mpi_direct_session = None
    with pytest.raises(ValueError, match="Direct MPI"):
        tree.orch.allocate_domain(**tree.request)
    tree.root._mpi_direct_session = session
    tree.root._config["platform"] = "a2a3"
    with pytest.raises(ValueError, match="A5"):
        tree.orch.allocate_domain(**tree.request)
    assert not tree.events


def test_real_owner_checks_identity_and_refuses_second_domain(tree):
    owner, foreign = tree.owners
    export = tree.exports[0]
    ref = CommDomainRef(b"12345678", 1, 1)
    data = header(ref, 2) + pack_export(export)
    with pytest.raises(ValueError, match="owned"):
        owner_control(foreign, data)
    for changed in (replace(export, token=17), replace(export, mapping_bytes=2048)):
        with pytest.raises(ValueError, match="confirmed"):
            owner_control(owner, header(ref, 2) + pack_export(changed))
    assert owner_control(owner, data) == owner_control(owner, data)
    with pytest.raises(BufferError, match="already borrowed"):
        owner_control(owner, header(replace(ref, generation=2), 2) + pack_export(export))
    second = owner.export_buffer(tree.buffers[0])
    with pytest.raises(BufferError, match="already borrowed"):
        owner_control(owner, header(replace(ref, domain_id=2), 2) + pack_export(second))
    owner.release_export(second)
    owner_control(owner, header(ref, 0) + pack_export(export))
    owner.release_export(export)
    with pytest.raises(ValueError, match="confirmed"):
        owner_control(owner, data)


def test_batch_atomic_validation_and_callback_scope(tree, monkeypatch):
    domain = tree.orch.allocate_domain(**tree.request)
    ref = domain.ref
    binding = DomainContextBinding(ref.owner_instance_id, ref.domain_id, ref.generation, 0, 1)
    wire = RemoteTaskArgsWire(
        tensors=(), remote_desc=(), scalars=(77, 0), inline_payload=b"", domain_contexts=(binding,)
    )
    captured = []

    def transfer(args):
        context = args.domain_context(1)
        captured.extend((context, copy.copy(context), copy.deepcopy(context)))
        assert args.scalar(0) == 77
        with pytest.raises(ValueError):
            args.domain_context(0)
        for dst in (0, -1, 2, True):
            with pytest.raises(ValueError):
                context.batch_put(dst_rank=dst, segments=[(0, 0, 1)])
        for bad in ((-1, 4, 1), (2, -1, 1), (0, 9, 0), (128, 1, 1), (5, 129, 1), (7, 3, 2), (True, 8, 1)):
            with pytest.raises((ValueError, TypeError)):
                context.batch_put(dst_rank=1, segments=[(0, 0, 4), bad])
        assert not tree.writes
        context.batch_put(dst_rank=1, segments=[(2, 8, 3), (8, 4, 4)])

    assert _execute_subworker_task(transfer, wire, domains=tree.tables[3]) == b""
    assert [write[2:] for write in tree.writes] == [(2, 8, 3), (8, 4, 4)]
    tree.writes.clear()
    put = native._buffer_fabric_put

    def fail_second(*args):
        if tree.writes:
            raise RuntimeError("second copy failed")
        put(*args)

    monkeypatch.setattr(native, "_buffer_fabric_put", fail_second)
    with pytest.raises(RuntimeError, match="second copy failed"):
        _execute_subworker_task(transfer, wire, domains=tree.tables[3])
    monkeypatch.setattr(native, "_buffer_fabric_put", put)
    for saved in captured:
        with pytest.raises(RuntimeError, match="outside"):
            saved.batch_put(dst_rank=1, segments=[(0, 0, 1)])
    assert [write[2:] for write in tree.writes] == [(2, 8, 3)]
    with pytest.raises(ValueError, match="misdirected"), tree.tables[2].bind(MappedArgs([], (77, 0)), (binding,)):
        pytest.fail("wrong rank admitted")
    domain.release()
    tree.root._retire_run_domains(tree.resources)
    resources = tree.root._building_run_resources = _RunResources()
    rebuilt = tree.orch.allocate_domain(**{**tree.request, "retain_after_run": False})
    assert rebuilt.ref != ref
    with pytest.raises(ValueError, match="stale"):
        _execute_subworker_task(transfer, wire, domains=tree.tables[3])
    tree.root._release_all_live_domains(resources, include_retained=False)
    tree.root._retire_run_domains(resources)
    assert rebuilt.freed and not tree.active


@pytest.mark.parametrize("tree", [(3, 7, 11)], indirect=True)
def test_peer_pair_can_use_bytes_beyond_the_common_size(tree):
    domain = tree.orch.allocate_domain(**tree.request)
    assert domain.requested_window_size == 127
    ref = domain.ref
    binding = DomainContextBinding(ref.owner_instance_id, ref.domain_id, ref.generation, 0, 0)
    args = MappedArgs([], (0,))
    with tree.tables[tree.root._subworker_slot(tree.members[0].worker_id)].bind(args, (binding,)):
        context = args.domain_context(0)
        context.batch_put(dst_rank=2, segments=[(127, 129, 1)])
        with pytest.raises(ValueError, match="logical window"):
            context.batch_put(dst_rank=1, segments=[(127, 127, 1)])
    assert [write[2:] for write in tree.writes] == [(127, 129, 1)]
    domain.release()
    tree.root._retire_run_domains(tree.resources)


def test_unmap_restores_import_context_after_callback_and_on_retry(tree, monkeypatch):
    current = None
    contexts = {}
    original = native._buffer_close_vmm

    def bind(device):
        def restore():
            nonlocal current
            current = contexts[device]

        contexts[device] = object()
        restore()
        return restore

    monkeypatch.setattr(native, "_bind_fabric_device", bind)
    domain = tree.orch.allocate_domain(**tree.request)
    first = True
    expected = {}
    for node, export in zip(tree.members, tree.exports):
        windows = tree.tables[tree.root._subworker_slot(node.worker_id)]._domains[domain.ref]
        for mapping in windows.mappings:
            expected[mapping._handle] = contexts[export.device_id]

    def close(handle):
        nonlocal current, first
        assert current is expected[handle]
        if first:
            current = object()
            first = False
            raise RuntimeError("retry unmap")
        original(handle)

    monkeypatch.setattr(native, "_buffer_close_vmm", close)
    current = object()
    tree.orch.release_domain(domain)
    with pytest.raises(CommTeardownDeferred):
        tree.root._retire_run_domains(tree.resources)
    assert not first and tree.active
    assert tree.root._cleanup_journal.drive_kinds({"domain-deferred"}) is None
    assert not tree.active


def test_partial_mapping_failure_keeps_all_loans_until_retry(tree, monkeypatch):
    original = native._buffer_import_fabric
    incomplete = Mock()
    incomplete.close.side_effect = [RuntimeError("busy"), None]

    def fail_last(*args):
        if len(tree.active) == 3:
            raise BufferImportError(incomplete)
        return original(*args)

    monkeypatch.setattr(native, "_buffer_import_fabric", fail_last)
    with pytest.raises(native._DeviceLeaseRejected):
        tree.orch.allocate_domain(**tree.request)
    assert not tree.root.live_domains
    with pytest.raises(CommTeardownDeferred):
        tree.root._retire_run_domains(tree.resources)
    for owner, exported in zip(tree.owners, tree.exports):
        with pytest.raises(BufferError):
            owner.release_export(exported)
    assert tree.root._cleanup_journal.drive_kinds({"domain-deferred"}) is None
    assert not tree.active
    assert tree.events[-2:] == [("return", 1), ("return", 0)]


def test_pending_map_and_lost_unmap_reply_do_not_advance_retirement(tree, monkeypatch):
    send = tree.root._worker.remote_domain_control
    late = {"map", "unmap", "blocked"}

    def lose_reply(slot, command, payload):
        if command != ControlName.SUB_DOMAIN:
            return send(slot, command, payload)
        phase = "map" if unpack_header(payload)[1] else "unmap"
        if phase == "map" and "map" not in late and "blocked" in late:
            late.remove("blocked")
            raise native._DeviceLeaseControlNotSent("no send capacity")
        send(slot, command, payload)
        if phase in late:
            late.remove(phase)
            raise native._DeviceLeaseReplyPending("reply pending")

    monkeypatch.setattr(tree.root._worker, "remote_domain_control", lose_reply)
    with pytest.raises(native._DeviceLeaseReplyPending):
        tree.orch.allocate_domain(**tree.request)
    with pytest.raises(CommTeardownDeferred):
        tree.root._retire_run_domains(tree.resources)
    assert late == {"unmap"} and tree.active
    with pytest.raises(BufferError):
        tree.owners[0].release_export(tree.exports[0])
    assert isinstance(tree.root._cleanup_journal.drive_kinds({"domain-deferred"}), CommTeardownDeferred)
    assert not late and not tree.active
    with pytest.raises(BufferError):
        tree.owners[0].release_export(tree.exports[0])
    assert tree.root._cleanup_journal.drive_kinds({"domain-deferred"}) is None
    tree.owners[0].release_export(tree.exports[0])


def test_disconnected_peer_does_not_prevent_other_unmaps(tree, monkeypatch):
    domain = tree.orch.allocate_domain(**tree.request)
    send = tree.root._worker.remote_domain_control
    lost = tree.root._subworker_slot(tree.members[-1].worker_id)

    def disconnect(slot, command, payload):
        if slot == lost:
            raise RuntimeError("transport lost")
        return send(slot, command, payload)

    monkeypatch.setattr(tree.root._worker, "remote_domain_control", disconnect)
    domain.release()
    with pytest.raises(RuntimeError, match="transport lost"):
        tree.root._retire_run_domains(tree.resources)
    assert len(tree.active) == 2 and not domain.freed
    assert not tree.root._cleanup_journal.has_kind("domain-deferred")
    assert tree.root._cleanup_journal.has_kind("domain-retirement")
    for owner, exported in zip(tree.owners, tree.exports):
        with pytest.raises(BufferError):
            owner.release_export(exported)


def test_close_sweep_waits_for_run_fence(tree, monkeypatch):
    domain = tree.orch.allocate_domain(**tree.request)
    task = TaskArgs()
    task.add_domain_context(domain, 0)
    sidecar = _remote_sidecar_for(task)
    assert sidecar is not None
    tree.orch._bind_sub_domains(sidecar.domain_contexts, 3)
    ref = domain.ref
    wire = RemoteTaskArgsWire(
        tensors=(),
        remote_desc=(),
        scalars=(0,),
        inline_payload=b"",
        domain_contexts=(DomainContextBinding(ref.owner_instance_id, ref.domain_id, ref.generation, 0, 0),),
    )
    entered, resume = Event(), Event()

    def put(*args):
        entered.set()
        assert resume.wait(10)

    def transfer(args):
        args.domain_context(0).batch_put(dst_rank=1, segments=[(0, 0, 1)])

    monkeypatch.setattr(native, "_buffer_fabric_put", put)
    with ThreadPoolExecutor(1) as pool:
        active = pool.submit(_execute_subworker_task, transfer, wire, domains=tree.tables[3])
        try:
            assert entered.wait(5)
            tree.root._release_all_live_domains()
            assert domain.released and not domain.freed and len(tree.active) == 4
            with pytest.raises(ValueError, match="stale"):
                tree.orch._bind_sub_domains(sidecar.domain_contexts, 3)
            with pytest.raises(BufferError):
                tree.owners[0].release_export(tree.exports[0])
        finally:
            resume.set()
        active.result()
    tree.root._retire_run_domains(tree.resources)
    assert domain.freed and not tree.active
