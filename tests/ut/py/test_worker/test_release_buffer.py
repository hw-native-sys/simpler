# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``Worker.release_buffer()``: rejects release while an in-flight run still references the
buffer's identity, and how that identity gets tracked in the first place.

L3+ tracking hooks the four dispatch entry points that hand a Tensor arg to another process,
``Orchestrator.submit_next_level`` / ``.submit_next_level_group`` / ``.submit_sub`` /
``.submit_sub_group``, device-free via the same fake-C++-orchestrator harness
``test_child_addr_guard.py`` already established. L2's direct-chip dispatch
(``_submit_l2_locked``) tracks identities in ``_chip_run_touched_identities`` so
``release_buffer`` can reject a live use even before the native run is accepted.
"""

from __future__ import annotations

import struct
import threading
from unittest.mock import MagicMock

import pytest
from _task_interface import DataType, TensorArgType, _LocalGroupTemplate
from simpler import WorkerSpec
from simpler.buffer import (
    AccessMode,
    BackendKind,
    CanonicalIdentity,
    create_host_shared_buffer,
    mint_owner_instance_id,
    wrap_device_malloc,
    wrap_vmm_window,
)
from simpler.host_ddr import _live_registries
from simpler.orchestrator import Orchestrator, _callback_run
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import ArgDirection, CallConfig, ChipCallable, CommDomainHandle, GroupTaskArgs, TaskArgs
from simpler.worker import RunHandle, Worker, _Lifecycle, _RunResources

from ._harness import ObservedCondition, _FakeChipImpl, fake_chip_l3

_F32 = 0  # DataType.FLOAT32 value
_OID = mint_owner_instance_id()


def _l3() -> Worker:
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    return Worker(spec, platform="a2a3sim", transport="mailbox")


def _buffer_args(buf) -> TaskArgs:
    args = TaskArgs()
    args.add_tensor(buf.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
    return args


def _group_args(
    first, second, *, template: bool, tag=TensorArgType.INPUT, no_dep=False
) -> list[TaskArgs] | GroupTaskArgs:
    if not template:
        return [_buffer_args(first), _buffer_args(second)]
    args = GroupTaskArgs()
    args.add_tensor([buf.tensor((16,), _F32) for buf in (first, second)], tag, no_dep=no_dep)
    return args


def _fake_orchestrator(w: Worker, monkeypatch: pytest.MonkeyPatch) -> Orchestrator:
    import simpler.orchestrator as orch_mod  # noqa: PLC0415

    def _fake_require_handle(callable_handle, *, kind, expected_namespace=None, **_kw):
        # Per-API metadata, not one blanket tuple: a SUB submit resolves a LOCAL_PYTHON callable
        # and a NEXT_LEVEL submit a LOCAL_CHIP one, so a fake that answered NEXT_LEVEL/LOCAL_CHIP
        # for both would let a SUB test pass over an impossible dispatch contract.
        if kind.startswith("orch.submit_sub"):
            return (b"d" * 32, "SUB", "LOCAL_PYTHON", (), None)
        return (b"d" * 32, "NEXT_LEVEL", "LOCAL_CHIP", (0,), None)

    monkeypatch.setattr(orch_mod, "_require_handle", _fake_require_handle)
    return Orchestrator(MagicMock(), w)


class TestTouchedIdentityTracking:
    @pytest.mark.parametrize("binding", ["window", "allocation", "gm"])
    def test_group_template_requires_member_storage_references_only_for_its_own_operands(self, monkeypatch, binding):
        w = _l3()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        first = wrap_device_malloc(0x1000, 64, _OID, 1, owner_worker_id=0)
        ordinary = wrap_device_malloc(0x2000, 64, _OID, 2, owner_worker_id=1)
        window = wrap_vmm_window(0x3000, 256, _OID, 3, owner_worker_id=1)
        operand = window if binding == "window" else wrap_vmm_window(0x3040, 64, _OID, 4, owner_worker_id=1)
        with w._child_prov_lock:
            for buf in (first, ordinary, window):
                w._record_device_alloc(buf)
            if operand is not window:
                w._record_device_alloc(operand)
            if binding == "gm":
                w._gm_source_references[operand.identity] = (window.identity, 1, 64, 256)
            else:
                w._fixed_windows[1, 0, -1] = window
                if binding == "allocation":
                    w._fixed_allocations[operand.identity] = (operand, window.identity, 64, 64)

        alias = _group_args(first, operand, template=True)
        plain = _group_args(first, ordinary, template=True)
        # Every use of an alias requires a storage reference, even once its lifetime is retained.
        for args in (alias, plain, alias):
            orch.submit_next_level_group(object(), args, workers=[0, 1])
        calls = orch._o.submit_next_level_group.call_args_list
        assert [type(call.args[3]) for call in calls] == [list, _LocalGroupTemplate, list]
        assert w._building_run_resources.touched_identities == {first.identity, operand.identity, ordinary.identity}

    def test_reused_args_track_only_current_backings_in_each_run(self, monkeypatch):
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        first = create_host_shared_buffer(64, _OID, buffer_id=1)
        second = create_host_shared_buffer(64, _OID, buffer_id=2)
        try:
            args = _buffer_args(first)

            def submit(values):
                w._building_run_resources = _RunResources()
                o.submit_next_level(object(), values, worker=0)
                return w._building_run_resources.touched_identities

            previous = submit(args)
            assert submit(args) == {first.identity}
            replacement = second.tensor((16,), DataType.FLOAT32)
            assert submit(args._with_tensor_views({0: replacement})) == {second.identity}
            args.add_tensor(replacement)
            assert submit(args) == {first.identity, second.identity}
            args.clear()
            args.add_tensor(replacement)
            args.add_tensor(replacement)
            assert submit(args) == {second.identity}
            assert previous == {first.identity}
        finally:
            first.close()
            second.close()

    def test_submit_next_level_records_touched_identity(self, monkeypatch):
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        buf = create_host_shared_buffer(64, _OID, buffer_id=1)
        try:
            o.submit_next_level(object(), _buffer_args(buf), None, worker=0)
            assert buf.identity in w._building_run_resources.touched_identities
        finally:
            buf.close()

    def test_submit_next_level_group_records_touched_identity_per_member(self, monkeypatch):
        w = _l3()
        w._chip_shms = [object(), object()]
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        buf_a = create_host_shared_buffer(64, _OID, buffer_id=2)
        buf_b = create_host_shared_buffer(64, _OID, buffer_id=3)
        try:
            o.submit_next_level_group(object(), [_buffer_args(buf_a), _buffer_args(buf_b)], None, workers=[0, 1])
            touched = w._building_run_resources.touched_identities
            assert buf_a.identity in touched
            assert buf_b.identity in touched
        finally:
            buf_a.close()
            buf_b.close()

    @pytest.mark.parametrize(
        ("submission", "direction", "tag", "access", "error"),
        [
            ("single", ArgDirection.INOUT, TensorArgType.INOUT, AccessMode.READ, "argument 0.*grant"),
            ("explicit", ArgDirection.INOUT, TensorArgType.INOUT, AccessMode.READ, "argument 0.*grant"),
            ("template", ArgDirection.INOUT, TensorArgType.INOUT, AccessMode.READ, "rank 1.*grant"),
            ("template", ArgDirection.INOUT, TensorArgType.INOUT, AccessMode.READWRITE, None),
            ("template", ArgDirection.IN, TensorArgType.INPUT, AccessMode.READ, None),
            ("single", ArgDirection.INOUT, TensorArgType.INPUT, AccessMode.READWRITE, "direction.*conflicts"),
            ("explicit", ArgDirection.INOUT, TensorArgType.INPUT, AccessMode.READWRITE, "direction.*conflicts"),
            ("template", ArgDirection.INOUT, TensorArgType.INPUT, AccessMode.READWRITE, "direction.*conflicts"),
        ],
    )
    @pytest.mark.parametrize("no_dep", [False, True])
    def test_chip_checks_host_grants_before_dispatch(self, submission, direction, tag, access, error, no_dep):
        from simpler import WorkerSpec  # noqa: PLC0415

        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
        with Worker(spec, platform="a2a3sim", transport="mailbox") as worker, _callback_run(1, worker):
            chip = ChipCallable.build(signature=[direction], func_name="update", binary=b"x", children=[])
            handle = worker.register(chip)
            native = MagicMock()
            orch = Orchestrator(native, worker)
            worker._chip_shms = [object(), object()]
            worker._building_run_resources = _RunResources()
            first = create_host_shared_buffer(64, _OID, buffer_id=1)
            second = create_host_shared_buffer(64, _OID, buffer_id=2)
            try:
                second.access = access
                if submission == "template":
                    args = _group_args(first, second, template=True, tag=tag, no_dep=no_dep)
                else:
                    # Simulate a late change after add_tensor's initial permission check.
                    args = [TaskArgs(), TaskArgs()]
                    for rank, buf in enumerate((first, second)):
                        args[rank].add_tensor(buf.tensor((16,), _F32), no_dep=no_dep)
                        args[rank].set_tag(0, tag if rank else TensorArgType.INOUT)
                if error is None:
                    orch.submit_next_level_group(handle, args, workers=[0, 1])
                    native.submit_next_level_group.assert_called_once()
                    assert worker._building_run_resources.touched_identities == {first.identity, second.identity}
                    return
                with pytest.raises(ValueError, match=error):
                    if submission == "single":
                        orch.submit_next_level(handle, args[1], worker=1)
                    else:
                        orch.submit_next_level_group(handle, args, workers=[0, 1])
                native.submit_next_level.assert_not_called()
                native.submit_next_level_group.assert_not_called()
                assert not worker._building_run_resources.touched_identities
            finally:
                worker._chip_shms = []
                worker._building_run_resources = None
                first.close()
                second.close()

    @pytest.mark.parametrize("no_dep", [False, True])
    def test_group_template_tracks_shared_and_per_rank_backings_after_all_members_validate(self, monkeypatch, no_dep):
        w = _l3()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        host = create_host_shared_buffer(64, _OID, buffer_id=1)
        devices = [wrap_device_malloc(0x1000, 64, _OID, 2 + i, owner_worker_id=i) for i in range(2)]
        try:
            template = GroupTaskArgs()
            template.add_tensor(host.tensor((16,), _F32))
            template.add_tensor([buf.tensor((16,), _F32) for buf in devices], TensorArgType.INPUT, no_dep=no_dep)
            with w._child_prov_lock:
                w._record_device_alloc(devices[0])
            with pytest.raises(ValueError, match="logical rank 1"):
                orch.submit_next_level_group(object(), template, workers=[0, 1])
            assert not w._building_run_resources.touched_identities
            with w._child_prov_lock:
                w._record_device_alloc(devices[1])
            orch.submit_next_level_group(object(), template, workers=[0, 1])
            first_run = w._building_run_resources
            expected = {buf.identity for buf in (host, *devices)}
            assert first_run.touched_identities == expected
            w._building_run_resources = _RunResources()
            orch.submit_next_level_group(object(), template, workers=[0, 1])
            assert w._building_run_resources.touched_identities == expected
            # Reusing both live identities must not authorize new target workers.
            with pytest.raises(ValueError, match="logical rank 0"):
                orch.submit_next_level_group(object(), template, workers=[1, 0])
            assert w._building_run_resources.touched_identities == expected
            with w._child_prov_lock:
                w._drop_device_alloc(devices[1].identity)
            w._building_run_resources = _RunResources()
            with pytest.raises(ValueError, match="logical rank 1"):
                orch.submit_next_level_group(object(), template, workers=[0, 1])
            assert not w._building_run_resources.touched_identities
            replacement = wrap_device_malloc(0x1000, 64, _OID, 4, owner_worker_id=1)
            with w._child_prov_lock:
                w._record_device_alloc(replacement)
            changed = GroupTaskArgs()
            changed.add_tensor(host.tensor((16,), _F32))
            changed.add_tensor(
                [devices[0].tensor((16,), _F32), replacement.tensor((16,), _F32)], TensorArgType.INPUT, no_dep=no_dep
            )
            orch.submit_next_level_group(object(), changed, workers=[0, 1])
            assert w._building_run_resources.touched_identities == {
                host.identity,
                devices[0].identity,
                replacement.identity,
            }
            assert first_run.touched_identities == expected
        finally:
            host.close()

    def test_group_accumulates_only_new_backings_and_rechecks_each_rank(self, monkeypatch):
        w = _l3()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        touched = w._building_run_resources.touched_identities
        rotating = [wrap_device_malloc(i * 0x1000, 64, _OID, i, owner_worker_id=0) for i in range(1, 5)]
        shared = wrap_device_malloc(0x5000, 64, _OID, 5, owner_worker_id=1)
        with w._child_prov_lock:
            for buf in [*rotating, shared]:
                w._record_device_alloc(buf)
        for i in (0, 1, 2, 0):
            members = [_buffer_args(rotating[i]), _buffer_args(shared)]
            orch.submit_next_level_group(object(), members, workers=[0, 1])
            with w._child_prov_lock:
                pending = w._check_group_allocations_locked(members, [0, 1])
            assert pending is not None and len(pending) == 0
        expected = {buf.identity for buf in (*rotating[:3], shared)}
        assert touched == expected
        # A previously used identity cannot be moved to an unauthorized rank.
        invalid = [_buffer_args(rotating[3]), _buffer_args(rotating[0])]
        with pytest.raises(ValueError, match="target worker 1"):
            orch.submit_next_level_group(object(), invalid, workers=[0, 1])
        assert touched == expected
        with w._child_prov_lock:
            w._drop_device_alloc(shared.identity)
        with pytest.raises(ValueError, match="wrong worker, or stale"):
            orch.submit_next_level_group(object(), members, workers=[0, 1])
        assert touched == expected
        assert orch._o.submit_next_level_group.call_count == 4

    @pytest.mark.parametrize("extra_members", [0, 8])
    def test_group_repeat_domain_check_fails_before_adding_another_buffer(self, monkeypatch, extra_members):
        w = _l3()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        first = wrap_device_malloc(0x1000, 64, _OID, 1, owner_worker_id=0)
        second = wrap_device_malloc(0x2000, 64, _OID, 2, owner_worker_id=0)
        window = wrap_device_malloc(0x3000, 64, _OID, 3, owner_worker_id=1)
        with w._child_prov_lock:
            w._record_device_alloc(first)
            w._record_device_alloc(second)
            w._record_device_alloc(window, domain_allocation_id=7)
            w._domain_members[7].update(CanonicalIdentity(_OID, i + 4, 1) for i in range(extra_members))
        domain = CommDomainHandle(
            name="domain", workers=(0, 1), contexts={}, allocation_id=7, _release_fn=lambda _handle: None
        )
        w._live_domains["domain"] = domain
        orch.submit_next_level_group(object(), [_buffer_args(first), _buffer_args(window)], workers=[0, 1])
        domain._initializing = True
        with pytest.raises(RuntimeError, match="initializing"):
            orch.submit_next_level_group(object(), [_buffer_args(second), _buffer_args(window)], workers=[0, 1])
        assert w._building_run_resources.touched_identities == {first.identity, window.identity}
        assert orch._o.submit_next_level_group.call_count == 1
        w._live_domains.clear()

    def test_small_group_probes_large_domain_by_identity(self, monkeypatch):
        class LargeDomain(set):
            def __iter__(self):
                pytest.fail("small Group scanned the entire domain")

        w = _l3()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        first = wrap_device_malloc(0x1000, 64, _OID, 1, owner_worker_id=0)
        second = wrap_device_malloc(0x2000, 64, _OID, 2, owner_worker_id=1)
        with w._child_prov_lock:
            w._record_device_alloc(first)
            w._record_device_alloc(second)
            w._domain_members[7] = LargeDomain(CanonicalIdentity(_OID, i, 1) for i in range(3, 1003))
        for _ in range(2):
            orch.submit_next_level_group(object(), [_buffer_args(first), _buffer_args(second)], workers=[0, 1])
        assert w._building_run_resources.touched_identities == {first.identity, second.identity}

    @pytest.mark.parametrize("template", [True, False], ids=["template", "explicit"])
    @pytest.mark.parametrize("fail_release", [False, True], ids=["release", "cancel"])
    def test_group_file_backed_heap_slices_follow_the_allocating_scope(self, monkeypatch, template, fail_release):
        import os  # noqa: PLC0415

        from ._harness import install_fake_chip  # noqa: PLC0415

        install_fake_chip(monkeypatch)
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
        w = Worker(spec, platform="a2a3sim", transport="mailbox", heap_ring_size=65536)
        # Exercise the exec backend's file-backed heap but fork the fake chip.
        monkeypatch.setattr(w, "_uses_exec_chip", lambda: True)
        monkeypatch.setattr(w, "_launch_chip_process", lambda *_args: os.fork())
        reader = w.register(ChipCallable.build(signature=[ArgDirection.IN], func_name="read", binary=b"x", children=[]))
        saved = None

        def graph(orch, args, config):
            nonlocal saved
            outer = orch.alloc((16,), DataType.FLOAT32)
            assert outer.backend_kind == BackendKind.SHARED_FD_SLICE
            with orch.scope():
                inner = w.alloc_shared_tensor((16,), DataType.FLOAT32)
                members = _group_args(outer, inner, template=template)
                orch.submit_next_level_group(reader, members, workers=[1, 0])
                assert w._building_run_resources is not None
                assert w._building_run_resources.touched_identities == {outer.identity, inner.identity}
            with pytest.raises(ValueError, match="rank 1.*released"):
                orch.submit_next_level_group(reader, members, workers=[1, 0])
            saved = _group_args(outer, outer, template=template)
            orch.submit_next_level_group(reader, saved, workers=[1, 0])
            if fail_release:
                orch._o._scope_end.side_effect = MemoryError("scope release enqueue failed")

        def successor(orch, args, config):
            current = orch.alloc((16,), DataType.FLOAT32)
            with pytest.raises(ValueError, match="rank 0.*released"):
                orch.submit_next_level_group(reader, saved, workers=[1, 0])
            members = _group_args(current, current, template=template)
            current.close()
            with pytest.raises(ValueError, match="rank 0.*released"):
                orch.submit_next_level_group(reader, members, workers=[1, 0])
            assert w._building_run_resources is not None
            assert not w._building_run_resources.touched_identities
            assert dispatch.call_count == 2

        w.init()
        try:
            # Cancellation and allocation use the native heap even if the outer release cannot be posted.
            assert w._orch is not None
            orch = Orchestrator(MagicMock(wraps=w._orch._o), w)
            dispatch = MagicMock()
            orch._o.submit_next_level_group = dispatch
            with monkeypatch.context() as scoped:
                scoped.setattr(w, "_orch", orch)
                handle = w.register(graph, kind="orch")
                if fail_release:
                    with pytest.raises(MemoryError, match="scope release enqueue failed"):
                        w.run(handle)
                    orch._o._scope_end.side_effect = None
                else:
                    w.run(handle)
                w.run(w.register(successor, kind="orch"))
        finally:
            w.close()

    @pytest.mark.parametrize("template", [True, False], ids=["template", "explicit"])
    def test_group_rejects_released_host_descriptor_before_other_members_are_recorded(self, monkeypatch, template):
        w, first = _l3_with_registered_buffer()
        w._chip_shms = [object(), object()]
        orch = _fake_orchestrator(w, monkeypatch)
        second = w._create_buffer_locked(64)
        try:
            members = _group_args(first, second, template=template)
            w._building_run_resources = _RunResources()
            w.release_buffer(second)
            with pytest.raises(ValueError, match="rank 1.*released"):
                orch.submit_next_level_group(object(), members, workers=[1, 0])
            assert not w._building_run_resources.touched_identities
        finally:
            first.close()
            second.close()

    def test_submit_sub_records_touched_identity(self, monkeypatch):
        # A SUB task maps the identity into a sub-worker process, so it retains the Buffer for
        # the same reason a NEXT_LEVEL dispatch does: release_buffer() unlinking the backing
        # mid-flight leaves the child faulting on a segment that no longer has a name.
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        buf = create_host_shared_buffer(64, _OID, buffer_id=5)
        try:
            o.submit_sub(object(), _buffer_args(buf))
            assert buf.identity in w._building_run_resources.touched_identities
        finally:
            buf.close()

    def test_submit_sub_group_records_touched_identity_per_member(self, monkeypatch):
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        buf_a = create_host_shared_buffer(64, _OID, buffer_id=6)
        buf_b = create_host_shared_buffer(64, _OID, buffer_id=7)
        try:
            o.submit_sub_group(object(), [_buffer_args(buf_a), _buffer_args(buf_b)])
            touched = w._building_run_resources.touched_identities
            assert buf_a.identity in touched
            assert buf_b.identity in touched
        finally:
            buf_a.close()
            buf_b.close()

    def test_submit_sub_group_records_nothing_when_a_member_is_rejected(self, monkeypatch):
        # A rejected member means no member is dispatched, so recording the earlier members would
        # refuse a release of buffers no task ever received. Validation is one pass, recording the
        # next -- the same two-pass shape submit_next_level_group already uses.
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        buf = create_host_shared_buffer(64, _OID, buffer_id=8)
        device = wrap_device_malloc(0xDEAD0000, 4096, _OID, buffer_id=9, access=AccessMode.READWRITE)
        try:
            with pytest.raises(ValueError, match="DEVICE-space"):
                o.submit_sub_group(object(), [_buffer_args(buf), _buffer_args(device)])
            assert w._building_run_resources.touched_identities == set()
        finally:
            buf.close()

    def test_submit_sub_with_no_args_records_nothing(self, monkeypatch):
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._building_run_resources = _RunResources()
        o.submit_sub(object())  # tag-less task -- must not raise on the default TaskArgs()
        assert w._building_run_resources.touched_identities == set()

    def test_no_current_run_is_a_no_op(self, monkeypatch):
        # submit_next_level / submit_sub run fine with no _building_run_resources open (e.g. a
        # direct call outside a run's orchestration callback) -- tracking is opportunistic, not
        # required.
        w = _l3()
        o = _fake_orchestrator(w, monkeypatch)
        assert w._building_run_resources is None
        buf = create_host_shared_buffer(64, _OID, buffer_id=4)
        try:
            o.submit_next_level(object(), _buffer_args(buf), None, worker=0)  # must not raise
            o.submit_sub(object(), _buffer_args(buf))  # must not raise
        finally:
            buf.close()


def _in_flight_handle(w: Worker, identity, *, done: bool) -> RunHandle:
    resources = _RunResources()
    resources.touched_identities.add(identity)
    handle = RunHandle(w, run_id=1, keepalive=())
    handle._resources = resources
    handle._cleanup_published = done
    return handle


def _l3_with_registered_buffer(nbytes: int = 64):
    """An L3 Worker (one fake chip child, so create_buffer's topology gate passes) plus one
    buffer already registered in w._buffers, the way Worker.create_buffer() would leave it."""
    w = _l3()
    w._chip_shms = [object()]
    buf = w._create_buffer_locked(nbytes)
    return w, buf


def _enable_mpi_l3(w: Worker) -> None:
    w._mpi_direct_worker_ids = [0]
    w._worker = MagicMock()
    w._lifecycle = _Lifecycle.READY


class TestDirectMPIHostLifetime:
    def test_last_binding_failure_unwinds_only_new_host_pins_in_reverse(self):
        worker = _l3()
        _enable_mpi_l3(worker)
        previous, first, second = (worker.create_buffer(64) for _ in range(3))
        foreign = create_host_shared_buffer(64, _OID, buffer_id=7)
        run = worker._building_run_resources = _RunResources()
        released = []

        def release(buffer, view):
            view.release()
            released.append(buffer.identity)

        try:
            worker._bind_mpi_host_buffers(_buffer_args(previous))
            with pytest.raises(ValueError, match="created by this Worker"), worker._prepare_mpi_submission() as pending:
                worker._bind_mpi_host_buffers(_buffer_args(previous), pending=pending)
                for buffer in (first, second):
                    worker._bind_mpi_host_buffers(_buffer_args(buffer), pending=pending)
                    view = pending[buffer.identity]
                    pending[buffer.identity] = MagicMock(release=lambda b=buffer, v=view: release(b, v))
                worker._bind_mpi_host_buffers(_buffer_args(foreign), pending=pending)
            assert released == [second.identity, first.identity]
            assert list(run.mpi_host_views) == [previous.identity]
            assert run.mpi_host_views[previous.identity].nbytes == 64
        finally:
            worker._building_run_resources = None
            run.release_mpi_host_backings()
            foreign.close()
            worker.close()

    @pytest.mark.parametrize("order", [(0, 1), (1, 0), (0,)])
    def test_unconfirmed_queue_keeps_both_runs_until_tree_close(self, monkeypatch, order):
        from simpler.worker import RunReclamationUnconfirmed  # noqa: PLC0415

        worker = _l3()
        _enable_mpi_l3(worker)
        worker._orch = MagicMock()
        worker._orch._run_cancel_cleanup_failed.return_value = True
        storage = worker.create_buffer(64)
        callbacks = [[], []]
        handles = [RunHandle(worker, index + 1, (storage,), completion=index + 1) for index in range(2)]
        views = []
        for handle, results in zip(handles, callbacks):
            handle._completion_callback = results.append
            worker._accepted_run_handles.add(handle)
            views.append(worker._pin_mpi_host_view_locked(storage.to_descriptor(), handle._resources))

        def unconfirmed(run_id, _timeout):
            raise RuntimeError(f"lost retirement {run_id}")

        monkeypatch.setattr(worker, "_wait_run_handle", unconfirmed)
        try:
            for index in order:
                for _ in range(2):
                    with pytest.raises(RuntimeError, match=f"lost retirement {index + 1}"):
                        handles[index].wait()
                assert len(callbacks[index]) == 1
                assert isinstance(callbacks[index][0], RunReclamationUnconfirmed)
                assert [view.nbytes for view in views] == [64, 64]
                with pytest.raises(BufferError):
                    storage.close()
        finally:
            if len(order) == 1:
                for _ in range(2):
                    with pytest.raises(RuntimeError, match="lost retirement 2"):
                        worker.close()
            else:
                worker.close()
        assert [len(results) for results in callbacks] == [1, 1]
        assert all(isinstance(results[0], RunReclamationUnconfirmed) for results in callbacks)
        for view in views:
            with pytest.raises(ValueError, match="released memoryview"):
                _ = view.nbytes

    @pytest.mark.parametrize("operation", ["copy", "submit", "release"])
    def test_changed_host_generation_is_not_a_live_registration(self, monkeypatch, operation):
        worker = _l3()
        _enable_mpi_l3(worker)
        host = worker.create_buffer(64)
        identity = host.identity
        run = _RunResources()
        worker._building_run_resources = run
        control = MagicMock(return_value=struct.pack("<QQ", 10, 1))
        monkeypatch.setattr(worker, "_mpi_device_control", control)
        device = worker.device_memory(worker_id=0).malloc(64)
        control.reset_mock()
        try:
            host.identity = CanonicalIdentity(
                bytes(identity.owner_instance_id), identity.buffer_id, identity.generation + 1
            )
            with pytest.raises(ValueError, match="created by this Worker"):
                if operation == "copy":
                    worker.copy_to(device, host)
                elif operation == "submit":
                    worker._bind_mpi_host_buffers(_buffer_args(host))
                else:
                    worker.release_buffer(host)
            control.assert_not_called()
            assert not host.closed and not run.mpi_host_views
        finally:
            host.identity = identity
            run.release_mpi_host_backings()
            worker.release_buffer(host)

    @pytest.mark.parametrize("to_device", [True, False], ids=["h2d", "d2h"])
    def test_foreign_host_copy_rejected_before_control(self, monkeypatch, to_device):
        worker, other = _l3(), _l3()
        _enable_mpi_l3(worker)
        _enable_mpi_l3(other)
        host = other.create_buffer(4)
        control = MagicMock(return_value=struct.pack("<QQ", 10, 1))
        monkeypatch.setattr(worker, "_mpi_device_control", control)
        device = worker.device_memory(worker_id=0).malloc(4)
        control.reset_mock()
        control.return_value = b"data"
        try:
            with pytest.raises(ValueError, match="created by this Worker"):
                if to_device:
                    worker.copy_to(device, host)
                else:
                    worker.copy_from(host, device)
            control.assert_not_called()
        finally:
            other.release_buffer(host)

    @pytest.mark.parametrize("to_device", [True, False], ids=["h2d", "d2h"])
    def test_copy_pins_only_the_live_host_mapping(self, monkeypatch, to_device):
        w = _l3()
        _enable_mpi_l3(w)
        host = w.create_buffer(16)
        try:
            with host.host_view() as view:
                view[2:6] = b"send"
            host.access = AccessMode.READ if to_device else AccessMode.WRITE
            calls = []

            def control(_worker_id, command, payload):
                if command == ControlName.ALLOC_L2_DEVICE_BUFFER:
                    return struct.pack("<QQ", 10, 1)
                calls.append(command)
                with pytest.raises(BufferError, match="live CPU exports"):
                    host.close()
                if to_device:
                    assert payload.endswith(b"send")
                return b"recv" if not to_device else b""

            monkeypatch.setattr(w, "_mpi_device_control", control)
            device = w.device_memory(worker_id=0).malloc(16)
            if to_device:
                w.copy_to(device, host, dst_offset=1, src_offset=2, nbytes=4)
            else:
                w.copy_from(host, device, dst_offset=3, src_offset=2, nbytes=4)
                assert host.shm is not None
                written = host.shm.buf
                assert written is not None
                with written:
                    assert bytes(written[3:7]) == b"recv"
            assert calls == [ControlName.COPY_TO_REMOTE if to_device else ControlName.COPY_FROM_REMOTE]
            host.close()
            with pytest.raises(ValueError, match="live"):
                if to_device:
                    w.copy_to(device, host, nbytes=0)
                else:
                    w.copy_from(host, device, nbytes=0)
            assert len(calls) == 1
        finally:
            host.close()

    @pytest.mark.parametrize("abandon", [False, True], ids=["fenced", "abandoned"])
    def test_staged_host_tensor_lives_until_native_fence_or_teardown(self, abandon):
        w = _l3()
        writer = w.register(
            ChipCallable.build(signature=[ArgDirection.OUT], func_name="write", binary=b"x", children=[])
        )
        _enable_mpi_l3(w)
        o = Orchestrator(MagicMock(), w)
        o._o._begin_run.return_value.id = 1
        w._orch = o
        host = w.create_buffer(64)

        def build(orch, _args, _cfg):
            args = TaskArgs()
            args.add_tensor(host.tensor((16,), DataType.FLOAT32), TensorArgType.OUTPUT)
            orch.submit_next_level(writer, args, worker=0)
            if abandon:
                raise ValueError("stop graph")

        try:
            if abandon:
                o._o._fail_run_submission.side_effect = RuntimeError("no cancellation acknowledgement")
                # A lost acknowledgement alone cannot establish that the native fence is still pending.
                o._o._run_done.return_value = False
                o._o._run_cancel_cleanup_failed.return_value = False
                with pytest.raises(ValueError, match="stop graph"):
                    w._submit_l3_locked(build, None, CallConfig())
                o._o._wait_run.assert_not_called()
                o._o._release_run.assert_not_called()
            else:
                handle = w._submit_l3_locked(build, None, CallConfig())
            with pytest.raises(BufferError, match="live CPU exports"):
                host.close()
            if abandon:
                native = w._worker
                assert isinstance(native, MagicMock)

                def native_close():
                    with pytest.raises(BufferError, match="live CPU exports"):
                        host.close()
                    if native.close.call_count == 1:
                        raise RuntimeError("native close unconfirmed")

                native.close.side_effect = native_close
                with pytest.raises(RuntimeError, match="native close unconfirmed"):
                    w.close()
                with pytest.raises(BufferError, match="live CPU exports"):
                    host.close()
                w.close()
            else:
                handle.wait()
                host.close()
            assert host.closed
        finally:
            host.close()


class TestReleaseBuffer:
    @pytest.mark.parametrize("grouped", [False, True], ids=["separate-runs", "group"])
    def test_equal_task_args_retain_their_own_buffers(self, monkeypatch, grouped):
        class BatchArgs(TaskArgs):
            def __hash__(self):
                return 7

            def __eq__(self, other):
                return isinstance(other, BatchArgs)

        w, first = _l3_with_registered_buffer()
        w._chip_shms.append(MagicMock())
        second = w._create_buffer_locked(64)
        o = _fake_orchestrator(w, monkeypatch)
        handle = RunHandle(w, run_id=2, keepalive=())
        try:
            a, b = BatchArgs(), BatchArgs()
            a.add_tensor(first.tensor((16,), DataType.FLOAT32))
            b.add_tensor(second.tensor((16,), DataType.FLOAT32))
            assert a is not b and a == b
            if not grouped:
                w._building_run_resources = _RunResources()
                o.submit_next_level(object(), a, worker=0)
                assert w._building_run_resources.touched_identities == {first.identity}

            handle._resources = _RunResources()
            w._building_run_resources = handle._resources
            if grouped:
                o.submit_next_level_group(object(), [a, b], workers=[0, 1])
            else:
                o.submit_next_level(object(), b, worker=0)
            w._building_run_resources = None
            w._accepted_run_handles.add(handle)
            with pytest.raises(RuntimeError, match="in-flight run"):
                w.release_buffer(second)
            expected = {first.identity, second.identity} if grouped else {second.identity}
            assert handle._resources.touched_identities == expected
        finally:
            w._accepted_run_handles.discard(handle)
            first.close()
            second.close()

    def test_rejects_a_buffer_a_submitted_sub_task_still_names(self, monkeypatch):
        # End to end over the pair, rather than each half alone: submit_sub records into the open
        # run's resources, and release_buffer reads them off the accepted handle. The recording has
        # to land before admission for this to hold at every point after submit_sub returns.
        w, buf = _l3_with_registered_buffer()
        o = _fake_orchestrator(w, monkeypatch)
        handle = RunHandle(w, run_id=1, keepalive=())
        resources = _RunResources()
        handle._resources = resources
        w._building_run_resources = resources
        with w._hierarchical_start_cv:
            w._accepted_run_handles.add(handle)
        o.submit_sub(object(), _buffer_args(buf))
        with pytest.raises(RuntimeError, match="in-flight run"):
            w.release_buffer(buf)
        assert not buf.closed
        handle._cleanup_published = True
        w.release_buffer(buf)
        assert buf.closed

    def test_rejects_while_an_abandoned_run_still_names_the_buffer(self):
        # _publish_abandoned_run sets _cleanup_published and drops the handle from
        # _accepted_run_handles, but the run stays in _abandoned_run_handles until native teardown
        # drains it -- so for an abandoned run that flag no longer means the device is done with the
        # backing, and the accepted-set check alone would let the release through.
        w, buf = _l3_with_registered_buffer()
        handle = _in_flight_handle(w, buf.identity, done=True)
        w._abandoned_run_handles.append(handle)
        with pytest.raises(RuntimeError, match="abandoned run"):
            w.release_buffer(buf)
        assert not buf.closed
        assert w._buffers.get(buf.identity) is buf
        w._abandoned_run_handles.clear()
        w.release_buffer(buf)  # cleanup

    def test_rejects_while_in_flight(self):
        w, buf = _l3_with_registered_buffer()
        w._accepted_run_handles.add(_in_flight_handle(w, buf.identity, done=False))
        with pytest.raises(RuntimeError, match="in-flight run"):
            w.release_buffer(buf)
        assert not buf.closed
        assert w._buffers.get(buf.identity) is buf  # rejection must not half-apply the registry drop
        w._accepted_run_handles.clear()
        w.release_buffer(buf)  # cleanup

    def test_succeeds_once_run_completed(self):
        w, buf = _l3_with_registered_buffer()
        w._accepted_run_handles.add(_in_flight_handle(w, buf.identity, done=True))
        w.release_buffer(buf)
        assert buf.closed
        assert buf.identity not in w._buffers

    def test_succeeds_with_no_in_flight_runs(self):
        w, buf = _l3_with_registered_buffer()
        w.release_buffer(buf)
        assert buf.closed
        assert buf.identity not in w._buffers

    def test_is_idempotent(self):
        w, buf = _l3_with_registered_buffer()
        w.release_buffer(buf)
        w.release_buffer(buf)  # must not raise
        assert buf.closed

    def test_serializes_with_a_racing_orchestration_callback(self, monkeypatch):
        # _submit_l3_locked adds a run's handle to _accepted_run_handles (worker.py:9910) BEFORE
        # its orchestration callback runs -- the callback is what eventually records
        # touched_identities via submit_next_level. Without taking _submit_mu exclusively (the same
        # serializer graph construction takes,
        # already serializes graph construction, worker.py:9741), release_buffer could observe the
        # handle with an empty touched_identities mid-callback and release a Buffer the callback is
        # about to dispatch a Tensor over. This drives that exact window directly.
        w, buf = _l3_with_registered_buffer()
        resources = _RunResources()
        handle = RunHandle(w, run_id=1, keepalive=())
        handle._resources = resources
        handle._cleanup_published = False

        entered_callback = threading.Event()
        proceed = threading.Event()
        release_returned = threading.Event()

        def fake_orchestration_callback():
            with w._submit_mu.exclusive():
                with w._hierarchical_start_cv:
                    w._accepted_run_handles.add(handle)
                entered_callback.set()
                proceed.wait(timeout=5)  # simulates the callback still building its graph
                # simulates submit_next_level's _record_submission_uses -- _submit_mu held
                # continuously from before the handle is visible until this point, exactly as
                # _submit_l3_locked holds it across the whole orchestration callback.
                resources.touched_identities.add(buf.identity)

        callback_thread = threading.Thread(target=fake_orchestration_callback)
        callback_thread.start()
        assert entered_callback.wait(timeout=5)
        release_waiting = threading.Event()
        monkeypatch.setattr(
            w._submit_mu,
            "_cv",
            ObservedCondition(w._submit_mu._cv, release_waiting),
        )

        def try_release():
            try:
                w.release_buffer(buf)
            except RuntimeError:
                pass
            finally:
                release_returned.set()

        releaser = threading.Thread(target=try_release)
        releaser.start()
        # release_buffer must block behind _submit_mu, not race past it while touched_identities
        # is still empty.
        assert release_waiting.wait(timeout=5)
        assert not release_returned.is_set()

        proceed.set()
        callback_thread.join(timeout=5)
        releaser.join(timeout=5)
        assert release_returned.is_set()
        assert not buf.closed  # correctly rejected once it could finally check -- not released mid-race


@pytest.fixture
def l2_buffer():
    w = Worker(WorkerSpec(2, device_id=0))
    w._chip_worker = _FakeChipImpl()
    buf = w._create_buffer_locked(64)
    yield w, buf
    registry = w._chip_import_registry
    w.close()
    assert buf.closed and buf.unlinked
    if registry is not None:
        assert registry.host_mappings not in _live_registries


class TestL2TouchedIdentityTracking:
    def test_submit_l2_locked_records_touched_identity(self, l2_buffer):
        w, buf = l2_buffer
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        assert handle._run_id is not None
        assert w._chip_run_touched_identities[handle._run_id] == {buf.identity}

    def test_submit_l2_locked_with_no_args_is_empty(self, l2_buffer):
        w, _buf = l2_buffer
        handle = w._submit_l2_locked(3, None, CallConfig())
        assert handle._run_id is not None
        assert w._chip_run_touched_identities[handle._run_id] == set()

    def test_finalize_run_handle_clears_l2_touched_identities(self, l2_buffer):
        w, buf = l2_buffer
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        run_id = handle._run_id
        assert run_id in w._chip_runs
        assert run_id in w._chip_run_touched_identities
        w._finalize_run_handle(handle, run_id, None)
        assert run_id not in w._chip_runs
        assert run_id not in w._chip_run_touched_identities

    @pytest.mark.parametrize("recovery_required", [False, True])
    def test_failed_run_keeps_touched_identity_until_cleanup_proof(self, l2_buffer, recovery_required):
        w, buf = l2_buffer
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        run_id = handle._run_id
        assert run_id is not None
        native = w._chip_runs[run_id]
        native._owner_recovery_required = recovery_required
        assert not native.lane_poisoned
        failure = RuntimeError("device execution failed")
        w._finalize_run_handle(handle, run_id, failure)
        assert run_id not in w._chip_runs
        if recovery_required:
            assert w._chip_run_touched_identities[run_id] == {buf.identity}
            with pytest.raises(RuntimeError, match="in-flight L2 run"):
                w.release_buffer(buf)
            assert not buf.closed
            # The fake owner must close its context before releasing an unproven Host use.
            w._ordered_cleanup_error = failure
        else:
            assert run_id not in w._chip_run_touched_identities
            w.release_buffer(buf)
            assert buf.closed

    def test_publishes_touched_identities_before_dispatch_not_after(self, l2_buffer):
        # _submit_l2_locked must publish _chip_run_touched_identities BEFORE calling
        # _submit_chip_run_direct, not after -- otherwise a release_buffer() landing in the
        # window between dispatch and publication would see no entry for a run already
        # running on the chip. Block dispatch mid-call and confirm release_buffer already
        # sees (and rejects on) the identity at that point, not only after dispatch returns.
        w, buf = l2_buffer
        entered_dispatch = threading.Event()
        proceed = threading.Event()

        class _BlockingChipImpl(_FakeChipImpl):
            def _submit_chip_run_direct(self, callable_id, chip_args, cfg):
                entered_dispatch.set()
                proceed.wait(timeout=5)
                return super()._submit_chip_run_direct(callable_id, chip_args, cfg)

        w._chip_worker = _BlockingChipImpl()

        submit_thread = threading.Thread(target=lambda: w._submit_l2_locked(3, _buffer_args(buf), CallConfig()))
        submit_thread.start()
        assert entered_dispatch.wait(timeout=5)

        try:
            with pytest.raises(RuntimeError, match="in-flight L2 run"):
                w.release_buffer(buf)
        finally:
            proceed.set()
            submit_thread.join(timeout=5)
        assert not buf.closed

    def test_publishes_touched_identities_before_materializing_not_after(self, l2_buffer, monkeypatch):
        # _submit_l2_locked must publish _chip_run_touched_identities BEFORE calling
        # _materialize_l2_args, not just before dispatch -- _materialize_l2_args is what
        # populates self._chip_import_registry, the very cache release_buffer()'s broadcast
        # pops. A release racing the window between materialize and publication would see no
        # entry, pass its check, and pop a mapping a dispatch already in progress just cached.
        # Block materialize mid-call and confirm release_buffer already rejects at that point.
        w, buf = l2_buffer
        entered_materialize = threading.Event()
        proceed = threading.Event()
        real_materialize = Worker._materialize_l2_args

        def _blocking_materialize(self, args):
            entered_materialize.set()
            proceed.wait(timeout=5)
            return real_materialize(self, args)

        monkeypatch.setattr(Worker, "_materialize_l2_args", _blocking_materialize)

        submit_thread = threading.Thread(target=lambda: w._submit_l2_locked(3, _buffer_args(buf), CallConfig()))
        submit_thread.start()
        assert entered_materialize.wait(timeout=5)

        try:
            with pytest.raises(RuntimeError, match="in-flight L2 run"):
                w.release_buffer(buf)
        finally:
            proceed.set()
            submit_thread.join(timeout=5)
        assert not buf.closed


class TestReleaseBufferL2InFlight:
    def test_rejects_while_an_l2_run_is_in_flight(self, l2_buffer):
        w, buf = l2_buffer
        w._chip_run_touched_identities[1] = {buf.identity}
        with pytest.raises(RuntimeError, match="in-flight L2 run"):
            w.release_buffer(buf)
        assert not buf.closed
        assert w._buffers.get(buf.identity) is buf  # rejection must not half-apply the registry drop

    def test_succeeds_once_the_l2_run_is_gone(self, l2_buffer):
        w, buf = l2_buffer
        w._chip_run_touched_identities[1] = {buf.identity}
        del w._chip_run_touched_identities[1]
        w.release_buffer(buf)
        assert buf.closed
        assert buf.identity not in w._buffers


class TestReleaseBufferReexport:
    def test_release_drops_the_forwarding_handle_for_the_identity(self):
        # _reexport memoizes a forwarding handle per source backing, and that handle keeps answering
        # to_descriptor() after its backing is gone -- a later forward of the same identity would
        # hand a child a descriptor for a name the owner has already unlinked.
        w, buf = _l3_with_registered_buffer()
        handle = w._reexport(buf.to_descriptor())
        assert w._reexport_by_source[buf.identity] is handle
        w.release_buffer(buf)
        assert buf.identity not in w._reexport_by_source

    def test_close_clears_the_forwarding_handles(self, monkeypatch):
        # The same cache at teardown: it holds an entry per backing ever forwarded, so leaving it
        # out of close()'s cleanup table keeps every one of them alive for the Worker's lifetime.
        with fake_chip_l3(monkeypatch, device_ids=(0,)) as w:
            buf = w.create_buffer(64)
            w._reexport(buf.to_descriptor())
            assert w._reexport_by_source
        assert not w._reexport_by_source


class TestReleaseBufferImportBroadcast:
    def test_broadcasts_to_a_real_forked_chip_child_without_error(self, monkeypatch, capsys):
        # Exercises the real wire round-trip against a live forked chip child (device-free via the
        # fake-chip-L3 harness, but _run_chip_main_loop and its ImportRegistry are production code,
        # not faked): the new _CTRL_IMPORT_RELEASE sub_cmd must reach the child's handle_control and
        # return cleanly, proving the sub_cmd numbering and CanonicalIdentity wire packing agree on
        # both ends rather than just in the mocked unit tests above.
        with fake_chip_l3(monkeypatch, device_ids=(0,)) as w:
            buf = w.create_buffer(64)
            w.release_buffer(buf)
        assert "reported errors" not in capsys.readouterr().err
