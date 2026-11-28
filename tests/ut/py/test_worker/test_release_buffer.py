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
(``_submit_l2_locked``) is a separate run-id namespace that never touches
``_accepted_run_handles``/``_submit_mu`` at all, so it gets its own parallel tracking dict
(``_chip_run_touched_identities``, mirroring ``_chip_runs``' own add/remove lifecycle) and its
own independent check in ``release_buffer``.
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from _task_interface import DataType, TensorArgType
from simpler.buffer import AccessMode, create_host_shared_buffer, mint_owner_instance_id, re_export, wrap_device_malloc
from simpler.orchestrator import Orchestrator
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import ArgDirection, CallConfig, ChipCallable, TaskArgs, Tensor
from simpler.worker import RunHandle, Worker, _Lifecycle, _RunResources

from ._harness import ObservedCondition, fake_chip_l3
from ._harness import _FakeChipImpl as ForkedChip
from .test_host_worker import _FakeNativeRunImpl

_F32 = 0  # DataType.FLOAT32 value
_OID = mint_owner_instance_id()


def _l3() -> Worker:
    return Worker(level=3, num_sub_workers=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")


def _buffer_args(buf) -> TaskArgs:
    args = TaskArgs()
    args.add_tensor(buf.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
    return args


def _fake_orchestrator(w: Worker, monkeypatch: pytest.MonkeyPatch) -> Orchestrator:
    import simpler.orchestrator as orch_mod  # noqa: PLC0415

    def _fake_require_handle(callable_handle, *, kind, expected_namespace=None, **_kw):
        # Per-API metadata, not one blanket tuple: a SUB submit resolves a LOCAL_PYTHON callable
        # and a NEXT_LEVEL submit a LOCAL_CHIP one, so a fake that answered NEXT_LEVEL/LOCAL_CHIP
        # for both would let a SUB test pass over an impossible dispatch contract.
        if kind.startswith("orch.submit_sub"):
            return (b"d" * 32, "SUB", "LOCAL_PYTHON", ())
        return (b"d" * 32, "NEXT_LEVEL", "LOCAL_CHIP", (0,))

    monkeypatch.setattr(orch_mod, "_require_handle", _fake_require_handle)
    monkeypatch.setattr(Worker, "_prepare_ccu_submission", lambda _self, _handle, _workers, args, **_kwargs: args)
    return Orchestrator(MagicMock(), w)


class TestTouchedIdentityTracking:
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


def _mpi_l3():
    w = _l3()
    w._mpi_direct_worker_ids = [0]
    w._worker = MagicMock()
    w._lifecycle = _Lifecycle.READY
    return w


class TestDirectMPIHostLifetime:
    @pytest.mark.parametrize("to_device", [True, False], ids=["h2d", "d2h"])
    def test_copy_pins_only_the_live_host_mapping(self, monkeypatch, to_device):
        w = _mpi_l3()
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
    def test_staged_host_tensor_lives_until_native_fence_or_teardown(self, monkeypatch, abandon):
        w = _mpi_l3()
        o = _fake_orchestrator(w, monkeypatch)
        w._orch = o
        chip = SimpleNamespace(sig_count=1, sig=lambda _i: ArgDirection.OUT)
        monkeypatch.setattr(w, "_resolve_handle", lambda *_args, **_kwargs: SimpleNamespace(target=chip))
        host = w.create_buffer(64)

        def build(orch, _args, _cfg):
            args = TaskArgs()
            args.add_tensor(host.tensor((16,), DataType.FLOAT32), TensorArgType.OUTPUT)
            orch.submit_next_level(object(), args, worker=0)
            if abandon:
                raise ValueError("stop graph")

        try:
            if abandon:
                o._o._fail_run_submission.side_effect = RuntimeError("no cancellation acknowledgement")
                with pytest.raises(ValueError, match="stop graph"):
                    w._submit_l3_locked(build, None, CallConfig())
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
        assert w._buffers.get(int(buf.identity.buffer_id)) is buf
        w._abandoned_run_handles.clear()
        w.release_buffer(buf)  # cleanup

    def test_rejects_while_in_flight(self):
        w, buf = _l3_with_registered_buffer()
        w._accepted_run_handles.add(_in_flight_handle(w, buf.identity, done=False))
        with pytest.raises(RuntimeError, match="in-flight run"):
            w.release_buffer(buf)
        assert not buf.closed
        buffer_id = int(buf.identity.buffer_id)
        assert w._buffers.get(buffer_id) is buf  # rejection must not half-apply the registry drop
        w._accepted_run_handles.clear()
        w.release_buffer(buf)  # cleanup

    def test_succeeds_once_run_completed(self):
        w, buf = _l3_with_registered_buffer()
        w._accepted_run_handles.add(_in_flight_handle(w, buf.identity, done=True))
        w.release_buffer(buf)
        assert buf.closed
        assert int(buf.identity.buffer_id) not in w._buffers

    def test_succeeds_with_no_in_flight_runs(self):
        w, buf = _l3_with_registered_buffer()
        w.release_buffer(buf)
        assert buf.closed
        assert int(buf.identity.buffer_id) not in w._buffers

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
                # simulates submit_next_level's _record_touched_identities -- _submit_mu held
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


class _FakeChipImpl:
    """Stands in for ChipWorker._impl: records the dispatch, hands back a run object whose only
    used surface is .wait() (never exercised by these tests, kept for interface completeness)."""

    def __init__(self):
        self.calls: list[tuple[int, object, object]] = []
        self._execution_environment = None

    def _submit_chip_run_direct(self, callable_id, chip_args, cfg):
        self.calls.append((callable_id, chip_args, cfg))
        return SimpleNamespace(wait=lambda timeout: True)

    def _validate_execution_context(self):
        pass


def _l2_with_registered_buffer(nbytes: int = 64):
    """An L2 Worker (its own chip, no fork needed) plus one buffer already registered in
    w._buffers, the way Worker.create_buffer() would leave it."""
    w = Worker(level=2)
    w._chip_worker = _FakeChipImpl()
    buf = w._create_buffer_locked(nbytes)
    return w, buf


class TestL2TouchedIdentityTracking:
    def test_submit_l2_locked_records_touched_identity(self):
        w, buf = _l2_with_registered_buffer()
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        assert handle._run_id is not None
        assert w._chip_run_touched_identities[handle._run_id] == {buf.identity}

    def test_submit_l2_locked_with_no_args_is_empty(self):
        w, _buf = _l2_with_registered_buffer()
        handle = w._submit_l2_locked(3, None, CallConfig())
        assert handle._run_id is not None
        assert w._chip_run_touched_identities[handle._run_id] == set()

    def test_finalize_run_handle_clears_l2_touched_identities(self):
        w, buf = _l2_with_registered_buffer()
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        run_id = handle._run_id
        assert run_id in w._chip_runs
        assert run_id in w._chip_run_touched_identities
        w._finalize_run_handle(handle, run_id, None)
        assert run_id not in w._chip_runs
        assert run_id not in w._chip_run_touched_identities

    @pytest.mark.parametrize("recovery_required", [False, True])
    def test_failed_run_keeps_touched_identity_until_cleanup_proof(self, recovery_required):
        w, buf = _l2_with_registered_buffer()
        handle = w._submit_l2_locked(3, _buffer_args(buf), CallConfig())
        run_id = handle._run_id
        assert run_id is not None
        native = w._chip_runs[run_id]
        native._owner_recovery_required = recovery_required
        native.lane_poisoned = False
        w._finalize_run_handle(handle, run_id, RuntimeError("device execution failed"))
        assert run_id not in w._chip_runs
        if recovery_required:
            assert w._chip_run_touched_identities[run_id] == {buf.identity}
            with pytest.raises(RuntimeError, match="in-flight L2 run"):
                w.release_buffer(buf)
            assert not buf.closed
        else:
            assert run_id not in w._chip_run_touched_identities
            w.release_buffer(buf)
            assert buf.closed

    def test_publishes_touched_identities_before_dispatch_not_after(self):
        # _submit_l2_locked must publish _chip_run_touched_identities BEFORE calling
        # _submit_chip_run_direct, not after -- otherwise a release_buffer() landing in the
        # window between dispatch and publication would see no entry for a run already
        # running on the chip. Block dispatch mid-call and confirm release_buffer already
        # sees (and rejects on) the identity at that point, not only after dispatch returns.
        w, buf = _l2_with_registered_buffer()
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

    def test_publishes_touched_identities_before_materializing_not_after(self, monkeypatch):
        # _submit_l2_locked must publish _chip_run_touched_identities BEFORE calling
        # _materialize_l2_args, not just before dispatch -- _materialize_l2_args is what
        # populates self._chip_import_registry, the very cache release_buffer()'s broadcast
        # pops. A release racing the window between materialize and publication would see no
        # entry, pass its check, and pop a mapping a dispatch already in progress just cached.
        # Block materialize mid-call and confirm release_buffer already rejects at that point.
        w, buf = _l2_with_registered_buffer()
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
    def test_rejects_while_an_l2_run_is_in_flight(self):
        w, buf = _l2_with_registered_buffer()
        w._chip_run_touched_identities[1] = {buf.identity}
        with pytest.raises(RuntimeError, match="in-flight L2 run"):
            w.release_buffer(buf)
        assert not buf.closed
        buffer_id = int(buf.identity.buffer_id)
        assert w._buffers.get(buffer_id) is buf  # rejection must not half-apply the registry drop

    def test_succeeds_once_the_l2_run_is_gone(self):
        w, buf = _l2_with_registered_buffer()
        w._chip_run_touched_identities[1] = {buf.identity}
        del w._chip_run_touched_identities[1]
        w.release_buffer(buf)
        assert buf.closed
        assert int(buf.identity.buffer_id) not in w._buffers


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


@pytest.mark.skipif(sys.platform != "linux", reason="checks each fork child's Linux shared-memory mapping")
def test_release_torch_buffer_while_children_remain_live(monkeypatch, torch_backing_in_process):
    torch = pytest.importorskip("torch")

    def read_chip_input(_chip, cid, chip_args, config, slot, *args, **kwargs):
        assert ctypes.string_at(chip_args.tensor(0).data, 8) == bytes([3, 4, 5, 6, 8, 9, 10, 11])
        lane = _FakeNativeRunImpl()
        lane.completed[slot].set()
        return lane._submit_chip_run_materialized(cid, chip_args, config, slot, *args, **kwargs)

    monkeypatch.setattr(ForkedChip, "_submit_chip_run_materialized", read_chip_input, raising=False)
    with fake_chip_l3(monkeypatch, device_ids=(0, 1), num_sub_workers=1, init=False) as worker:
        original = torch.arange(24, dtype=torch.uint8).share_memory_()[3:19]
        mapping_and_fd = torch_backing_in_process(original)
        source = worker.create_buffer(original)
        del original
        other = worker.create_buffer(torch.full((8,), 99, dtype=torch.uint8).share_memory_())
        stale = re_export(source.to_descriptor())
        args = TaskArgs()
        args.add_tensor(Tensor(source, shapes=(8,), dtype=DataType.UINT8, byte_offset=4), TensorArgType.INOUT)

        def increment(mapped_args):
            torch.frombuffer(mapped_args[0].buffer, dtype=torch.uint8, count=8).add_(1)

        sub = worker.register(increment)
        chip = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="torch_input", binary=b"x", children=[])
        )

        def increment_sub(orch, _args, _config):
            orch.submit_sub(sub, args)

        worker.init()
        pids = [os.getpid(), *worker._chip_pids, *worker._sub_pids]
        assert len(pids) == 4
        assert all(mapping_and_fd(pid) == (True, True) for pid in pids)
        worker.run(increment_sub)

        def read_on_chip(orch, _args, _config):
            params = TaskArgs()
            params.add_tensor(Tensor(source, shapes=(8,), dtype=DataType.UINT8), TensorArgType.INPUT)
            orch.submit_next_level(chip, params, worker=0)

        worker.run(read_on_chip)
        memory = worker.device_memory(worker_id=0)
        resident = memory.malloc(8)
        worker.copy_to(resident, source, src_offset=4, nbytes=8)
        worker.release_buffer(source)
        # Chip 1 inherited the storage without ever importing or copying it.
        assert all(mapping_and_fd(pid) == (False, False) for pid in pids)
        worker.release_buffer(source)
        with pytest.raises(ValueError, match="live Torch Buffer|retiring|released"):
            worker.copy_to(resident, stale, nbytes=8)
        # The resident device allocation and a separate Torch-backed D2H destination remain usable.
        worker.copy_from(other, resident)
        result = worker.create_buffer(8)
        worker.copy_to(resident, other)
        worker.copy_from(result, resident)
        with result.host_view() as view:
            assert bytes(view) == bytes(range(8, 16))
        worker.release_buffer(other)
        worker.release_buffer(result)
        memory.free(resident)
        with pytest.raises((ValueError, RuntimeError), match="released|closed|unknown|in progress"):
            worker.run(increment_sub)


@pytest.mark.skipif(sys.platform != "linux", reason="inspects the Torch mapping retained by a forked child")
def test_release_respects_external_torch_alias_inherited_at_fork(monkeypatch, torch_backing_in_process):
    torch = pytest.importorskip("torch")
    with fake_chip_l3(monkeypatch, init=False) as worker:
        tensor = torch.arange(8, dtype=torch.uint8).share_memory_()
        mapping_and_fd = torch_backing_in_process(tensor)
        buf = worker.create_buffer(tensor)
        alias = tensor[2:]
        del tensor
        worker.init()
        del alias
        worker.release_buffer(buf)
        assert mapping_and_fd(os.getpid()) == (False, False)
        assert mapping_and_fd(worker._chip_pids[0]) == (True, True)


def test_create_torch_buffer_uses_shared_contiguous_storage_before_init(monkeypatch, shared_torch_tensor):
    torch = pytest.importorskip("torch")
    with fake_chip_l3(monkeypatch, init=False) as worker:
        with pytest.raises(ValueError, match="shared CPU"):
            worker.create_buffer(torch.zeros(8))
        bank = shared_torch_tensor(8)
        with pytest.raises(ValueError, match="nonempty contiguous"):
            worker.create_buffer(bank[::2])
        with pytest.raises(ValueError, match="nonempty contiguous"):
            worker.create_buffer(bank[:0])
        source = worker.create_buffer(bank)
        with pytest.raises(ValueError, match="already"):
            worker.create_buffer(bank[1:])
        assert Tensor(source, shapes=(1,), dtype=DataType.UINT8).buffer.identity == source.identity
        worker.release_buffer(source)
        assert source.closed
        assert bank.sum().item() == 0
        reused = worker.create_buffer(bank)
        assert reused.identity != source.identity
        worker.release_buffer(reused)
        worker.init()
        with pytest.raises(RuntimeError, match=r"before init\(\)"):
            worker.create_buffer(bank)


def test_default_mpi_refuses_preinit_torch_buffer(shared_torch_tensor):
    with Worker(level=3, device_ids=[0], platform="a2a3sim") as worker:
        with pytest.raises(ValueError, match="local forked children"):
            worker.create_buffer(shared_torch_tensor(8))


def test_direct_mpi_and_preinit_torch_buffers_are_mutually_exclusive(shared_torch_tensor):
    tensor = shared_torch_tensor(8)
    with (
        Worker(level=3, platform="a2a3sim", device_ids=[0], controller_host="127.0.0.1") as launcher,
        Worker(level=3, num_sub_workers=1) as worker,
    ):
        session = launcher._mpi_direct_session
        assert session is not None
        buf = worker.create_buffer(tensor)
        with pytest.raises(ValueError, match="release Torch-backed Buffers"):
            worker._configure_mpi_direct(session.topology, 1, MagicMock(), start_progress=lambda: None)
        worker.release_buffer(buf)
        worker._configure_mpi_direct(session.topology, 1, MagicMock(), start_progress=lambda: None)
        with pytest.raises(ValueError, match="local forked children"):
            worker.create_buffer(tensor)


def test_close_retires_torch_buffer_without_starting_workers(shared_torch_tensor):
    worker = Worker(
        level=3, device_ids=[0], l2_transport="mailbox", platform="a2a3sim", runtime="tensormap_and_ringbuffer"
    )
    source = worker.create_buffer(shared_torch_tensor(8))
    worker.close()
    assert source.closed


@pytest.mark.parametrize(("missing_kind", "missing_rank", "error_reply"), [("NEXT_LEVEL", 1, False), ("SUB", 0, True)])
def test_release_torch_buffer_retries_only_unconfirmed_children(
    monkeypatch, shared_torch_tensor, missing_kind, missing_rank, error_reply
):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1), num_sub_workers=1, init=False) as worker:
        source = worker.create_buffer(shared_torch_tensor(8))
        stale = re_export(source.to_descriptor())
        worker.init()
        memory = worker.device_memory(worker_id=1)
        resident = memory.malloc(8)

        def partial_release(worker_types, command, *, digest):
            assert worker._worker is not None
            results = []
            for kind in worker_types:
                for rank in range(2 if kind.name == "NEXT_LEVEL" else 1):
                    if (kind.name, rank) == (missing_kind, missing_rank):
                        if error_reply:
                            results.append(
                                SimpleNamespace(worker_type=kind.name, worker_id=rank, ok=False, error_message="busy")
                            )
                    else:
                        confirmed = worker._worker.control_digest_only(kind, rank, command, digest, timeout_s=5)
                        assert confirmed.ok
                        results.append(confirmed)
            return results

        monkeypatch.setattr(worker, "_broadcast_py_control_results", partial_release)
        with pytest.raises(RuntimeError, match=f"unconfirmed.*{missing_kind}.*{missing_rank}"):
            worker.release_buffer(source)
        with pytest.raises(ValueError, match="live Torch Buffer|retiring|released"):
            worker.copy_to(resident, stale, nbytes=8)
        # The child omitted from the first broadcast is the only one that still owes a reply.
        with monkeypatch.context() as patch:
            native = MagicMock(wraps=worker._worker)
            patch.setattr(worker, "_worker", native)
            worker.release_buffer(source)
            worker.release_buffer(source)
            contacted = [(call.args[0].name, call.args[1]) for call in native.control_digest_only.call_args_list]
            assert contacted == [(missing_kind, missing_rank)]
        memory.free(resident)


@pytest.mark.parametrize("initialized", [False, True], ids=["before-fork", "after-fork"])
def test_release_torch_buffer_requires_owner_handle(monkeypatch, shared_torch_tensor, initialized):
    with fake_chip_l3(monkeypatch, init=False) as worker:
        source = worker.create_buffer(shared_torch_tensor(8))
        if initialized:
            worker.init()
        with pytest.raises(ValueError, match="owner|registered|original"):
            worker.release_buffer(re_export(source.to_descriptor()))
        with pytest.raises(ValueError, match="different worker"):
            _l3().release_buffer(source)
        with closing(
            create_host_shared_buffer(source.nbytes, mint_owner_instance_id(), source.identity.buffer_id)
        ) as foreign:
            forwarded = re_export(source.to_descriptor())
            forwarded.backend_kind = foreign.backend_kind
            forwarded.body = foreign.body
            with pytest.raises(ValueError, match="owner|registered|original"):
                worker.release_buffer(forwarded)
            if initialized:
                memory = worker.device_memory(worker_id=0)
                resident = memory.malloc(source.nbytes)
                with pytest.raises(ValueError, match="live Torch Buffer|descriptor"):
                    worker.copy_to(resident, forwarded)
                worker.copy_to(resident, foreign)
                worker.copy_to(resident, source)
                memory.free(resident)
            worker.release_buffer(foreign)
        assert not source.closed
        worker.release_buffer(source)
        worker.release_buffer(source)
        assert source.closed


def test_torch_buffer_copy_cannot_widen_or_switch_views(monkeypatch, shared_torch_tensor, tmp_path):
    with fake_chip_l3(monkeypatch, init=False) as worker:
        torch = pytest.importorskip("torch")
        source = worker.create_buffer(shared_torch_tensor(16)[:8])
        other = worker.create_buffer(torch.from_file(str(tmp_path / "other"), shared=True, size=8, dtype=torch.uint8))
        source.nbytes = 16
        worker.init()
        memory = worker.device_memory(worker_id=0)
        resident = memory.malloc(16)
        with pytest.raises(ValueError, match="live Torch Buffer|descriptor"):
            worker.copy_to(resident, source)
        source.nbytes = 8
        source.identity = other.identity
        with pytest.raises(ValueError, match="live Torch Buffer|descriptor"):
            worker.copy_to(resident, source)
        worker.release_buffer(source)
        worker.copy_to(resident, other)
        worker.release_buffer(other)
        memory.free(resident)


def test_worker_close_drains_torch_buffer_release_acknowledgements(monkeypatch, shared_torch_tensor):
    with fake_chip_l3(monkeypatch, init=False) as worker:
        source = worker.create_buffer(shared_torch_tensor(8))
        worker.init()
        entered_broadcast = threading.Event()
        close_draining = threading.Event()
        broadcast = worker._broadcast_py_control_results
        monkeypatch.setattr(
            worker, "_hierarchical_start_cv", ObservedCondition(worker._hierarchical_start_cv, close_draining)
        )

        def blocking_release(*args, **kwargs):
            entered_broadcast.set()
            assert close_draining.wait(timeout=5)
            return broadcast(*args, **kwargs)

        monkeypatch.setattr(worker, "_broadcast_py_control_results", blocking_release)
        with ThreadPoolExecutor(max_workers=1) as executor:
            release = executor.submit(worker.release_buffer, source)
            assert entered_broadcast.wait(timeout=5)
            worker.close()
            release.result(timeout=5)
        with pytest.raises(RuntimeError, match="READY"):
            worker.release_buffer(source)


@pytest.mark.parametrize("torch_owned", [False, True], ids=["allocated", "torch"])
def test_rejected_release_keeps_buffer_usable_until_caller_waits(monkeypatch, shared_torch_tensor, torch_owned):
    with ExitStack() as stack:
        started_r, started_w = os.pipe()
        resume_r, resume_w = os.pipe()
        for fd in (started_r, started_w, resume_r, resume_w):
            stack.callback(os.close, fd)

        def held_task(args):
            os.write(started_w, b"1")
            assert os.read(resume_r, 1) == b"1"
            # The view must remain writable after the parent tries to release it.
            view = args[0].buffer.cast("B")
            view[0] += 1

        worker = stack.enter_context(fake_chip_l3(monkeypatch, num_sub_workers=1, init=False))
        if torch_owned:
            buf = worker.create_buffer(shared_torch_tensor(64))
        entry = worker.register(held_task)
        worker.init()
        if not torch_owned:
            buf = worker.create_buffer(64)
        args = TaskArgs()
        args.add_tensor(buf.tensor(shapes=(64,), dtype=DataType.UINT8), TensorArgType.INOUT)

        def schedule(orch, _args, _cfg):
            orch.submit_sub(entry, args)

        run = worker.submit(schedule)
        assert os.read(started_r, 1) == b"1"
        with ThreadPoolExecutor(max_workers=1) as executor:
            rejected = executor.submit(worker.release_buffer, buf)
            try:
                with pytest.raises(RuntimeError, match="in-flight|in use"):
                    rejected.result(timeout=5)
                assert not buf.closed
            finally:
                os.write(resume_w, b"1")
        run.wait()

        os.write(resume_w, b"1")
        worker.run(schedule)
        with buf.host_view() as view:
            assert view[0] == 2
            with pytest.raises(BufferError, match="live CPU exports"):
                worker.release_buffer(buf)
            os.write(resume_w, b"1")
            worker.run(schedule)
            assert view[0] == 3
        worker.release_buffer(buf)
        assert buf.closed
        with pytest.raises(ValueError, match="released"):
            worker.submit(schedule)
