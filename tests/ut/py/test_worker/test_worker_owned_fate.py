# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker-owned fate: sweep record, dead peer, and the three refusal messages."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import pytest
from simpler import comm_region
from simpler import worker as worker_module
from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited
from simpler.comm_provider import (
    ProviderCleanupFailure,
    ProviderReleaseResult,
    ProviderReleaseStatus,
    RegionCleanupCause,
    RegionOperationKind,
    RegionPartKind,
)
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp, WorkerOwnedRegionReason

from test_worker import test_worker_chip_orch_comm as _chip_tests
from test_worker.test_worker_chip_orch_comm import _make_started_sim_worker, _release_started_worker


@pytest.fixture(autouse=True)
def _fake_region_runtime_facts(monkeypatch):
    real_posix_object_size = worker_module._posix_object_size

    def _posix_object_size(token: str) -> int:
        recorded = _chip_tests._FAKE_POSIX_OBJECT_SIZES.get(str(token))
        if recorded is not None:
            return int(recorded)
        return real_posix_object_size(token)

    monkeypatch.setattr(worker_module, "_posix_object_size", _posix_object_size)
    monkeypatch.setattr(worker_module, "_region_vmm_granularity", lambda _device_id: 1)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda *_args: 99)
    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_mapped_base", lambda _handle: 0)


_CHIP_PID = 424242


def _message_run(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the previous run failed; "
        "release it and create another"
    )


def _message_peer(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the chip process "
        "released its provider resources; do not use it"
    )


def _message_unknown(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable; the fate of its device memory "
        "is unknown; you can rebuild the Worker"
    )


def _assert_unknown_text(text: str, region_id: int) -> None:
    assert text == _message_unknown(region_id)
    assert "reclaimed" not in text
    assert "not reclaimed" not in text
    assert "leaked" not in text
    assert "freed" not in text


def _host_payload():
    storage = ctypes.create_string_buffer(b"\x11" * 16)
    payload = wrap_fork_inherited(ctypes.addressof(storage), 16, mint_owner_instance_id(), 1, "L3")
    return storage, payload


def test_missing_procfs_on_non_linux_does_not_signal_child_exit(monkeypatch):
    monkeypatch.setattr(worker_module.sys, "platform", "darwin")
    assert worker_module._proc_status_state(_CHIP_PID) == ""


def _script_proc(monkeypatch, state: str | None) -> list[int]:
    seen: list[int] = []

    def read(pid: int) -> str | None:
        seen.append(int(pid))
        return state

    monkeypatch.setattr(worker_module, "_proc_status_state", read)
    return seen


def _owned_region(worker):
    return worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)


def _released_result(resource_id: int) -> ProviderReleaseResult:
    return ProviderReleaseResult(provider_resource_id=int(resource_id), status=ProviderReleaseStatus.RELEASED)


def _publish_partial(buf, resource_id, failed_part):
    """Publish the same per-part terminal report as a failed child sweep."""
    failure = ProviderCleanupFailure(failed_part, RegionOperationKind.RELEASE, RegionCleanupCause.BACKEND_ERROR)
    result = ProviderReleaseResult(resource_id, ProviderReleaseStatus.CLEANUP_INCOMPLETE, (failure,))
    worker_module._publish_provider_sweep_report(buf, (result,))


class _ClosingRegistry:
    def close(self) -> None:
        raise RuntimeError("import registry close failed")


class _SweepStore:
    def __init__(self, resource_id: int) -> None:
        self._resource_id = int(resource_id)

    def sweep(self) -> tuple[ProviderReleaseResult, ...]:
        return (_released_result(self._resource_id),)


class _EmptyDomains:
    domains: dict[int, object] = {}


def test_other_teardown_step_still_publishes_the_sweep_report(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance.note_run_failed()
        resource_id = int(region._instance.provider_resource_id)
        registry: Any = _ClosingRegistry()
        domains: Any = _EmptyDomains()
        store: Any = _SweepStore(resource_id)
        chip: Any = SimpleNamespace()
        with pytest.raises(RuntimeError) as exc:
            worker_module._teardown_chip_process_resources(registry, chip, domains, store, shm.buf)
        assert f"{exc.value}" == "chip process resource teardown failed: import registry close failed"
        report = worker_module._read_provider_sweep_report(shm.buf)
        assert report == {
            resource_id: (worker_module._SWEEP_PART_RELEASED, worker_module._SWEEP_PART_RELEASED),
        }
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        worker._sweep_region_instances()
        assert seen == []
        assert fake.release_calls == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        assert region._instance.state is RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)


def test_sweep_report_does_not_absorb_process_interrupts(monkeypatch):
    def interrupted(*_args):
        raise KeyboardInterrupt()

    with memoryview(bytearray(worker_module.MAILBOX_FRAME_SIZE)) as buf:
        monkeypatch.setattr(worker_module, "_mailbox_store_i32", interrupted)
        monkeypatch.setattr(worker_module, "_mailbox_load_i32", interrupted)
        with pytest.raises(KeyboardInterrupt):
            worker_module._publish_provider_sweep_report(buf, ())
        with pytest.raises(KeyboardInterrupt):
            worker_module._read_provider_sweep_report(buf)


def test_short_or_released_mailbox_cannot_publish_a_report():
    with memoryview(bytearray(1)) as buf:
        worker_module._publish_provider_sweep_report(buf, ())
        assert worker_module._read_provider_sweep_report(buf) is None
    assert worker_module._read_provider_sweep_report(buf) is None


def test_a_record_past_capacity_publishes_nothing():
    storage = ctypes.create_string_buffer(worker_module.MAILBOX_FRAME_SIZE)
    buf = memoryview(storage)
    results = tuple(_released_result(index) for index in range(1, worker_module._SWEEP_REPORT_CAPACITY + 2))
    worker_module._publish_provider_sweep_report(buf, results)
    assert worker_module._read_provider_sweep_report(buf) is None
    schema = worker_module._mailbox_load_i32(
        worker_module._buffer_field_addr(buf, worker_module._OFF_SWEEP_REPORT_SCHEMA)
    )
    assert schema == 0


def test_run_failed_and_zombie_peer_raises_unknown_and_covers_the_reason(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance.note_run_failed()
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "Z")
        storage, payload = _host_payload()
        before = bytes(storage)
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, payload, nbytes=8)
        _assert_unknown_text(f"{exc.value}", region.region_id)
        assert reads == []
        assert bytes(storage) == before
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)


def test_run_failed_and_living_peer_raises_run_failed(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance.note_run_failed()
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "S")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        assert f"{exc.value}" == _message_run(region.region_id)
        assert reads == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
    finally:
        _release_started_worker(worker, shm)


def test_peer_released_raises_peer_message_without_reading_proc(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance.note_peer_released()
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        assert f"{exc.value}" == _message_peer(region.region_id)
        assert seen == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
    finally:
        _release_started_worker(worker, shm)


def test_descriptor_scalars_does_not_read_proc_for_a_zombie(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance.note_run_failed()
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.descriptor_scalars()
        assert f"{exc.value}" == _message_run(region.region_id)
        assert seen == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
    finally:
        _release_started_worker(worker, shm)


def test_held_counter_notify_and_test_do_not_call_the_binding_after_the_peer_dies(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    notifies: list[object] = []
    tests: list[object] = []
    reads: list[object] = []
    writes: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_region_counter_notify", lambda *args: notifies.append(args))
        monkeypatch.setattr(comm_region, "_region_counter_test", lambda *args: tests.append(args) or (True, 0))
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        monkeypatch.setattr(comm_region, "_host_vmm_copy_to", lambda *args: writes.append(args))
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]
        with worker._worker_chip_region_host_access():
            handle = region.counter(0)
            read_entry = region.payload_read
            write_entry = region.payload_write
        assert region._instance.unusable_reason is None
        seen = _script_proc(monkeypatch, "Z")
        storage, payload = _host_payload()
        before = bytes(storage)
        with pytest.raises(RuntimeError) as notify_exc:
            handle.notify(1, NotifyOp.Set)
        assert f"{notify_exc.value}" == _message_unknown(region.region_id)
        with pytest.raises(RuntimeError) as test_exc:
            handle.test(0, WaitCmp.EQ)
        assert f"{test_exc.value}" == _message_unknown(region.region_id)
        with pytest.raises(RuntimeError) as read_exc:
            with worker._worker_chip_region_host_access():
                read_entry(0, payload, 8)
        _assert_unknown_text(f"{read_exc.value}", region.region_id)
        with pytest.raises(RuntimeError) as write_exc:
            with worker._worker_chip_region_host_access():
                write_entry(0, payload, 8)
        assert f"{write_exc.value}" == _message_unknown(region.region_id)
        assert notifies == []
        assert tests == []
        assert reads == []
        assert writes == []
        assert bytes(storage) == before
        assert seen
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)


def test_held_counter_wait_checks_for_a_dead_peer_before_entering_the_binding(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]
        monkeypatch.setattr(comm_region, "_region_counter_wait", lambda *_args: pytest.fail("entered native wait"))
        with worker._worker_chip_region_host_access():
            handle = region.counter(0)
        seen = _script_proc(monkeypatch, "Z")
        with worker._worker_chip_region_host_access(), pytest.raises(RuntimeError) as exc:
            handle.wait(1, WaitCmp.EQ, timeout=1.0)
        _assert_unknown_text(str(exc.value), region.region_id)
        assert seen == [_CHIP_PID]
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize("reason", [WorkerOwnedRegionReason.PEER_RELEASED, WorkerOwnedRegionReason.FATE_UNKNOWN])
def test_sweep_retries_failed_host_mapping_without_sending_provider_release(monkeypatch, reason):
    worker, shm, fake = _make_started_sim_worker()
    try:
        instance = _owned_region(worker)._instance
        other = _owned_region(worker)._instance
        instance._unusable_reason = other._unusable_reason = reason
        registry = worker._region_instance_registry
        payload = instance._payload_attachment
        assert payload is not None
        failure = RuntimeError("payload mapping close failed")

        def fail_close():
            raise failure

        with monkeypatch.context() as patch:
            patch.setattr(payload, "close", fail_close)
            with pytest.raises(RuntimeError, match="payload mapping close failed"):
                worker._sweep_region_instances()
        assert instance.state is RegionInstanceState.CLOSE_FAILED
        assert instance._cleanup_error is failure
        assert instance._payload_attachment is payload
        assert instance._counter_attachment is None
        assert registry.is_worker_owned(instance)
        assert other.state is RegionInstanceState.CLOSED
        assert not registry.is_worker_owned(other)
        assert fake.release_calls == []

        worker._sweep_region_instances()
        assert instance.state is RegionInstanceState.CLOSED
        assert instance._cleanup_error is None
        assert instance._payload_attachment is None
        assert not registry.is_worker_owned(instance)
        assert fake.release_calls == []
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize("other_resource", [False, True])
def test_no_matching_report_and_a_living_peer_still_releases_once(monkeypatch, other_resource):
    """A different allocation's terminal outcome must not suppress this release."""
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance.note_run_failed()
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "R")
        if other_resource:
            _publish_partial(shm.buf, region.region_id + 1, RegionPartKind.PAYLOAD)
        worker._sweep_region_instances()
        assert len(fake.release_calls) == 1
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
        assert region._instance.state is RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize(
    "outcomes",
    [
        pytest.param(None, id="missing_report"),
        pytest.param((), id="missing_resource"),
        pytest.param((worker_module._SWEEP_PART_FAILED, worker_module._SWEEP_PART_RELEASED), id="payload_failed"),
        pytest.param((worker_module._SWEEP_PART_RELEASED, worker_module._SWEEP_PART_NOT_RUN), id="counter_not_run"),
    ],
)
def test_unconfirmed_release_and_a_dead_peer_sends_no_release(monkeypatch, outcomes):
    worker, shm, fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance.note_run_failed()
        worker._chip_pids = [_CHIP_PID]
        if outcomes is not None:
            report = {region.region_id: outcomes} if outcomes else {}
            monkeypatch.setattr(worker_module, "_read_provider_sweep_report", lambda _buf: report)
        seen = _script_proc(monkeypatch, "Z")
        worker._sweep_region_instances()
        assert seen == ([] if outcomes else [_CHIP_PID])
        assert fake.release_calls == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        assert region._instance.state is not RegionInstanceState.LIVE
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        _assert_unknown_text(f"{exc.value}", region.region_id)
        assert reads == []
    finally:
        _release_started_worker(worker, shm)


def test_peer_released_and_fate_unknown_do_not_overwrite_each_other():
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        instance = region._instance
        instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        instance.note_peer_released()
        assert instance.unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        instance.note_fate_unknown()
        assert instance.unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        instance.note_fate_unknown()
        assert instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        instance.note_peer_released()
        assert instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        instance.note_run_failed()
        assert instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize("release_path", ["explicit", "close", "retry"])
@pytest.mark.parametrize(
    "outcome, reason",
    [
        ("reported", WorkerOwnedRegionReason.PEER_RELEASED),
        ("partial", WorkerOwnedRegionReason.FATE_UNKNOWN),
        ("exited", WorkerOwnedRegionReason.FATE_UNKNOWN),
        ("live", None),
    ],
)
def test_release_checks_peer_after_last_unmap(monkeypatch, release_path, outcome, reason):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        instance = region._instance
        attachment = instance._counter_attachment
        assert attachment is not None
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "S")
        original_close = attachment.close
        attempts = []

        def set_peer_state():
            if outcome == "partial":
                _publish_partial(shm.buf, region.region_id, RegionPartKind.COUNTER)
                return
            if outcome == "reported":
                assert shm.buf is not None
                worker_module._publish_provider_sweep_report(shm.buf, (_released_result(region.region_id),))
            if outcome != "live":
                _script_proc(monkeypatch, "Z")

        def unmap():
            attempts.append(instance.provider_resource_id)
            if release_path == "retry" and len(attempts) == 1:
                raise RuntimeError("unmap failed")
            original_close()
            if release_path != "retry":
                set_peer_state()

        monkeypatch.setattr(attachment, "close", unmap)
        if release_path == "retry":
            with pytest.raises(RuntimeError, match="unmap failed"):
                worker._release_owned_worker_chip_region(region)
            assert fake.release_calls == []
            assert instance.state is RegionInstanceState.CLOSE_FAILED
            assert instance._counter_attachment is attachment
            assert not worker._region_instance_registry.live_worker_owned()
            set_peer_state()
        if release_path == "explicit":
            worker._release_owned_worker_chip_region(region)
        worker._sweep_region_instances()
        worker._sweep_region_instances()

        assert attempts == [region.region_id] * (2 if release_path == "retry" else 1)
        assert fake.release_calls == ([(0, region.region_id)] if outcome == "live" else [])
        assert instance.state is RegionInstanceState.CLOSED
        assert instance._payload_attachment is instance._counter_attachment is None
        assert not worker._region_instance_registry.is_worker_owned(instance)
        assert instance.unusable_reason is reason
    finally:
        _release_started_worker(worker, shm)


def test_release_honors_report_published_during_exit_check(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]

        def exit_with_report(pid):
            assert pid == _CHIP_PID
            assert shm.buf is not None
            worker_module._publish_provider_sweep_report(shm.buf, (_released_result(region.region_id),))
            return "Z"

        monkeypatch.setattr(worker_module, "_proc_status_state", exit_with_report)
        worker._release_owned_worker_chip_region(region)
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        assert region._instance.state is RegionInstanceState.CLOSED
        assert fake.release_calls == []
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize("read_first", [False, True], ids=["close", "read_then_close"])
@pytest.mark.parametrize("report", ["complete", "partial", "other_resource", "missing"])
def test_exit_verdict_is_independent_of_first_access(monkeypatch, read_first, report):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]
        assert shm.buf is not None
        if report == "partial":
            outcomes = (worker_module._SWEEP_PART_RELEASED, worker_module._SWEEP_PART_NOT_RUN)
            monkeypatch.setattr(worker_module, "_read_provider_sweep_report", lambda _buf: {region.region_id: outcomes})
        elif report != "missing":
            resource_id = region.region_id + int(report == "other_resource")
            worker_module._publish_provider_sweep_report(shm.buf, (_released_result(resource_id),))
        _script_proc(monkeypatch, "Z")
        expected = (
            WorkerOwnedRegionReason.PEER_RELEASED if report == "complete" else WorkerOwnedRegionReason.FATE_UNKNOWN
        )
        if read_first:
            with worker._worker_chip_region_host_access(), pytest.raises(RuntimeError) as exc:
                region.payload_read(0, bytearray(8))
            message = _message_peer if report == "complete" else _message_unknown
            assert str(exc.value) == message(region.region_id)
            assert region._instance.unusable_reason is expected
        worker._sweep_region_instances()
        worker._sweep_region_instances()
        assert region._instance.unusable_reason is expected
        assert region._instance.state is RegionInstanceState.CLOSED
        assert fake.release_calls == []
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize("state", ["R", "S"])
@pytest.mark.parametrize("failed_part", [RegionPartKind.PAYLOAD, RegionPartKind.COUNTER])
@pytest.mark.parametrize("action", ["read", "write", "held_counter", "close", "release"])
def test_partial_sweep_is_terminal_before_child_exit(monkeypatch, state, failed_part, action):
    """A terminal report wins even while the child is still finalizing."""
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, state)
        with worker._worker_chip_region_host_access():
            counter = region.counter(0)
        _publish_partial(shm.buf, region.region_id, failed_part)

        def unexpected_access(*_args):
            pytest.fail("accessed memory after a terminal sweep report")

        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", unexpected_access)
        monkeypatch.setattr(comm_region, "_host_vmm_copy_to", unexpected_access)
        monkeypatch.setattr(comm_region, "_region_counter_notify", unexpected_access)
        if action == "release":
            worker._release_owned_worker_chip_region(region)
        elif action != "close":
            with worker._worker_chip_region_host_access(), pytest.raises(RuntimeError, match="unknown"):
                if action == "held_counter":
                    counter.notify(1, NotifyOp.Set)
                elif action == "read":
                    region.payload_read(0, bytearray(8))
                else:
                    region.payload_write(0, bytes(8))
        worker._sweep_region_instances()
        assert fake.release_calls == []
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        assert region._instance._payload_attachment is region._instance._counter_attachment is None
        assert region._instance.state is RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)
