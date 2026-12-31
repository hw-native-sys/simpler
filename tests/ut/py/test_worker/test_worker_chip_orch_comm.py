# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415

import contextlib
import ctypes
import gc
import importlib
import logging
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast
from unittest.mock import MagicMock

import pytest
from simpler import WorkerSpec, comm_region, worker_chip_orch_comm
from simpler import comm_endpoints as ce
from simpler import worker as worker_module
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    mint_owner_instance_id,
    wrap_device_malloc,
    wrap_fork_inherited,
)
from simpler.comm_provider import (
    ProviderReleaseResult,
    ProviderReleaseStatus,
    RegionAllocationResult,
    RegionControlError,
    RegionExportDescriptor,
    RegionPartKind,
    RegionPartLocalView,
)
from simpler.comm_provider_control import DelegatedRegionOperation, parse_request
from simpler.orchestrator import Orchestrator, _callback_frame_for, _callback_run
from simpler.task_interface import DataType
from simpler.worker import (
    _IDLE,
    _OFF_STATE,
    Worker,
    _buffer_field_addr,
    _held_control_reservations,
    _mailbox_store_i32,
)
from simpler.worker_chip_orch_comm import (
    NotifyOp,
    SignalTestResult,
    WaitCmp,
)

from simpler_setup.runtime_builder import RuntimeBuilder
from test_worker._harness import ObservedCondition

LOGGER = logging.getLogger(__name__)
_task_interface_ext = cast(Any, importlib.import_module("_task_interface"))
_TASK_INTERFACE_CPP = Path(__file__).resolve().parents[4] / "python" / "bindings" / "task_interface.cpp"
_WORKER_PY = Path(__file__).resolve().parents[4] / "python" / "simpler" / "worker.py"
_ACCESS_ONBOARD_VMM = 1
_ACCESS_SIM_POSIX_SHM = 2
_TEST_WALL_BUDGET_S = 30.0
_TEST_WALL_BUDGET_NS = int(_TEST_WALL_BUDGET_S * 1_000_000_000)
_FAKE_POSIX_OBJECT_SIZES: dict[str, int] = {}


@pytest.fixture(autouse=True)
def _fake_region_runtime_facts(monkeypatch):
    real_posix_object_size = worker_module._posix_object_size

    def _posix_object_size(token: str) -> int:
        recorded = _FAKE_POSIX_OBJECT_SIZES.get(str(token))
        if recorded is not None:
            return int(recorded)
        return real_posix_object_size(token)

    monkeypatch.setattr(worker_module, "_posix_object_size", _posix_object_size)
    monkeypatch.setattr(worker_module, "_region_vmm_granularity", lambda _device_id: 1)
    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_mapped_base", lambda _handle: 0)


def _vmm_shareable_body(*, device_id: int, shareable_handle: int, mapping_bytes: int) -> bytes:
    return (
        int(device_id).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + int(shareable_handle).to_bytes(8, "little")
        + int(mapping_bytes).to_bytes(8, "little")
    )


def _region_part_descriptor(
    *,
    owner_nonce: bytes,
    buffer_id: int,
    nbytes: int,
    backend_kind: BackendKind,
    body: bytes,
) -> BufferDescriptor:
    space = AddressSpace.HOST if backend_kind is BackendKind.POSIX_SHM else AddressSpace.DEVICE
    return BufferDescriptor(
        CanonicalIdentity(bytes(owner_nonce), int(buffer_id), 1),
        space,
        AccessMode.READWRITE,
        backend_kind,
        int(nbytes),
        body,
    )


def _wait_until(predicate, failure_message: str) -> None:
    deadline = time.monotonic() + _TEST_WALL_BUDGET_S
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(failure_message)
        time.sleep(0.001)


def test_worker_host_mapped_backend_types_are_removed_from_native_implementation():
    source = _TASK_INTERFACE_CPP.read_text(encoding="utf-8")

    for legacy_type in (
        "WorkerHostMappedRegionCleanupErrors",
        "WorkerHostMappedRegionEntry",
        "WorkerHostMappedRegionLease",
        "WorkerHostMappedRegionRegistry",
        "WorkerHostMappedRegionHandle",
        "class WorkerHostMappedRegion",
        "ChipChildOnboardRegionExport",
        "region_vmm_legacy_create",
        "_l3_child_onboard_region_create",
        "_l3_child_onboard_region_close",
    ):
        assert legacy_type not in source


def test_combined_host_worker_chip_region_helpers_are_removed():
    source = _WORKER_PY.read_text(encoding="utf-8")
    for legacy_name in (
        "_HostWorkerChipRegion",
        "_HostWorkerChipRegionStore",
        "_release_host_worker_chip_region",
        "_create_sim_worker_chip_region",
        "_create_onboard_worker_chip_region",
        "_sweep_host_" + "worker_chip" + "_regions",
        "_close_worker_host_mapping",
    ):
        assert legacy_name not in source


def test_old_create_reply_codec_and_combined_mapping_remain_deleted():
    worker_source = _WORKER_PY.read_text(encoding="utf-8")
    region_source = Path(comm_region.__file__).read_text(encoding="utf-8")
    binding_source = _TASK_INTERFACE_CPP.read_text(encoding="utf-8")
    for source in (worker_source, region_source, binding_source):
        for legacy_name in (
            "validate_region_create_reply",
            "decode_region_create_reply",
            "WorkerHostRegionMapping",
            "worker_chip_orch_region_access.h",
            "ChipChildOnboardRegionExport",
            "region_vmm_legacy_create",
        ):
            assert legacy_name not in source
    access_header = (
        Path(__file__).resolve().parents[4]
        / "src"
        / "common"
        / "platform"
        / "include"
        / "host"
        / "worker_chip_orch_region_access.h"
    )
    assert not access_header.exists()


class _FakeDirectCWorker:
    def __init__(
        self,
        *,
        payload_base: int = 0xDEAD_0000,
        counter_base: int = 0xDEAD_1000,
        access_profile: int = _ACCESS_SIM_POSIX_SHM,
        device_id: int = 0,
        shareable_handle: int = 0xABCDEF,
        reply_magic: Optional[int] = None,
        region_id: Optional[int] = None,
        mapping_bytes: Optional[int] = None,
        corrupt_access_profile: bool = False,
        owner_nonce: Optional[bytes] = None,
    ):
        self.create_calls: list[tuple[int, int]] = []
        self.release_calls: list[tuple[int, int]] = []
        self.next_region_id = 1
        self._last_resource_id = 0
        self.payload_base = int(payload_base)
        self.counter_base = int(counter_base)
        self.access_profile = int(access_profile)
        self.device_id = int(device_id)
        self.shareable_handle = int(shareable_handle)
        self.reply_magic = reply_magic
        self.region_id = region_id
        self.mapping_bytes = mapping_bytes
        self.corrupt_access_profile = bool(corrupt_access_profile)
        self.owner_nonce = owner_nonce
        self.allocate_specs: list[Any] = []

    def check_control_payloads_retired(self) -> None:
        return None

    def close(self) -> None:
        return None

    def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
        from simpler.comm_provider_control import (
            DelegatedAllocateReply,
            DelegatedAllocateReplyTag,
            DelegatedRegionOperation,
            DelegatedReleaseReply,
            DelegatedReleaseReplyTag,
            encode_reply,
            parse_request,
            publish_reply,
        )
        from simpler.worker import _CTRL_DELEGATED_REGION

        assert int(sub_cmd) == _CTRL_DELEGATED_REGION
        staged = bytearray(payload)
        envelope = parse_request(staged)
        if envelope.operation is DelegatedRegionOperation.DELEGATED_ALLOCATE:
            self.create_calls.append((int(worker_id), int(sub_cmd)))
            request = envelope.decode_terminal()
            spec = request.spec
            self.allocate_specs.append(spec)
            region_id = int(self.region_id) if self.region_id is not None else self.next_region_id
            if self.region_id is None:
                self.next_region_id += 1
            sim = self.access_profile == _ACCESS_SIM_POSIX_SHM
            if self.corrupt_access_profile:
                sim = not sim
            payload_bytes = int(spec.payload.logical_bytes)
            counter_bytes = int(spec.counter.logical_bytes)
            payload_mapping = payload_bytes if self.mapping_bytes is None else int(self.mapping_bytes)
            counter_mapping = counter_bytes if self.mapping_bytes is None else int(self.mapping_bytes)
            owner_nonce = self.owner_nonce
            if owner_nonce is None:
                raise RuntimeError("FakeDirectCWorker requires owner_nonce")
            if sim:
                payload_token = f"sim-direct-{region_id}-p"
                counter_token = f"sim-direct-{region_id}-c"
                _FAKE_POSIX_OBJECT_SIZES[payload_token] = payload_bytes
                _FAKE_POSIX_OBJECT_SIZES[counter_token] = counter_bytes
                payload_desc = _region_part_descriptor(
                    owner_nonce=owner_nonce,
                    buffer_id=1,
                    nbytes=payload_bytes,
                    backend_kind=BackendKind.POSIX_SHM,
                    body=payload_token.encode("ascii"),
                )
                counter_desc = _region_part_descriptor(
                    owner_nonce=owner_nonce,
                    buffer_id=2,
                    nbytes=counter_bytes,
                    backend_kind=BackendKind.POSIX_SHM,
                    body=counter_token.encode("ascii"),
                )
            else:
                payload_desc = _region_part_descriptor(
                    owner_nonce=owner_nonce,
                    buffer_id=1,
                    nbytes=payload_bytes,
                    backend_kind=BackendKind.VMM_SHAREABLE,
                    body=_vmm_shareable_body(
                        device_id=self.device_id,
                        shareable_handle=self.shareable_handle,
                        mapping_bytes=max(payload_mapping, payload_bytes),
                    ),
                )
                counter_desc = _region_part_descriptor(
                    owner_nonce=owner_nonce,
                    buffer_id=2,
                    nbytes=counter_bytes,
                    backend_kind=BackendKind.VMM_SHAREABLE,
                    body=_vmm_shareable_body(
                        device_id=self.device_id,
                        shareable_handle=self.shareable_handle + 1,
                        mapping_bytes=max(counter_mapping, counter_bytes),
                    ),
                )
            result = RegionAllocationResult(
                provider_resource_id=max(region_id, 1),
                export_descriptor=RegionExportDescriptor(payload=payload_desc, counter=counter_desc),
            )
            committed = encode_reply(
                DelegatedAllocateReply(
                    tag=DelegatedAllocateReplyTag.ALLOCATED,
                    session_instance_id=envelope.session_instance_id,
                    transaction_id=envelope.transaction_id,
                    result=result,
                    payload_view=RegionPartLocalView(RegionPartKind.PAYLOAD, self.payload_base, payload_bytes),
                    counter_view=RegionPartLocalView(RegionPartKind.COUNTER, self.counter_base, counter_bytes),
                )
            )
            publish_reply(memoryview(staged), committed)
            if region_id == 0:
                struct.pack_into("<Q", staged, 40, 0)
            if self.reply_magic is not None:
                struct.pack_into("<Q", staged, 0, int(self.reply_magic))
            self._last_resource_id = max(region_id, 1) if region_id != 0 else 0
            return bytes(staged)
        resource_id = int(getattr(self, "_last_resource_id", 1))
        self.release_calls.append((int(worker_id), resource_id))
        committed = encode_reply(
            DelegatedReleaseReply(
                tag=DelegatedReleaseReplyTag.RELEASED,
                session_instance_id=envelope.session_instance_id,
                transaction_id=envelope.transaction_id,
                result=ProviderReleaseResult(
                    provider_resource_id=resource_id,
                    status=ProviderReleaseStatus.RELEASED,
                ),
            )
        )
        publish_reply(memoryview(staged), committed)
        return bytes(staged)


class _EndpointFailingOrch:
    def _begin_run(self):
        return SimpleNamespace(id=1)

    def _scope_begin(self) -> None:
        pass

    def _scope_end(self) -> None:
        pass

    def _close_run_submission(self, run_id: int) -> None:
        assert run_id == 1

    def _fail_run_submission(self, run_id: int) -> None:
        assert run_id == 1

    def _wait_run(self, task) -> None:
        assert task.id == 1
        raise RuntimeError(
            "child failed: L3-L2 endpoint error op=signal_wait kind=3 region=2 "
            "counter_addr=0x200000 counter_operand=7 observed_counter=0 msg=wait timed out"
        )

    def _release_run(self, run_id: int) -> None:
        assert run_id == 1


def _make_started_sim_worker() -> tuple[Worker, SharedMemory, _FakeDirectCWorker]:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    shm = SharedMemory(create=True, size=worker_module.mailbox_size(worker_module._BOOTSTRAP_SETS))
    assert shm.buf is not None
    _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
    fake_c_worker = _FakeDirectCWorker()
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = fake_c_worker
    worker._next_level_worker_ids = [0]
    worker._chip_shms = [shm]
    worker._ensure_local_device_endpoint_identities()
    fake_c_worker.owner_nonce = worker._device_endpoint_identities[(0, ce.DEVICE_AICPU)][0]
    return worker, shm, fake_c_worker


def _make_started_onboard_worker(monkeypatch, *, supports_map=True) -> tuple[Worker, SharedMemory, _FakeDirectCWorker]:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=2)]),
        transport="mailbox",
        platform="a2a3",
        runtime="tensormap_and_ringbuffer",
    )
    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_bind_device", lambda _device_id: None)
    monkeypatch.setattr(
        worker_module, "_worker_host_counter_map_supported", lambda device_id: device_id == 2 and supports_map
    )
    shm = SharedMemory(create=True, size=worker_module.mailbox_size(worker_module._BOOTSTRAP_SETS))
    assert shm.buf is not None
    _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
    fake_c_worker = _FakeDirectCWorker(
        access_profile=_ACCESS_ONBOARD_VMM,
        device_id=2,
    )
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = fake_c_worker
    worker._next_level_worker_ids = [0]
    worker._chip_shms = [shm]
    worker._ensure_local_device_endpoint_identities()
    fake_c_worker.owner_nonce = worker._device_endpoint_identities[(0, ce.DEVICE_AICPU)][0]
    return worker, shm, fake_c_worker


def test_sim_direct_region_uses_lifecycle_control_and_worker_host_metadata(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_sim",
            lambda token, mapping_bytes, owner_token: calls.append(("import", token, mapping_bytes, owner_token)) or 99,
        )
        monkeypatch.setattr(
            comm_region,
            "_host_vmm_copy_to",
            lambda handle, offset, src, nbytes: calls.append(("write", handle, offset, src, nbytes)),
        )
        monkeypatch.setattr(
            comm_region,
            "_host_vmm_copy_from",
            lambda handle, offset, dst, nbytes: calls.append(("read", handle, offset, dst, nbytes)),
        )
        monkeypatch.setattr(
            comm_region,
            "_region_counter_notify",
            lambda handle, offset, value, op: calls.append(("notify", handle, offset, value, op)),
        )
        monkeypatch.setattr(
            comm_region,
            "_region_counter_test",
            lambda handle, offset, value, cmp: (calls.append(("test", handle, offset, value, cmp)) or (True, 7)),
        )

        region = worker._create_worker_chip_region(0, 64, 128)
        payload = wrap_fork_inherited(0x1234_0000, 16, mint_owner_instance_id(), 1, "L3")
        with worker._control_reservation("test_sim_direct_region"):
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(8, payload, nbytes=8)
            result = region.counter(64).test(7, WaitCmp.EQ)
            region.counter(64).notify(3, NotifyOp.Set)

        assert len(fake_c_worker.create_calls) == 1
        assert region.descriptor_scalars() == [0x4C334C3200030000, 1, 0xDEAD_0000, 64, 0xDEAD_1000, 128]
        assert 99 not in region.descriptor_scalars()
        assert region._instance._payload_attachment is not None
        assert region._instance._counter_attachment is not None
        assert int(region._instance._payload_attachment.native_lease) == 99
        assert int(region._instance._counter_attachment.native_lease) == 99
        assert int(region._instance._payload_attachment.native_lease) != region.descriptor.payload_base
        assert calls[0][:3] == ("import", "sim-direct-1-p", 64)
        assert calls[1][:3] == ("import", "sim-direct-1-c", 128)
        assert calls[0][3].startswith(worker._owner_id)
        assert calls[1][3].startswith(worker._owner_id)
        assert calls[0][3] != calls[1][3]
        assert calls[2][0:3] == ("write", 99, 0)
        assert calls[3][0:3] == ("read", 99, 8)
        assert calls[4] == ("test", 99, 64, 7, int(WaitCmp.EQ))
        assert calls[5] == ("notify", 99, 64, 3, int(NotifyOp.Set))
        assert result == SignalTestResult(matched=True, observed=7)
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


@pytest.mark.parametrize("supports_map", [True, False], ids=["mapped", "baseline"])
def test_onboard_region_imports_counter_with_planned_access(monkeypatch, supports_map):
    worker, shm, fake_c_worker = _make_started_onboard_worker(monkeypatch, supports_map=supports_map)
    calls: list[tuple] = []
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_onboard",
            lambda *args: calls.append(("import_onboard", *args)) or 123,
        )
        monkeypatch.setattr(
            comm_region,
            "_region_counter_notify",
            lambda handle, offset, value, op: calls.append(("notify", handle, offset, value, op)),
        )

        region = worker._create_worker_chip_region(0, 64, 128)
        with worker._control_reservation("test_onboard_direct_region"):
            region.counter(64).notify(9, NotifyOp.Set)

        assert len(fake_c_worker.create_calls) == 1
        assert region.descriptor_scalars() == [0x4C334C3200030000, 1, 0xDEAD_0000, 64, 0xDEAD_1000, 128]
        assert 123 not in region.descriptor_scalars()
        assert region._instance._payload_attachment is not None
        assert int(region._instance._payload_attachment.native_lease) == 123
        assert calls[0][:4] == ("import_onboard", 2, 0xABCDEF, 64)
        assert calls[1][:4] == ("import_onboard", 2, 0xABCDEF + 1, 128)
        assert calls[0][4] == region._instance._payload_attachment.import_owner
        assert calls[1][4] == region._instance._counter_attachment.import_owner
        assert calls[0][5:] == (False, False)
        assert calls[1][5:] == (supports_map, not supports_map)
        assert calls[2] == ("notify", 123, 64, 9, int(NotifyOp.Set))
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_sim_direct_create_sends_projected_vmm_window_spec(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_sim",
            lambda _token, _mapping_bytes, _owner_token: 99,
        )

        region = worker._create_worker_chip_region(0, 64, 128)

        assert len(fake_c_worker.allocate_specs) == 1
        spec = fake_c_worker.allocate_specs[0]
        assert spec.payload.planned_backing_kind is BackendKind.VMM_SHAREABLE
        assert spec.counter.planned_backing_kind is BackendKind.VMM_SHAREABLE
        assert spec.payload.logical_bytes == 64
        assert spec.counter.logical_bytes == 128
        assert region.region_id == 1
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_sim_direct_create_import_failure_rolls_back_l2_host_region(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_sim",
            lambda _token, _mapping_bytes, _owner_token: (_ for _ in ()).throw(RuntimeError("import failed")),
        )

        with pytest.raises(RuntimeError, match="import failed"):
            worker._create_worker_chip_region(0, 64, 128)

        assert fake_c_worker.create_calls
        assert fake_c_worker.release_calls == [(0, 1)]
        assert worker._region_instance_registry._instances == {}
        assert worker._delegated_session_fatal is None
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_direct_create_decode_failure_rolls_back_l2_host_region():
    worker, shm, fake_c_worker = _make_started_sim_worker()
    fake_c_worker.access_profile = _ACCESS_ONBOARD_VMM
    try:
        with pytest.raises(RuntimeError, match="committed actual backend is not the legal lowering"):
            worker._create_worker_chip_region(0, 64, 128)

        assert fake_c_worker.release_calls == []
        assert worker._region_instance_registry._instances == {}
        assert worker._delegated_session_fatal is not None
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


@pytest.mark.parametrize(
    ("reply_updates", "exc_type", "match", "released_id"),
    [
        ({"reply_magic": 0xBAD}, RegionControlError, "unsupported delegated-region version", None),
        (
            {"reply_magic": 0x4C334C3200020000},
            RegionControlError,
            "unsupported delegated-region version",
            None,
        ),
        ({"region_id": 0}, RegionControlError, "ALLOCATED requires a resource id", None),
        (
            {"access_profile": _ACCESS_ONBOARD_VMM},
            RuntimeError,
            "committed actual backend is not the legal lowering",
            None,
        ),
    ],
)
def test_direct_create_validation_failure_rolls_back_l2_host_region(reply_updates, exc_type, match, released_id):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    for name, value in reply_updates.items():
        setattr(fake_c_worker, name, value)
    try:
        with pytest.raises(exc_type, match=match):
            worker._create_worker_chip_region(0, 64, 128)

        assert fake_c_worker.release_calls == ([] if released_id is None else [(0, released_id)])
        assert worker._region_instance_registry._instances == {}
        assert worker._delegated_session_fatal is not None
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_onboard_direct_mapping_bytes_cover_each_independent_part(monkeypatch):
    worker, shm, fake_c_worker = _make_started_onboard_worker(monkeypatch)
    fake_c_worker.mapping_bytes = 191
    calls: list[tuple] = []
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_onboard",
            lambda *args: calls.append(args) or 123,
        )

        region = worker._create_worker_chip_region(0, 64, 128)

        assert [call[:3] for call in calls] == [(2, 0xABCDEF, 191), (2, 0xABCDEF + 1, 191)]
        assert [call[4:] for call in calls] == [(False, False), (True, False)]
        assert region._instance._payload_attachment is not None
        assert int(region._instance._payload_attachment.native_lease) == 123
        assert int(region._instance._counter_attachment.native_lease) == 123
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_onboard_direct_mapping_allows_granularity_aligned_mapping(monkeypatch):
    worker, shm, fake_c_worker = _make_started_onboard_worker(monkeypatch)
    fake_c_worker.mapping_bytes = 65536
    calls: list[tuple] = []
    try:
        monkeypatch.setattr(
            worker_module,
            "_worker_host_mapped_region_import_onboard",
            lambda *args: calls.append(args) or 123,
        )

        region = worker._create_worker_chip_region(0, 64, 128)

        assert [call[:3] for call in calls] == [(2, 0xABCDEF, 65536), (2, 0xABCDEF + 1, 65536)]
        assert [call[4:] for call in calls] == [(False, False), (True, False)]
        assert region._instance._payload_attachment is not None
        assert int(region._instance._payload_attachment.native_lease) == 123
        assert int(region._instance._counter_attachment.native_lease) == 123
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_direct_region_create_rolls_back_when_compat_wrapper_fails(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    close_calls: list[int] = []
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55)
    monkeypatch.setattr(
        comm_region,
        "_worker_host_mapped_region_close",
        lambda handle: close_calls.append(int(handle)),
    )
    monkeypatch.setattr(
        worker_module,
        "worker_chip_orch_region_desc_from_local_views",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt("interrupted wrapper publication")),
    )

    try:
        with pytest.raises(KeyboardInterrupt, match="interrupted wrapper publication"):
            worker._create_worker_chip_region(0, 64, 128)

        assert worker._region_instance_registry._instances == {}
        assert resources.requires_ordered_cleanup is False
        assert close_calls == [55, 55]
        assert fake_c_worker.release_calls == [(0, 1)]
    finally:
        worker._building_run_resources = None
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_direct_region_create_mapping_rollback_failure_poisons_worker(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55)
    monkeypatch.setattr(
        comm_region,
        "_worker_host_mapped_region_close",
        lambda _handle: (_ for _ in ()).throw(RuntimeError("mapping close failed")),
    )
    monkeypatch.setattr(
        worker_module,
        "worker_chip_orch_region_desc_from_local_views",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt("interrupted wrapper publication")),
    )

    try:
        with pytest.raises(RuntimeError, match="rollback could not close the L3 Host mapping") as excinfo:
            worker._create_worker_chip_region(0, 64, 128)

        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert not fake_c_worker.release_calls
        assert worker._region_instance_registry._instances
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")
    finally:
        monkeypatch.setattr(comm_region, "_worker_host_mapped_region_close", lambda _handle: None)
        worker._close_worker_chip_orch_comm()
        assert fake_c_worker.release_calls == [(0, 1)]
        shm.close()
        shm.unlink()


def test_unadopted_native_mapping_cleanup_failure_poisons_worker(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    cleanup_errors = iter(("", "native owner cleanup failed"))
    consumed_owner_tokens: list[str] = []
    acknowledgements: list[tuple[str, str]] = []

    def peek_cleanup_error(owner_token: str) -> str:
        consumed_owner_tokens.append(owner_token)
        return next(cleanup_errors)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_peek_cleanup_error", peek_cleanup_error)
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_ack_cleanup_error",
        lambda owner_token, observed: acknowledgements.append((owner_token, observed)),
    )
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_import_sim",
        lambda _token, _size, _owner_token: (_ for _ in ()).throw(KeyboardInterrupt("interrupted native adoption")),
    )

    try:
        with pytest.raises(RuntimeError, match="rollback could not close the L3 Host mapping") as excinfo:
            worker._create_worker_chip_region(0, 64, 128)

        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert "native owner cleanup failed" in str(excinfo.value.__cause__)
        assert consumed_owner_tokens == [worker._owner_id, worker._owner_id]
        assert acknowledgements == [(worker._owner_id, "native owner cleanup failed")]
        assert fake_c_worker.release_calls == [(0, 1)]
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker._require_no_ordered_cleanup_failure("submit")
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_interrupted_cleanup_ack_happens_after_region_rollback(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    cleanup_errors = iter(("", "native owner cleanup failed"))
    ack_interrupt = KeyboardInterrupt("interrupted cleanup acknowledgement")

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda _owner_token: next(cleanup_errors),
    )

    def interrupt_ack(_owner_token: str, _observed: str) -> None:
        assert fake_c_worker.release_calls == [(0, 1)]
        raise ack_interrupt

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", interrupt_ack)
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_import_sim",
        lambda _token, _size, _owner_token: (_ for _ in ()).throw(KeyboardInterrupt("interrupted native adoption")),
    )

    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            worker._create_worker_chip_region(0, 64, 128)

        assert caught.value is ack_interrupt
        assert fake_c_worker.release_calls == [(0, 1)]
        assert worker._ordered_cleanup_error is not None
        assert worker._worker_host_mapped_cleanup_error is not None
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_deferred_native_cleanup_error_only_poisons_owning_worker_on_admission(monkeypatch):
    owner = Worker(WorkerSpec(3))
    peer = Worker(WorkerSpec(3))
    owner._lifecycle = worker_module._Lifecycle.READY
    peer._lifecycle = worker_module._Lifecycle.READY
    errors = {owner._owner_id: "owner mapping cleanup failed"}
    consumed_owner_tokens: list[str] = []

    def peek_cleanup_error(owner_token: str) -> str:
        consumed_owner_tokens.append(owner_token)
        return errors.get(owner_token, "")

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_peek_cleanup_error", peek_cleanup_error)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    with peer._operation_lease("submit"):
        pass

    assert peer._ordered_cleanup_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted") as excinfo:
        with owner._operation_lease("submit"):
            pass

    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert "owner mapping cleanup failed" in str(excinfo.value.__cause__.__cause__)
    assert consumed_owner_tokens == [peer._owner_id, owner._owner_id]


def test_close_consumes_only_its_deferred_native_cleanup_error(monkeypatch):
    owner = Worker(WorkerSpec(3))
    peer = Worker(WorkerSpec(3))
    errors = {owner._owner_id: "owner mapping cleanup failed"}
    consumed_owner_tokens: list[str] = []

    def peek_cleanup_error(owner_token: str) -> str:
        consumed_owner_tokens.append(owner_token)
        return errors.get(owner_token, "")

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_peek_cleanup_error", peek_cleanup_error)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    peer.close()
    with pytest.raises(RuntimeError, match="native L3 Host mapping") as excinfo:
        owner.close()

    assert "owner mapping cleanup failed" in str(excinfo.value.__cause__)
    assert consumed_owner_tokens == [peer._owner_id, peer._owner_id, owner._owner_id, owner._owner_id]


def test_cleanup_error_survives_interrupted_peek_boundary(monkeypatch):
    owner = Worker(WorkerSpec(3))
    peer = Worker(WorkerSpec(3))
    owner._lifecycle = worker_module._Lifecycle.READY
    peer._lifecycle = worker_module._Lifecycle.READY
    errors = {owner._owner_id: "owner mapping cleanup failed"}
    interrupt = KeyboardInterrupt("interrupted native cleanup-error lookup")
    interrupt_owner_once = True

    def peek_cleanup_error(owner_token: str) -> str:
        nonlocal interrupt_owner_once
        if owner_token == owner._owner_id and interrupt_owner_once:
            interrupt_owner_once = False
            raise interrupt
        return errors.get(owner_token, "")

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_peek_cleanup_error", peek_cleanup_error)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    with pytest.raises(KeyboardInterrupt) as caught:
        with owner._operation_lease("submit"):
            pass

    assert caught.value is interrupt
    assert owner._ordered_cleanup_error is None
    assert errors == {owner._owner_id: "owner mapping cleanup failed"}
    with peer._operation_lease("submit"):
        pass
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        with owner._operation_lease("submit"):
            pass
    assert owner._ordered_cleanup_error is owner._worker_host_mapped_cleanup_error
    assert errors == {}


def test_cleanup_error_ack_interrupt_happens_after_poison_publication(monkeypatch):
    owner = Worker(WorkerSpec(3))
    owner._lifecycle = worker_module._Lifecycle.READY
    errors = {owner._owner_id: "owner mapping cleanup failed"}
    interrupt = KeyboardInterrupt("interrupted cleanup-error acknowledgement")
    interrupt_ack_once = True

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        nonlocal interrupt_ack_once
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)
        if interrupt_ack_once:
            interrupt_ack_once = False
            raise interrupt

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    with pytest.raises(KeyboardInterrupt) as caught:
        with owner._operation_lease("submit"):
            pass

    assert caught.value is interrupt
    assert owner._ordered_cleanup_error is owner._worker_host_mapped_cleanup_error
    assert errors == {}
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        with owner._operation_lease("submit"):
            pass


def test_later_native_cleanup_error_is_retained_in_sticky_poison(monkeypatch):
    owner = Worker(WorkerSpec(3))
    owner._lifecycle = worker_module._Lifecycle.READY
    errors: dict[str, str] = {owner._owner_id: "cleanup A"}

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    with pytest.raises(RuntimeError, match="no further work is admitted"):
        with owner._operation_lease("submit"):
            pass

    errors[owner._owner_id] = "cleanup B"
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        with owner._operation_lease("submit"):
            pass

    assert owner._worker_host_mapped_cleanup_error is not None
    assert owner._worker_host_mapped_cleanup_error.__cause__ is not None
    assert str(owner._worker_host_mapped_cleanup_error.__cause__) == "cleanup A; cleanup B"
    assert errors == {}


def test_interrupted_ack_replay_does_not_duplicate_cleanup_detail(monkeypatch):
    owner = Worker(WorkerSpec(3))
    owner._lifecycle = worker_module._Lifecycle.READY
    errors: dict[str, str] = {owner._owner_id: "cleanup A"}
    interrupt = KeyboardInterrupt("interrupted before native acknowledgement")
    interrupt_once = True

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        nonlocal interrupt_once
        if interrupt_once:
            interrupt_once = False
            raise interrupt
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    with pytest.raises(KeyboardInterrupt) as caught:
        with owner._operation_lease("submit"):
            pass
    assert caught.value is interrupt

    with pytest.raises(RuntimeError, match="no further work is admitted"):
        with owner._operation_lease("submit"):
            pass

    assert owner._worker_host_mapped_cleanup_error is not None
    assert owner._worker_host_mapped_cleanup_error.__cause__ is not None
    assert str(owner._worker_host_mapped_cleanup_error.__cause__) == "cleanup A"
    assert errors == {}


def test_late_cleanup_error_after_successful_close_replays_stably(monkeypatch):
    worker = Worker(WorkerSpec(3))
    errors: dict[str, str] = {}

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    worker.close()
    errors[worker._owner_id] = "late owner mapping cleanup failed"

    with pytest.raises(RuntimeError, match="native L3 Host mapping") as first:
        worker.close()
    with pytest.raises(RuntimeError) as replayed:
        worker.close()

    assert replayed.value is first.value
    assert errors == {}


@pytest.mark.parametrize("entry", ["close", "rollback"])
@pytest.mark.parametrize("persistent", [False, True], ids=["transient", "persistent"])
def test_region_recovery_waits_for_both_host_unmaps(monkeypatch, entry, persistent):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    worker._init_owner_thread = threading.current_thread()
    handles = iter((77, 78))
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_import_sim",
        lambda _token, _size, _owner_token: next(handles),
    )
    native_close = MagicMock()
    monkeypatch.setattr(fake_c_worker, "close", native_close)
    close_calls: list[int] = []
    fail_counter_close = True

    def close_mapping(handle: int) -> None:
        nonlocal fail_counter_close
        close_calls.append(int(handle))
        if handle == 78 and fail_counter_close:
            fail_counter_close = persistent
            raise RuntimeError("counter mapping close failed")

    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_close", close_mapping)

    def validate(_descriptor, _lease, *, part, expected_backend_kind):
        if part is RegionPartKind.COUNTER:
            raise comm_region.MaterializationError("injected counter validation failure")

    try:
        if entry == "rollback":
            monkeypatch.setattr(comm_region, "_validate_imported_lease", validate)
            with pytest.raises(comm_region.MaterializationError, match="injected counter validation failure"):
                worker._create_worker_chip_region(0, 64, 128)
        else:
            worker._create_worker_chip_region(0, 64, 128)
            with pytest.raises(RuntimeError, match="counter mapping close failed"):
                worker.close()

        assert not fake_c_worker.release_calls
        native_close.assert_not_called()
        assert worker._region_instance_registry._instances
        assert close_calls.count(77) == close_calls.count(78) == 1

        if persistent:
            with pytest.raises(RuntimeError, match="counter mapping close failed"):
                worker.close()
            assert not fake_c_worker.release_calls
            native_close.assert_not_called()
            assert worker._region_instance_registry._instances
            assert close_calls.count(77) == 1 and close_calls.count(78) == 2
            fail_counter_close = False

        worker.close()
        worker.close()
        assert close_calls.count(77) == 1
        assert close_calls.count(78) == (3 if persistent else 2)
        assert fake_c_worker.release_calls == [(0, 1)]
        native_close.assert_called_once()
        assert not worker._region_instance_registry._instances
    finally:
        with contextlib.suppress(FileNotFoundError):
            shm.close()
            shm.unlink()


def test_concurrent_close_publishes_joiner_cleanup_error_to_every_caller(monkeypatch):
    worker = Worker(WorkerSpec(3))
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = cast(Any, object())
    worker._init_owner_thread = threading.current_thread()
    errors: dict[str, str] = {}
    teardown_started = threading.Event()
    joiner_errors: list[BaseException] = []

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)

    def teardown_tree() -> None:
        errors[worker._owner_id] = "joiner observed mapping cleanup failed"
        teardown_started.set()
        worker._worker = None

    monkeypatch.setattr(worker, "_teardown_ready_tree", teardown_tree)

    def join_close() -> None:
        assert teardown_started.wait(5.0)
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            joiner_errors.append(exc)

    joiner = threading.Thread(target=join_close)
    joiner.start()
    try:
        with pytest.raises(RuntimeError, match="native L3 Host mapping") as owner_error:
            worker.close()
    finally:
        joiner.join(5.0)

    assert not joiner.is_alive()
    assert joiner_errors == [owner_error.value]


def test_cleanup_error_after_final_consume_waits_for_next_close_attempt(monkeypatch):
    worker = Worker(WorkerSpec(3))
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = cast(Any, object())
    worker._init_owner_thread = threading.current_thread()
    errors: dict[str, str] = {}
    late_recorded = threading.Event()
    joiner_waiting = threading.Event()
    joiner_errors: list[BaseException] = []
    has_live_calls = 0

    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)
    monkeypatch.setattr(worker, "_teardown_ready_tree", lambda: setattr(worker, "_worker", None))

    def has_live_resources() -> bool:
        nonlocal has_live_calls
        has_live_calls += 1
        if has_live_calls == 1:
            return True
        if has_live_calls == 2:
            errors[worker._owner_id] = "late owner mapping cleanup failed"
            late_recorded.set()
            assert joiner_waiting.wait(5.0)
        return False

    monkeypatch.setattr(worker, "_has_live_resources", has_live_resources)
    real_close_wait = worker._hierarchical_start_cv.wait
    joiner: threading.Thread

    def close_wait(timeout=None):
        if threading.current_thread() is joiner:
            joiner_waiting.set()
        return real_close_wait(timeout=timeout)

    monkeypatch.setattr(worker._hierarchical_start_cv, "wait", close_wait)

    def join_close() -> None:
        assert late_recorded.wait(5.0)
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            joiner_errors.append(exc)

    joiner = threading.Thread(target=join_close)
    joiner.start()
    try:
        worker.close()
    finally:
        joiner.join(5.0)

    assert not joiner.is_alive()
    assert joiner_errors == []
    assert worker._close_completion is not None
    assert worker._close_completion.error is None
    assert errors == {worker._owner_id: "late owner mapping cleanup failed"}

    with pytest.raises(RuntimeError, match="native L3 Host mapping") as first:
        worker.close()
    with pytest.raises(RuntimeError) as replayed:
        worker.close()
    assert replayed.value is first.value


def test_wrong_thread_close_does_not_consume_owner_cleanup_error(monkeypatch):
    worker = Worker(WorkerSpec(3))
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = cast(Any, object())
    worker._init_owner_thread = threading.current_thread()
    errors = {worker._owner_id: "owner mapping cleanup failed"}
    peeked: list[str] = []
    foreign_errors: list[BaseException] = []

    def peek_cleanup_error(owner_token: str) -> str:
        peeked.append(owner_token)
        return errors.get(owner_token, "")

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_peek_cleanup_error", peek_cleanup_error)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)
    monkeypatch.setattr(worker, "_teardown_ready_tree", lambda: setattr(worker, "_worker", None))

    def close_from_foreign_thread() -> None:
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            foreign_errors.append(exc)

    foreign = threading.Thread(target=close_from_foreign_thread)
    foreign.start()
    foreign.join(5.0)

    assert len(foreign_errors) == 1
    assert "thread that init()'d it" in str(foreign_errors[0])
    assert peeked == []
    assert errors == {worker._owner_id: "owner mapping cleanup failed"}
    with pytest.raises(RuntimeError, match="native L3 Host mapping"):
        worker.close()
    assert errors == {}


def test_cleanup_error_survives_close_drain_timeout_retry(monkeypatch):
    worker = Worker(WorkerSpec(3))
    worker._lifecycle = worker_module._Lifecycle.READY
    worker._worker = cast(Any, object())
    worker._init_owner_thread = threading.current_thread()
    worker._active_ops = 1
    errors = {worker._owner_id: "owner mapping cleanup failed"}

    monkeypatch.setattr(worker_module, "_ROLLBACK_GRACEFUL_TIMEOUT_S", 0.001)
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_peek_cleanup_error",
        lambda owner_token: errors.get(owner_token, ""),
    )

    def acknowledge_cleanup_error(owner_token: str, observed: str) -> None:
        if errors.get(owner_token) == observed:
            errors.pop(owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_ack_cleanup_error", acknowledge_cleanup_error)
    monkeypatch.setattr(worker, "_teardown_ready_tree", lambda: setattr(worker, "_worker", None))

    with pytest.raises(TimeoutError):
        worker.close()
    assert worker._worker_host_mapped_cleanup_error is not None
    assert errors == {}

    worker._active_ops = 0
    with pytest.raises(RuntimeError, match="native L3 Host mapping") as retry:
        worker.close()
    with pytest.raises(RuntimeError) as replayed:
        worker.close()

    assert replayed.value is retry.value


def test_native_mapping_cleanup_errors_are_keyed_by_owner_token():
    owner_token = "owner-a"
    peer_token = "owner-b"
    _task_interface_ext._worker_host_mapped_region_take_cleanup_error(owner_token)
    _task_interface_ext._worker_host_mapped_region_take_cleanup_error(peer_token)

    _task_interface_ext._worker_host_mapped_region_record_cleanup_error_for_test(
        owner_token, "owner mapping cleanup failed"
    )

    assert _task_interface_ext._worker_host_mapped_region_peek_cleanup_error(peer_token) == ""
    observed = _task_interface_ext._worker_host_mapped_region_peek_cleanup_error(owner_token)
    assert observed == "owner mapping cleanup failed"
    _task_interface_ext._worker_host_mapped_region_record_cleanup_error_for_test(owner_token, "later cleanup failed")
    _task_interface_ext._worker_host_mapped_region_ack_cleanup_error(owner_token, observed)
    assert _task_interface_ext._worker_host_mapped_region_peek_cleanup_error(owner_token) == "later cleanup failed"
    _task_interface_ext._worker_host_mapped_region_ack_cleanup_error(owner_token, "later cleanup failed")
    assert _task_interface_ext._worker_host_mapped_region_take_cleanup_error(owner_token) == ""


def test_worker_host_mapped_counter_wait_releases_gil_for_python_notifier():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 64, "counter-wait-test")
        handle = int(owner)

        def notify() -> None:
            _wait_until(
                lambda: _task_interface_ext._worker_host_mapped_region_active_leases(handle) == 1,
                "counter wait never acquired its mapped-region lease",
            )
            _task_interface_ext._worker_host_mapped_counter_notify(handle, 0, 1, int(NotifyOp.Set))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(notify)
            status, error_kind, observed, matched, message = _task_interface_ext._worker_host_mapped_counter_wait(
                handle, 0, 1, int(WaitCmp.EQ), _TEST_WALL_BUDGET_NS
            )
            future.result(timeout=_TEST_WALL_BUDGET_S)

        assert (status, error_kind, observed, matched, message) == (0, 0, 1, True, "")
    finally:
        if handle:
            _task_interface_ext._worker_host_mapped_region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_counter_wait_releases_gil_for_python_notifier():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._region_import_sim(shm.name, 64, "neutral-counter-wait-test")
        handle = int(owner)

        def notify() -> None:
            _wait_until(
                lambda: _task_interface_ext._region_active_leases(handle) == 1,
                "counter wait never acquired its mapped-region lease",
            )
            _task_interface_ext._region_counter_notify(handle, 0, 1, int(NotifyOp.Set))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(notify)
            status, error_kind, observed, matched, message = _task_interface_ext._region_counter_wait(
                handle, 0, 1, int(WaitCmp.EQ), _TEST_WALL_BUDGET_NS
            )
            future.result(timeout=_TEST_WALL_BUDGET_S)

        assert (status, error_kind, observed, matched, message) == (0, 0, 1, True, "")
    finally:
        if handle:
            _task_interface_ext._region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_sim_byte_copy_and_counter_helpers_roundtrip():
    shm = SharedMemory(create=True, size=128)
    handle = 0
    try:
        owner = _task_interface_ext._region_import_sim(shm.name, 128, "neutral-roundtrip-test")
        handle = int(owner)
        src_t = ctypes.c_uint8 * 8
        src = src_t(*range(10, 18))
        dst = src_t()

        _task_interface_ext._host_vmm_copy_to(handle, 16, ctypes.addressof(src), 8)
        _task_interface_ext._host_vmm_copy_from(handle, 16, ctypes.addressof(dst), 8)
        assert bytes(dst) == bytes(range(10, 18))

        _task_interface_ext._region_counter_notify(handle, 64, 3, int(NotifyOp.Set))
        assert _task_interface_ext._region_counter_test(handle, 64, 3, int(WaitCmp.EQ)) == (True, 3)
        _task_interface_ext._region_counter_notify(handle, 64, 4, int(NotifyOp.Add))
        assert _task_interface_ext._region_counter_test(handle, 64, 7, int(WaitCmp.GE)) == (True, 7)
        assert _task_interface_ext._region_counter_wait(handle, 64, 7, int(WaitCmp.EQ), 1_000_000) == (
            0,
            0,
            7,
            True,
            "",
        )

        _task_interface_ext._region_close(handle)
        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._host_vmm_copy_from(handle, 16, ctypes.addressof(dst), 8)
    finally:
        if handle:
            _task_interface_ext._region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_byte_copy_holds_active_lease_until_native_copy_returns():
    shm = SharedMemory(create=True, size=128)
    handle = 0
    try:
        owner = _task_interface_ext._region_import_sim(shm.name, 128, "neutral-byte-copy-lease-test")
        handle = int(owner)
        src_t = ctypes.c_uint8 * 8
        src = src_t(*range(1, 9))
        delayed_copy = _task_interface_ext._host_vmm_copy_to_with_delay_for_test

        def delayed_copy_to() -> None:
            delayed_copy(handle, 16, ctypes.addressof(src), 8, 200)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(delayed_copy_to)
            _wait_until(
                lambda: _task_interface_ext._region_active_leases(handle) == 1,
                "byte copy never acquired its mapped-region lease",
            )

            assert _task_interface_ext._region_active_leases(handle) == 1
            future.result(timeout=_TEST_WALL_BUDGET_S)

        assert _task_interface_ext._region_active_leases(handle) == 0
        assert bytes(cast(memoryview, shm.buf)[16:24]) == bytes(range(1, 9))
    finally:
        if handle:
            _task_interface_ext._region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_counter_wait_timeout_reports_last_observed_value():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._region_import_sim(shm.name, 64, "neutral-counter-timeout-test")
        handle = int(owner)
        _task_interface_ext._region_counter_notify(handle, 0, 0, int(NotifyOp.Set))
        assert _task_interface_ext._region_counter_wait(handle, 0, 1, int(WaitCmp.EQ), 1_000_000) == (
            -1,
            7,
            0,
            False,
            "SIGNAL_WAIT timed out",
        )
    finally:
        if handle:
            _task_interface_ext._region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_import_registry_failure_precedes_mapping_acquisition():
    if not os.path.exists("/proc/self/maps"):
        pytest.skip("requires Linux procfs resource accounting")

    shm = SharedMemory(create=True, size=64)
    shm_token = shm.name.lstrip("/")
    owner_token = "neutral-registry-failure-test"

    def mapped_resource_counts() -> tuple[int, int]:
        fd_count = 0
        for fd_name in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink(f"/proc/self/fd/{fd_name}")
            except OSError:
                continue
            fd_count += shm_token in target
        with open("/proc/self/maps", encoding="utf-8") as maps_file:
            map_count = sum(shm_token in line for line in maps_file)
        return fd_count, map_count

    try:
        baseline = mapped_resource_counts()
        _task_interface_ext._region_take_cleanup_error(owner_token)
        _task_interface_ext._region_fail_next_registry_insert_for_test()

        with pytest.raises(RuntimeError, match="injected mapped-region registry insertion failure"):
            _task_interface_ext._region_import_sim(shm.name, 64, owner_token)

        gc.collect()
        assert mapped_resource_counts() == baseline
        assert _task_interface_ext._region_take_cleanup_error(owner_token) == ""
    finally:
        shm.close()
        shm.unlink()


def test_region_neutral_concurrent_closes_wait_for_in_flight_counter_wait():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._region_import_sim(shm.name, 64, "neutral-concurrent-close-test")
        handle = int(owner)
        close_entered = [threading.Event(), threading.Event()]
        close_done = [threading.Event(), threading.Event()]

        def wait_for_counter():
            return _task_interface_ext._region_counter_wait(handle, 0, 1, int(WaitCmp.EQ), _TEST_WALL_BUDGET_NS)

        def close_mapping(index: int) -> None:
            close_entered[index].set()
            _task_interface_ext._region_close(handle)
            close_done[index].set()

        with ThreadPoolExecutor(max_workers=3) as executor:
            wait_future = executor.submit(wait_for_counter)
            _wait_until(
                lambda: _task_interface_ext._region_active_leases(handle) == 1,
                "counter wait never acquired its mapped-region lease",
            )

            close_futures = [executor.submit(close_mapping, index) for index in range(2)]
            assert all(event.wait(_TEST_WALL_BUDGET_S) for event in close_entered)
            _wait_until(
                lambda: _task_interface_ext._region_closing_for_test(handle),
                "mapped-region close never started waiting for the active lease",
            )
            assert not any(event.is_set() for event in close_done), (
                "a concurrent close returned while a native operation still held the region"
            )

            cast(memoryview, shm.buf)[:4] = b"\x01\x00\x00\x00"
            assert wait_future.result(timeout=_TEST_WALL_BUDGET_S) == (0, 0, 1, True, "")
            for close_future in close_futures:
                close_future.result(timeout=_TEST_WALL_BUDGET_S)

        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._region_counter_test(handle, 0, 1, int(WaitCmp.EQ))
    finally:
        if handle:
            _task_interface_ext._region_close(handle)
        shm.close()
        shm.unlink()


def test_region_neutral_cleanup_diagnostics_are_owner_scoped():
    owner_token = "neutral-cleanup-owner"
    peer_token = "neutral-cleanup-peer"
    _task_interface_ext._region_take_cleanup_error(owner_token)
    _task_interface_ext._region_take_cleanup_error(peer_token)

    _task_interface_ext._region_record_cleanup_error_for_test(owner_token, "cleanup failed")

    assert _task_interface_ext._region_peek_cleanup_error(peer_token) == ""
    observed = _task_interface_ext._region_peek_cleanup_error(owner_token)
    assert observed == "cleanup failed"
    _task_interface_ext._region_record_cleanup_error_for_test(owner_token, "later cleanup failed")
    _task_interface_ext._region_ack_cleanup_error(owner_token, observed)
    assert _task_interface_ext._region_peek_cleanup_error(owner_token) == "later cleanup failed"
    _task_interface_ext._region_ack_cleanup_error(owner_token, "later cleanup failed")
    assert _task_interface_ext._region_take_cleanup_error(owner_token) == ""


def test_worker_host_mapped_sim_payload_and_counter_helpers_roundtrip():
    shm = SharedMemory(create=True, size=128)
    handle = 0
    try:
        owner = _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 128, "roundtrip-test")
        handle = int(owner)
        src_t = ctypes.c_uint8 * 8
        src = src_t(*range(10, 18))
        dst = src_t()

        _task_interface_ext._worker_host_mapped_payload_write(handle, 16, ctypes.addressof(src), 8)
        _task_interface_ext._worker_host_mapped_payload_read(handle, 16, ctypes.addressof(dst), 8)
        assert bytes(dst) == bytes(range(10, 18))

        _task_interface_ext._worker_host_mapped_counter_notify(handle, 64, 3, int(NotifyOp.Set))
        assert _task_interface_ext._worker_host_mapped_counter_test(handle, 64, 3, int(WaitCmp.EQ)) == (True, 3)
        _task_interface_ext._worker_host_mapped_counter_notify(handle, 64, 4, int(NotifyOp.Add))
        assert _task_interface_ext._worker_host_mapped_counter_test(handle, 64, 7, int(WaitCmp.GE)) == (True, 7)
        assert _task_interface_ext._worker_host_mapped_counter_wait(handle, 64, 7, int(WaitCmp.EQ), 1_000_000) == (
            0,
            0,
            7,
            True,
            "",
        )

        _task_interface_ext._worker_host_mapped_region_close(handle)
        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._worker_host_mapped_payload_read(handle, 16, ctypes.addressof(dst), 8)
    finally:
        if handle:
            _task_interface_ext._worker_host_mapped_region_close(handle)
        shm.close()
        shm.unlink()


def test_worker_host_mapped_region_close_makes_sim_handle_unusable():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 64, "closed-handle-test")
        handle = int(owner)
        _task_interface_ext._worker_host_mapped_region_close(handle)

        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._worker_host_mapped_counter_test(handle, 0, 0, int(WaitCmp.EQ))
    finally:
        if handle:
            _task_interface_ext._worker_host_mapped_region_close(handle)
        shm.close()
        shm.unlink()


def test_worker_host_mapped_import_owner_closes_unadopted_mapping():
    shm = SharedMemory(create=True, size=64)
    raw_handle = 0
    try:
        owner = _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 64, "unadopted-owner-test")
        raw_handle = int(owner)
        del owner
        gc.collect()

        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._worker_host_mapped_counter_test(raw_handle, 0, 0, int(WaitCmp.EQ))
    finally:
        if raw_handle:
            _task_interface_ext._worker_host_mapped_region_close(raw_handle)
        shm.close()
        shm.unlink()


def test_sim_import_registry_failure_precedes_mapping_acquisition():
    if not os.path.exists("/proc/self/maps"):
        pytest.skip("requires Linux procfs resource accounting")

    shm = SharedMemory(create=True, size=64)
    shm_token = shm.name.lstrip("/")
    owner_token = "registry-failure-test"

    def mapped_resource_counts() -> tuple[int, int]:
        fd_count = 0
        for fd_name in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink(f"/proc/self/fd/{fd_name}")
            except OSError:
                continue
            fd_count += shm_token in target
        with open("/proc/self/maps", encoding="utf-8") as maps_file:
            map_count = sum(shm_token in line for line in maps_file)
        return fd_count, map_count

    try:
        baseline = mapped_resource_counts()
        _task_interface_ext._worker_host_mapped_region_take_cleanup_error(owner_token)
        _task_interface_ext._worker_host_mapped_region_fail_next_registry_insert_for_test()

        with pytest.raises(RuntimeError, match="injected mapped-region registry insertion failure"):
            _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 64, owner_token)

        gc.collect()
        assert mapped_resource_counts() == baseline
        assert _task_interface_ext._worker_host_mapped_region_take_cleanup_error(owner_token) == ""
    finally:
        shm.close()
        shm.unlink()


def test_worker_host_mapped_concurrent_closes_wait_for_in_flight_counter_wait():
    shm = SharedMemory(create=True, size=64)
    handle = 0
    try:
        owner = _task_interface_ext._worker_host_mapped_region_import_sim(shm.name, 64, "concurrent-close-test")
        handle = int(owner)
        close_entered = [threading.Event(), threading.Event()]
        close_done = [threading.Event(), threading.Event()]

        def wait_for_counter():
            return _task_interface_ext._worker_host_mapped_counter_wait(
                handle, 0, 1, int(WaitCmp.EQ), _TEST_WALL_BUDGET_NS
            )

        def close_mapping(index: int) -> None:
            close_entered[index].set()
            _task_interface_ext._worker_host_mapped_region_close(handle)
            close_done[index].set()

        with ThreadPoolExecutor(max_workers=3) as executor:
            wait_future = executor.submit(wait_for_counter)
            _wait_until(
                lambda: _task_interface_ext._worker_host_mapped_region_active_leases(handle) == 1,
                "counter wait never acquired its mapped-region lease",
            )

            close_futures = [executor.submit(close_mapping, index) for index in range(2)]
            assert all(event.wait(_TEST_WALL_BUDGET_S) for event in close_entered)
            _wait_until(
                lambda: _task_interface_ext._worker_host_mapped_region_closing_for_test(handle),
                "L3 Host mapped-region close never started waiting for the active lease",
            )
            assert not any(event.is_set() for event in close_done), (
                "a concurrent close returned while a native operation still held the region"
            )

            cast(memoryview, shm.buf)[:4] = b"\x01\x00\x00\x00"
            assert wait_future.result(timeout=_TEST_WALL_BUDGET_S) == (0, 0, 1, True, "")
            for close_future in close_futures:
                close_future.result(timeout=_TEST_WALL_BUDGET_S)

        with pytest.raises(RuntimeError, match="closed or unknown"):
            _task_interface_ext._worker_host_mapped_counter_test(handle, 0, 1, int(WaitCmp.EQ))
    finally:
        if handle:
            _task_interface_ext._worker_host_mapped_region_close(handle)
        shm.close()
        shm.unlink()


def test_sim_direct_transfer_failure_poisons_only_region(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        monkeypatch.setattr(
            comm_region,
            "_host_vmm_copy_to",
            lambda _handle, _offset, _src, _nbytes: (_ for _ in ()).throw(RuntimeError("copy failed")),
        )

        region = worker._create_worker_chip_region(0, 64, 128)
        payload = wrap_fork_inherited(0x1234_0000, 16, mint_owner_instance_id(), 1, "L3")
        with worker._control_reservation("test_sim_direct_transfer_failure"):
            with pytest.raises(RuntimeError, match="copy failed"):
                region.payload_write(0, payload, nbytes=8)
        with pytest.raises(RuntimeError, match="poisoned"):
            region.descriptor_scalars()
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_sim_direct_counter_failure_poisons_only_region(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        monkeypatch.setattr(
            comm_region,
            "_region_counter_notify",
            lambda _handle, _offset, _value, _op: (_ for _ in ()).throw(RuntimeError("counter failed")),
        )

        region = worker._create_worker_chip_region(0, 64, 128)
        with worker._control_reservation("test_sim_direct_counter_failure"):
            with pytest.raises(RuntimeError, match="counter failed"):
                region.counter(0).notify(1, NotifyOp.Set)
        with pytest.raises(RuntimeError, match="poisoned"):
            region.descriptor_scalars()
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_sim_direct_cleanup_closes_worker_host_mapping_before_l2_host_release(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    events: list[tuple[str, int]] = []
    original_payload = fake_c_worker.control_payload

    def payload(worker_type, worker_id, sub_cmd, request, timeout):
        from simpler.comm_provider_control import DelegatedRegionOperation, parse_request

        envelope = parse_request(request)
        if envelope.operation is DelegatedRegionOperation.DELEGATED_RELEASE:
            events.append(("release", int(getattr(fake_c_worker, "_last_resource_id", 1))))
        return original_payload(worker_type, worker_id, sub_cmd, request, timeout)

    try:
        fake_c_worker.control_payload = payload
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 77
        )
        monkeypatch.setattr(
            comm_region,
            "_worker_host_mapped_region_close",
            lambda handle: events.append(("close", int(handle))),
        )

        region = worker._create_worker_chip_region(0, 64, 128)
        region.free()
        worker._sweep_region_instances()

        assert events == [("close", 77), ("close", 77), ("release", 1)]
        with pytest.raises(RuntimeError, match="expired"):
            region.descriptor_scalars()
        assert region._instance._close_attempted
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_compat_wrapper_expires_after_run_cleanup(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region = worker._create_worker_chip_region(0, 64, 128)
        assert region.expired is False
        worker._building_run_resources = None
        worker._region_instance_registry.cleanup_run(resources)
        assert region.expired is True
        with pytest.raises(RuntimeError, match="expired"):
            region.descriptor_scalars()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert worker._region_instance_registry._instances == {}
    finally:
        worker._building_run_resources = None
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_compat_free_is_logical_and_keeps_region_instance_live(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region = worker._create_worker_chip_region(0, 64, 128)
        instance = region._instance
        region.free()
        region.free()

        with pytest.raises(RuntimeError, match="has been released"):
            region.descriptor_scalars()
        assert instance._state is comm_region.RegionInstanceState.LIVE
        assert fake_c_worker.release_calls == []
        assert worker._region_instance_registry._instances[id(instance)] is instance
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_compat_descriptor_uses_independent_local_views_and_bumped_magic(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    fake_c_worker.payload_base = 0x1000
    fake_c_worker.counter_base = 0x9000
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region = worker._create_worker_chip_region(0, 64, 128)
        scalars = region.descriptor_scalars()

        assert len(scalars) == 6
        assert scalars[0] == worker_chip_orch_comm._REGION_MAGIC_VERSION
        assert scalars[0] != 0x4C334C3200020000
        assert scalars[1] == 1
        assert scalars[2] == 0x1000
        assert scalars[3] == 64
        assert scalars[4] == 0x9000
        assert scalars[5] == 128
        assert region._instance is not None
        assert region._instance._payload_part is not region._instance._counter_part
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


def test_public_create_worker_chip_region_uses_admitted_w2_plan_and_two_imports(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    imports: list[tuple[str, int]] = []
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_import_sim",
        lambda token, mapping_bytes, owner_token: imports.append((str(token), int(mapping_bytes)))
        or (100 + len(imports)),
    )
    try:
        orch = Orchestrator(MagicMock(), worker)
        region = orch.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        plan = region._instance.plan
        assert isinstance(plan, ce.BackendPlan)
        assert isinstance(plan.topology_plan, ce.SingleOwnerPlan)
        registry = worker._get_endpoint_registry()
        provider = registry.record_for(plan.topology_plan.provider_endpoint)
        consumer = next(registry.record_for(member) for member in plan.ordered_members if member != provider.identity)
        assert provider.path == "L3/L2[0]"
        assert provider.deployment is ce.DEVICE_AICPU
        assert consumer.path == "L3"
        assert consumer.deployment is ce.HOST_CPU
        assert set(plan.ordered_members) == {provider.identity, consumer.identity}
        assert [item[0] for item in imports] == ["sim-direct-1-p", "sim-direct-1-c"]
        assert [item[1] for item in imports] == [64, 128]
        assert region._instance._payload_part is not region._instance._counter_part
        scalars = region.descriptor_scalars()
        assert len(scalars) == 6
        assert scalars[0] == worker_chip_orch_comm._REGION_MAGIC_VERSION
        assert scalars[0] != 0x4C334C3200020000
        region.free()
        assert fake_c_worker.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        worker._sweep_region_instances()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert worker._region_instance_registry._instances == {}
    finally:
        worker._close_worker_chip_orch_comm()
        shm.close()
        shm.unlink()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_region_payload_roundtrip(platform):
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    worker.init()
    try:

        def orch(orch_handle, _args, _cfg):
            host = orch_handle.alloc([16], DataType.UINT8)
            buf_t = ctypes.c_uint8 * 16
            buf = buf_t.from_address(int(host.base))
            for i in range(16):
                buf[i] = (i + 41) & 0xFF
            region = orch_handle.create_worker_chip_region(worker_id=0, payload_bytes=16, counter_bytes=128)
            region.payload_write(0, host)
            for i in range(16):
                buf[i] = 0
            region.payload_read(0, host)
            assert bytes(buf) == bytes((i + 41) & 0xFF for i in range(16))

        worker.run(worker.register(orch, kind="orch"))
    finally:
        worker.close()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_counter_wait_timeout_does_not_poison_region_and_free_is_idempotent(platform):
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    worker.init()
    try:

        def orch(orch_handle, _args, _cfg):
            region = orch_handle.create_worker_chip_region(worker_id=0, payload_bytes=16, counter_bytes=128)
            with pytest.raises(TimeoutError, match="observed=0"):
                region.counter(0).wait(1, WaitCmp.EQ, timeout=0.001)
            assert region.descriptor_scalars()[1] != 0
            region.free()
            region.free()

        worker.run(worker.register(orch, kind="orch"))
    finally:
        worker.close()


def _assert_posix_import_covers_logical(pair, *, payload_bytes: int, counter_bytes: int) -> None:
    assert int(pair[0][1]) >= payload_bytes
    assert int(pair[1][1]) >= counter_bytes


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_public_api_two_shm_objects_and_two_consecutive_lifecycles(platform, monkeypatch):
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")

    imports: list[tuple[str, int]] = []
    original_import = worker_module._worker_host_mapped_region_import_sim

    def spy_import(token, mapping_bytes, owner_token):
        imports.append((str(token), int(mapping_bytes)))
        return original_import(token, mapping_bytes, owner_token)

    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", spy_import)

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    worker.init()
    leftover_names: list[str] = []
    try:

        def orch(orch_handle, _args, _cfg):
            host = orch_handle.alloc([16], DataType.UINT8)
            buf_t = ctypes.c_uint8 * 16
            buf = buf_t.from_address(int(host.base))
            for i in range(16):
                buf[i] = (i + 7) & 0xFF
            region = orch_handle.create_worker_chip_region(worker_id=0, payload_bytes=16, counter_bytes=128)
            region.payload_write(0, host)
            for i in range(16):
                buf[i] = 0
            region.payload_read(0, host)
            assert bytes(buf) == bytes((i + 7) & 0xFF for i in range(16))
            region.counter(0).notify(3, NotifyOp.Set)
            assert region.counter(0).test(3, WaitCmp.EQ).matched
            region.free()

        root_entry = worker.register(orch, kind="orch")
        worker.run(root_entry)
        first_pair = imports[:2]
        leftover_names.extend(name for name, _size in first_pair)
        assert len(first_pair) == 2
        assert first_pair[0][0] != first_pair[1][0]
        _assert_posix_import_covers_logical(first_pair, payload_bytes=16, counter_bytes=128)
        assert worker._region_instance_registry._instances == {}
        assert worker._region_instance_registry._instances == {}
        for name in leftover_names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)

        worker.run(root_entry)
        second_pair = imports[2:]
        leftover_names.extend(name for name, _size in second_pair)
        assert len(second_pair) == 2
        assert second_pair[0][0] != second_pair[1][0]
        _assert_posix_import_covers_logical(second_pair, payload_bytes=16, counter_bytes=128)
        assert {name for name, _size in first_pair}.isdisjoint({name for name, _size in second_pair})
        assert worker._region_instance_registry._instances == {}
        assert worker._region_instance_registry._instances == {}
        for name in leftover_names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)
    finally:
        worker.close()
        assert worker._region_instance_registry._instances == {}
        for name in leftover_names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)


@pytest.fixture
def counter_driver(tmp_path, request):
    source = tmp_path / "acl.c"
    library = tmp_path / "libascendcl.so"
    request.addfinalizer(lambda: source.unlink(missing_ok=True))
    request.addfinalizer(lambda: library.unlink(missing_ok=True))
    source.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <stdatomic.h>
#include <sched.h>
struct location {
    uint32_t id;
    int type;
};
struct access {
    int flags;
    struct location location;
    uint8_t reserved[12];
};
static int copies, grants, invalid_access, unmaps, releases, frees, failure, host_access, copied_bytes;
static void *address;
static int link_calls, map_calls;
static int fabric_imports;
struct imported_handle { int live, link; };
static struct imported_handle handles[2], *current, *mapped;
static size_t imports;
static char trace[256];
static void record(const char *event) {
    size_t used = strlen(trace);
    size_t remaining = sizeof(trace) - used;
    int written = snprintf(trace + used, remaining, "%s%s", used ? " " : "", event);
    if (written < 0 || (size_t)written >= remaining) abort();
}
const char *history(void) { return trace; }
static void new_import(void **out) {
    if ((current && current->live) || address || imports >= 2) abort();
    record("import");
    current = &handles[imports++];
    current->live = 1;
    *out = current;
}
static int link_type = -1;
static atomic_int map_started, block_map_call;
void block_map(int block) { atomic_store(&block_map_call, block); }
int mapping_started(void) { return atomic_load(&map_started); }
void set_link_type(int type) { link_type = type; }
#ifndef OMIT_LINK_QUERY
int aclrtGetDeviceInfo(uint32_t id, int attr, int64_t *out) {
    if (id != 4 || attr != 408 || link_type < 0 || !out) return 107000;
    *out = link_type;
    return 0;
}
#endif
#ifndef OMIT_SET_LINK
int aclrtMemMapSetLink(void *handle, int link) {
    if (handle != current || !current->live || (link != 2 && link != 3)) abort();
    record("link");
    ++link_calls;
    if (failure == 207000 || failure == 207021) return failure;
    if (link == 2 && failure == 7) return 207021;
    current->link = link;
    return 0;
}
#endif
int aclInit(const char *config) { return 0; }
int aclrtSetDevice(int id) { return id == 4 ? 0 : 91; }
int aclrtGetDevice(int *id) {
    *id = 4;
    return 0;
}
int aclrtGetCurrentContext(void **context) {
    *context = (void *)1;
    return 0;
}
int aclrtSetCurrentContext(void *context) { return 0; }
int aclrtMemImportFromShareableHandle(uint64_t key, int device, void **out) {
    new_import(out);
    return 0;
}
int aclrtMemImportFromShareableHandleV2(void *key, int type, uint64_t flags, void **out) {
    if (!key || !out || type != 2 || flags != 0) return 91;
    const uint8_t *bytes = key;
    for (size_t i = 0; i < 128; ++i) {
        if (bytes[i] != i) return 91;
    }
    ++fabric_imports;
    new_import(out);
    return 0;
}
int aclrtReserveMemAddress(void **out, size_t size, size_t align, void *hint, uint64_t flags) {
    if (!out || size != 4096 || flags != (fabric_imports ? 1 : 0)) return 92;
    record("reserve");
    if (posix_memalign(out, 64, size)) return 92;
    memset(*out, 0, size);
    address = *out;
    return 0;
}
int aclrtMapMem(void *base, size_t size, size_t offset, void *physical, uint64_t flags) {
    if (physical != current || !current->live || base != address || mapped) abort();
    record(current->link ? "map-ub" : "map-default");
    ++map_calls;
    atomic_store(&map_started, 1);
    while (atomic_load(&block_map_call)) sched_yield();
    if (failure == 13 || (current->link && failure == 8) || (imports == 2 && failure == 12)) return 507899;
    mapped = current;
    return 0;
}
#ifndef OMIT_SET_ACCESS
int aclrtMemSetAccess(void *base, size_t size, struct access *access, size_t count) {
    if (base != address || size != 4096 || count != 1 || access->location.id || access->location.type) abort();
    if (access->flags == 3) {
        ++grants;
        record("grant");
        if (failure == 1 || failure == 11 || failure == 12) return 93;
        host_access = 1;
        return 0;
    }
    ++invalid_access;
    return 94;
}
#endif
int fail_once(int stage) {
    if (failure == stage) {
        failure = 0;
        return 94 + stage;
    }
    return 0;
}
int aclrtUnmapMem(void *base) {
    if (!mapped || base != address) abort();
    record("unmap");
    ++unmaps;
    int error = fail_once(failure == 11 ? 11 : 3);
    if (error) return error;
    mapped = NULL;
    host_access = 0;
    return 0;
}
int aclrtReleaseMemAddress(void *base) {
    if (host_access || mapped || base != address) abort();
    record("release");
    ++releases;
    if (failure == 4 || failure == 10) return 98;
    free(base);
    address = NULL;
    return 0;
}
int aclrtFreePhysical(void *physical) {
    if (physical != current || !current->live || mapped) abort();
    record("free");
    ++frees;
    if (failure == 9 || failure == 10) return 99;
    int error = fail_once(5);
    if (!error) current->live = 0;
    return error;
}
int aclrtMemcpy(void *dst, size_t capacity, const void *src, size_t size, int kind) {
    if (size > capacity || (size && (!dst || !src))) return 99;
    unsigned char *destination = dst;
    const unsigned char *source = src;
    for (size_t i = 0; i < size; ++i) {
        destination[i] = source[i];
    }
    ++copies;
    copied_bytes += (int)size;
    return 0;
}
void fail_stage(int stage) { failure = stage; }
int count(int stage) {
    int counts[] = {copies, grants, invalid_access, unmaps, releases, frees, copied_bytes, link_calls, map_calls,
                    fabric_imports};
    if ((size_t)stage >= sizeof(counts) / sizeof(counts[0])) return -1;
    return counts[stage];
}
uintptr_t device_base(void) { return (uintptr_t)address; }
"""
        + "\n".join(
            f"int {name}(void) {{ abort(); }}"
            for name in (
                "aclrtMemGetAllocationGranularity",
                "aclrtMallocPhysical",
                "aclrtMemExportToShareableHandle",
            )
        ),
        encoding="utf-8",
    )
    compiler = shutil.which("cc")
    if compiler is None:
        raise RuntimeError("C compiler 'cc' was not found")
    subprocess.run(
        [
            str(Path(compiler).resolve()),
            "-shared",
            "-fPIC",
            *getattr(request, "param", ()),
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        timeout=30,
    )
    return library


def test_counter_driver_rejects_copy_beyond_capacity(counter_driver):
    driver = ctypes.CDLL(str(counter_driver))
    driver.aclrtMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    destination = ctypes.create_string_buffer(b"keep")
    source = ctypes.create_string_buffer(b"copy")
    assert driver.aclrtMemcpy(destination, 4, source, 5, 0) != 0
    assert destination.raw == b"keep\0"


def _run_counter_driver_program(counter_driver: Path, program: str, *args: str) -> None:
    env = os.environ.copy()
    source_path = str(Path(__file__).resolve().parents[4] / "python")
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([source_path, inherited]) if inherited else source_path
    result = subprocess.run(
        [sys.executable, "-c", program, str(counter_driver), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("fails", [False, True])
def test_host_mapping_owner_cleanup_waits_for_import(counter_driver, fails):
    program = r"""
import ctypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor

driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
import _task_interface as native

fails = sys.argv[2] == "True"
driver.fail_stage(13 if fails else 0)
driver.block_map(1)

with ThreadPoolExecutor(max_workers=2) as pool:
    imported = pool.submit(
        native._worker_host_mapped_region_import_onboard,
        4, 23, 4096, "concurrent-import", True,
    )
    try:
        deadline = time.monotonic() + 5
        while not driver.mapping_started():
            assert time.monotonic() < deadline, "import did not reach the blocked driver"
            time.sleep(0.001)
        closed = pool.submit(native._worker_host_mapped_region_close_owner, "concurrent-import")
        deadline = time.monotonic() + 5
        while not native._worker_host_mapped_region_owner_waiting_for_initialization_for_test("concurrent-import"):
            assert not closed.done(), "owner closed a partially initialized import"
            assert time.monotonic() < deadline, "owner close did not reach the native import wait"
            time.sleep(0.001)
        assert [driver.count(i) for i in range(3, 6)] == [0, 0, 0]
    finally:
        driver.block_map(0)
    try:
        handle = imported.result(timeout=5)
    except RuntimeError as error:
        assert fails and "aclrtMapMem" in str(error), str(error)
    else:
        assert not fails
        closed.result(timeout=5)
        try:
            native._worker_host_mapped_region_mapped_base(int(handle))
        except RuntimeError as error:
            assert "closed or unknown" in str(error)
        else:
            raise AssertionError("owner cleanup left the mapping accessible")
    closed.result(timeout=5)
assert [driver.count(i) for i in range(3, 6)] == [int(not fails), 1, 1]
"""
    _run_counter_driver_program(counter_driver, program, str(fails))


def test_counter_max_timeout_waits_for_notification(counter_driver):
    # Bound the process lifetime even if the native wait stops releasing the GIL.
    program = r"""
import ctypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor

driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
import _task_interface as native
from simpler.comm_region import NotifyOp, WaitCmp

owner = native._region_import_onboard(4, 23, 4096, "counter-test", True)
handle = int(owner)
try:
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(native._region_counter_wait, handle, 0, 1, int(WaitCmp.EQ), 2**63 - 1)
        while not future.done() and not native._region_active_leases(handle):
            time.sleep(0.001)
        native._region_counter_notify(handle, 0, 1, int(NotifyOp.Set))
        assert future.result(timeout=5) == (0, 0, 1, True, "")
finally:
    native._region_close(handle)
"""
    subprocess.run([sys.executable, "-c", program, str(counter_driver)], check=True, timeout=30)


@pytest.mark.parametrize("stage", [0, 3, 4, 5, 9, 10])
def test_counter_host_mapping_lifecycle(counter_driver, stage):
    program = r"""
import ctypes
import sys
driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
driver.device_base.restype = ctypes.c_uint64
import _task_interface as native
from simpler.comm_region import CounterPart, HostVmmCopyAccess, NotifyOp, RegionPartSpan, WaitCmp
stage = int(sys.argv[2])
driver.fail_stage(stage)
handle = native._region_import_onboard(4, 23, 4096, "counter-test", True)
counter = CounterPart(RegionPartSpan(0, 128), HostVmmCopyAccess(handle)).counter(64)
device_value = ctypes.c_int32.from_address(driver.device_base() + 64)
counter.notify(7)
assert device_value.value == 7
counter.notify(-2, NotifyOp.Add)
assert device_value.value == 5
counter.notify(2147483647)
counter.notify(1, NotifyOp.Add)
assert device_value.value == -2147483648
device_value.value = 11
assert counter.test(11, WaitCmp.EQ).matched
assert counter.wait(10, WaitCmp.GE, timeout=1.0) == 11
try:
    counter.wait(12, WaitCmp.GE, timeout=0.001)
except TimeoutError:
    pass
else:
    raise AssertionError("counter timeout was lost")
assert [driver.count(i) for i in range(3)] == [0, 1, 0]
try:
    native._region_counter_test(int(handle), 4096, 0, int(WaitCmp.EQ))
except IndexError:
    pass
else:
    raise AssertionError("out-of-range counter access was accepted")
try:
    native._region_close(int(handle))
except RuntimeError as error:
    assert stage != 0
    assert ("aclrtUnmapMem" in str(error)) == (stage == 3), str(error)
    assert ("aclrtReleaseMemAddress" in str(error)) == (stage in (4, 10)), str(error)
    assert ("aclrtFreePhysical" in str(error)) == (stage in (5, 9, 10)), str(error)
    assert [driver.count(i) for i in range(3, 6)] == [1, int(stage != 3), int(stage != 3)]
    try:
        counter.notify(12)
    except RuntimeError as closed:
        assert "closed or unknown" in str(closed), str(closed)
    else:
        raise AssertionError("counter remained usable with cleanup pending")
    driver.fail_stage(0)
    native._region_close(int(handle))
else:
    assert stage == 0
assert [driver.count(i) for i in range(6)] == [
    0, 1, 0, 1 + (stage == 3), 1 + (stage in (4, 10)), 1 + (stage in (5, 9, 10))
]
"""
    _run_counter_driver_program(counter_driver, program, str(stage))


@pytest.mark.parametrize(
    "counter_driver,link,stage,expected,link_calls,map_calls",
    [
        ((), "0", 0, "map", 0, 1),
        ((), "1", 0, "map", 0, 1),
        ((), "2", 0, "map", 1, 1),
        ((), "2", 7, "map", 2, 1),
        ((), "2", 207000, "copy", 1, 1),
        ((), "2", 207021, "copy", 2, 1),
        ((), "2", 8, "copy", 1, 2),
        ((), "2", 1, "copy", 1, 2),
        ((), "0", 1, "copy", 0, 1),
        (("-DOMIT_LINK_QUERY",), "2", 0, "map", 0, 1),
        (("-DOMIT_SET_LINK",), "2", 0, "copy", 0, 1),
        (("-DOMIT_SET_ACCESS",), "0", 0, "copy", 0, 1),
    ],
    indirect=["counter_driver"],
)
def test_counter_access_uses_driver_capabilities(counter_driver, link, stage, expected, link_calls, map_calls):
    program = r"""
import ctypes
import sys
driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
driver.device_base.restype = ctypes.c_uint64
import _task_interface as native
from simpler.comm_region import CounterPart, HostVmmCopyAccess, NotifyOp, RegionPartSpan, WaitCmp

stage, expected, link_calls, map_calls, link = sys.argv[2:]
driver.set_link_type(int(link))
driver.fail_stage(int(stage))
handle = native._region_import_onboard(4, 23, 4096, "counter-test", True)
assert handle.counter_access == expected
counter = CounterPart(RegionPartSpan(0, 128), HostVmmCopyAccess(handle)).counter(64)
device_value = ctypes.c_int32.from_address(driver.device_base() + 64)
counter.notify(5)
counter.notify(-2, NotifyOp.Add)
assert device_value.value == 3
device_value.value = 17
assert counter.test(17, WaitCmp.EQ).matched
assert counter.wait(16, WaitCmp.GE, timeout=0.1) == 17
assert driver.count(6) == (0 if expected == "map" else 20)
if expected == "copy":
    try:
        counter.wait(18, WaitCmp.GE, timeout=0.001)
    except TimeoutError as error:
        assert "observed=17" in str(error), error
        assert driver.count(6) >= 24
    else:
        raise AssertionError("copy wait ignored the timeout")
native._region_close(int(handle))
assert driver.count(1) == int(expected == "map" or int(stage) == 1)
assert driver.count(7) == int(link_calls)
assert driver.count(8) == int(map_calls)
assert driver.count(4) == driver.count(5) == int(map_calls)
if int(map_calls) == 2:
    driver.history.restype = ctypes.c_char_p
    first = "import link reserve map-ub"
    if int(stage) == 1:
        first += " grant unmap"
    assert driver.history().decode() == first + " free release import reserve map-default unmap free release"
"""
    args = [str(counter_driver), str(stage), expected, str(link_calls), str(map_calls), link]
    library_paths = (str(counter_driver.parent), os.getenv("LD_LIBRARY_PATH"))
    result = subprocess.run(
        [sys.executable, "-c", program, *args],
        env={
            **os.environ,
            # Keep optional-symbol lookups inside the fake driver on hosts with CANN installed.
            "LD_LIBRARY_PATH": os.pathsep.join(filter(None, library_paths)),
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,7",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "stage,error,cleanup",
    [
        (11, "aclrtUnmapMem", "unmap unmap free release"),
        (12, "aclrtMapMem", "unmap free release import reserve map-default free release"),
    ],
)
def test_counter_ub_fallback_failure_aborts_import(counter_driver, stage, error, cleanup):
    program = r"""
import ctypes
import sys
driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
driver.history.restype = ctypes.c_char_p
driver.set_link_type(2)
driver.fail_stage(int(sys.argv[2]))
import _task_interface as native
try:
    native._region_import_onboard(4, 23, 4096, "counter-test", True)
except RuntimeError as error:
    assert sys.argv[3] in str(error), error
else:
    raise AssertionError("failed fallback published a counter handle")
assert driver.history().decode() == "import link reserve map-ub grant " + sys.argv[4], driver.history()
"""
    subprocess.run(
        [sys.executable, "-c", program, str(counter_driver), str(stage), error, cleanup], check=True, timeout=30
    )


def test_fabric_window_retains_huge_pages_without_counter_access(counter_driver):
    program = r"""
import ctypes
import sys
driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
driver.set_link_type(2)
import _task_interface as native
owner = native._buffer_import_fabric(4, bytes(range(128)), 4096, "fabric-test")
try:
    assert owner.counter_access == "none"
    assert native._buffer_mapped_base(int(owner))
    assert [driver.count(i) for i in (1, 2, 7, 8, 9)] == [0, 0, 0, 1, 1]
finally:
    native._buffer_close_vmm(int(owner))
assert [driver.count(i) for i in (3, 4, 5)] == [1, 1, 1]
"""
    subprocess.run([sys.executable, "-c", program, str(counter_driver)], check=True, timeout=30)


def test_payload_retains_copy_access_without_host_grant(counter_driver):
    program = r"""
import ctypes
import sys
driver = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
import _task_interface as native
from simpler.comm_region import HostVmmCopyAccess, PayloadPart, RegionPartSpan, WaitCmp
handle = native._region_import_onboard(4, 23, 4096, "payload-test", False)
payload = PayloadPart(RegionPartSpan(0, 128), HostVmmCopyAccess(handle))
payload.write(8, b"payload")
result = bytearray(7)
payload.read(8, result)
assert result == b"payload"
assert [driver.count(i) for i in range(3)] == [2, 0, 0]
try:
    native._region_counter_test(int(handle), 0, 0, int(WaitCmp.EQ))
except RuntimeError as error:
    assert "no Host mapping" in str(error)
else:
    raise AssertionError("COUNTER access accepted a copy-only mapping")
native._region_close(int(handle))
assert [driver.count(i) for i in range(6)] == [2, 0, 0, 1, 1, 1]
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(counter_driver)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_worker_owned_region_survives_run_cleanup_and_run_owned_expires(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        assert resources.requires_ordered_cleanup is False
        region_b = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        registry = worker._region_instance_registry
        registry.cleanup_run(resources)
        assert region_b.expired is True
        with pytest.raises(RuntimeError, match="expired after orchestration run"):
            region_b.descriptor_scalars()
        assert region_a.expired is False
        assert region_a._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region_a._instance) in registry._instances
        assert registry._run_scopes[id(region_a._instance)] is registry.worker_scope
    finally:
        worker._building_run_resources = None
        _release_started_worker(worker, shm)


def test_owned_worker_chip_region_refuses_while_run_in_flight():
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    worker._accepted_run_handles.add(handle)
    try:
        assert handle._cleanup_published is False
        with pytest.raises(RuntimeError, match=r"run\(s\) still in flight"):
            worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
    finally:
        worker._accepted_run_handles.discard(handle)
        _close_test_mailbox(shm)


def test_owned_worker_chip_region_refuses_inside_orchestration_callback():
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        with _callback_run(1, worker):
            with pytest.raises(RuntimeError, match=r"use Orchestrator\.create_worker_chip_region"):
                worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        assert fake_c_worker.create_calls == []
    finally:
        _release_started_worker(worker, shm)


def _install_delegated_release_probe(worker: Worker) -> list[dict[str, object]]:
    releases: list[dict[str, object]] = []
    original = worker._dispatch_delegated_release

    def _probe(*, session_instance_id, transaction_id, provider_path, acknowledged_transaction_id=None):
        releases.append(
            {
                "session_instance_id": bytes(session_instance_id),
                "transaction_id": int(transaction_id),
                "provider_path": bytes(provider_path),
            }
        )
        return original(
            session_instance_id=session_instance_id,
            transaction_id=transaction_id,
            provider_path=provider_path,
            acknowledged_transaction_id=acknowledged_transaction_id,
        )

    worker._dispatch_delegated_release = _probe
    return releases


def _owned_release_identity(region) -> tuple[bytes, int]:
    instance = region._instance
    return bytes(instance._delegated_session_instance_id), int(instance._delegated_transaction_id)


def _releases_for_identity(releases: list[dict[str, object]], identity: tuple[bytes, int]) -> list[dict[str, object]]:
    session_instance_id, transaction_id = identity
    return [
        item
        for item in releases
        if item["session_instance_id"] == session_instance_id and item["transaction_id"] == transaction_id
    ]


def _owned_region_sim_worker(platform: str) -> Worker:
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_survives_real_run_and_closes_once(platform):
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        releases = _install_delegated_release_probe(worker)
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        owned_identity = _owned_release_identity(region_a)
        assert owned_identity[1] >= 1
        created = []

        def orch(orch_handle, _args, _cfg):
            created_region = orch_handle.create_worker_chip_region(worker_id=0, payload_bytes=16, counter_bytes=128)
            assert created_region.descriptor_scalars()
            created.append(created_region)

        worker.run(worker.register(orch, kind="orch"))
        assert len(created) == 1
        region_b = created[0]
        registry = worker._region_instance_registry
        assert region_a.expired is False
        assert region_a._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region_a._instance) in registry._instances
        assert region_b.expired is True
        remaining_ids = list(registry._instances)
        assert remaining_ids == [id(region_a._instance)]
        owned_releases_after_run = _releases_for_identity(releases, owned_identity)
        assert owned_releases_after_run == []
        buf = (ctypes.c_uint8 * 8)()
        with pytest.raises(RuntimeError) as exc:
            region_b.payload_write(0, buf, nbytes=8)
        assert str(exc.value) == f"L3-L2 region {region_b.region_id} expired after orchestration run"

        worker.close()
        owned_releases_after_close = _releases_for_identity(releases, owned_identity)
        assert len(owned_releases_after_close) == 1
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        worker.close()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_survives_failed_run_and_closes_cleanly(platform):
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")

    class _OrchestrationUserError(Exception):
        pass

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        releases = _install_delegated_release_probe(worker)
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        owned_identity = _owned_release_identity(region_a)
        assert owned_identity[1] >= 1

        def orch(_orch_handle, _args, _cfg):
            raise _OrchestrationUserError("orchestration callback failed")

        with pytest.raises(_OrchestrationUserError, match="orchestration callback failed"):
            worker.run(worker.register(orch, kind="orch"))
        registry = worker._region_instance_registry
        assert region_a.expired is False
        assert region_a._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region_a._instance) in registry._instances
        assert _releases_for_identity(releases, owned_identity) == []

        worker.close()
        owned_releases_after_close = _releases_for_identity(releases, owned_identity)
        assert len(owned_releases_after_close) == 1
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        worker.close()


def test_worker_owned_region_release_happens_once_on_close(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        worker._sweep_region_instances()
        worker._close_worker_chip_orch_comm()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def test_worker_owned_region_survives_run_fence_that_closes_run_owned_one(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    released_transactions: list[int] = []
    original_payload = fake_c_worker.control_payload

    def payload(worker_type, worker_id, sub_cmd, request, timeout):
        envelope = parse_request(request)
        if envelope.operation is DelegatedRegionOperation.DELEGATED_RELEASE:
            released_transactions.append(int(envelope.transaction_id))
        return original_payload(worker_type, worker_id, sub_cmd, request, timeout)

    fake_c_worker.control_payload = payload
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        worker._building_run_resources = resources
        region_b = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        registry = worker._region_instance_registry
        registry.cleanup_run(resources)

        assert region_b._instance._state is comm_region.RegionInstanceState.CLOSED
        assert region_a._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region_a._instance) in registry._instances
        owned_transaction = int(region_a._instance._delegated_transaction_id)
        run_transaction = int(region_b._instance._delegated_transaction_id)
        assert owned_transaction != run_transaction
        assert released_transactions == [run_transaction]
        # The stand-in records the latest allocated resource id, which is B after both creates.
        assert fake_c_worker.release_calls == [(0, int(region_b._instance.provider_resource_id))]

        worker._sweep_region_instances()

        assert released_transactions == [run_transaction, owned_transaction]
        assert released_transactions.count(owned_transaction) == 1
        assert len(fake_c_worker.release_calls) == 2
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        worker._building_run_resources = None
        _release_started_worker(worker, shm)


def test_delegated_release_failure_during_close_does_not_reenter_close(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    worker._init_owner_thread = threading.current_thread()
    close_calls = 0
    original_close = worker.close
    observed: dict[str, bool] = {}
    teardown_close_counts: list[int] = []

    def counting_close():
        nonlocal close_calls
        close_calls += 1
        if close_calls != 1:
            raise RuntimeError("close reentered")
        return original_close()

    def spy_teardown(primary_error=None):
        thread_id = threading.get_ident()
        observed["fatal_latched"] = worker._delegated_session_fatal is not None
        observed["in_lease"] = thread_id in worker._lease_depth
        observed["in_run_finalization"] = thread_id in worker._run_finalization_depth
        observed["holds_control_reservation"] = id(worker) in _held_control_reservations()
        observed["in_callback"] = _callback_frame_for(worker) is not None
        observed["close_completion_set"] = worker._close_completion is not None
        observed["unsafe_to_close"] = worker._unsafe_to_close_now()
        teardown_close_counts.append(close_calls)
        original_teardown(primary_error)
        teardown_close_counts.append(close_calls)

    original_teardown = worker._teardown_delegated_fatal_if_safe
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        original_payload = fake_c_worker.control_payload

        def failing_release(worker_type, worker_id, sub_cmd, request, timeout):
            envelope = parse_request(request)
            if envelope.operation is DelegatedRegionOperation.DELEGATED_RELEASE:
                raise RuntimeError("delegated release failed")
            return original_payload(worker_type, worker_id, sub_cmd, request, timeout)

        monkeypatch.setattr(fake_c_worker, "control_payload", failing_release)
        monkeypatch.setattr(worker, "close", counting_close)
        monkeypatch.setattr(worker, "_teardown_delegated_fatal_if_safe", spy_teardown)

        with pytest.raises(RuntimeError, match="delegated release failed"):
            worker.close()

        assert close_calls == 1
        assert observed["fatal_latched"] is True
        assert observed["in_lease"] is False
        assert observed["in_run_finalization"] is False
        assert observed["holds_control_reservation"] is False
        assert observed["in_callback"] is False
        assert observed["close_completion_set"] is True
        assert observed["unsafe_to_close"] is True
        assert teardown_close_counts == [1, 1]
    finally:
        _close_test_mailbox(shm)


def test_concurrent_close_does_not_sweep_owned_region_until_create_returns(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    at_gate = threading.Event()
    release_gate = threading.Event()
    drain_entered = threading.Event()
    swept_while_gated = threading.Event()
    close_progress = threading.Event()
    created: dict[str, Any] = {}
    create_error: list[BaseException] = []
    close_error: list[BaseException] = []
    real_region_cls = worker_module.WorkerChipOrchRegion
    real_wait = worker._hierarchical_start_cv.wait
    real_sweep = worker._sweep_region_instances

    class _GatedWorkerChipOrchRegion(real_region_cls):
        def __init__(self, owner, instance, desc):
            super().__init__(owner, instance, desc)
            created["region"] = self
            at_gate.set()
            if not release_gate.wait(5.0):
                raise TimeoutError("owned region create gate was not released")

    def observe_close_wait(timeout=None):
        if (
            threading.current_thread() is close_thread
            and worker._lifecycle is worker_module._Lifecycle.CLOSED
            and worker._active_ops > 0
            and at_gate.is_set()
            and not release_gate.is_set()
        ):
            drain_entered.set()
            close_progress.set()
        return real_wait(timeout)

    def observe_sweep():
        if at_gate.is_set() and not release_gate.is_set():
            swept_while_gated.set()
            close_progress.set()
        return real_sweep()

    def run_create() -> None:
        try:
            worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        except BaseException as exc:  # noqa: BLE001
            create_error.append(exc)

    def run_close() -> None:
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            close_error.append(exc)

    close_thread = threading.Thread(target=run_close, name="close-owned-region")
    create_thread = threading.Thread(target=run_create, name="create-owned-region")
    worker._init_owner_thread = close_thread
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        monkeypatch.setattr(worker_module, "WorkerChipOrchRegion", _GatedWorkerChipOrchRegion)
        monkeypatch.setattr(worker._hierarchical_start_cv, "wait", observe_close_wait)
        monkeypatch.setattr(worker, "_sweep_region_instances", observe_sweep)
        create_thread.start()
        assert at_gate.wait(5.0), "create did not reach the post-materialize gate"
        region = created["region"]
        registry = worker._region_instance_registry
        assert id(region._instance) in registry._instances
        close_thread.start()
        assert close_progress.wait(5.0), (
            "close neither entered drain nor swept "
            f"(drain={drain_entered.is_set()} swept={swept_while_gated.is_set()} active_ops={worker._active_ops})"
        )
        assert drain_entered.is_set() and not swept_while_gated.is_set(), (
            "close swept the owned region before create returned "
            f"(drain={drain_entered.is_set()} swept={swept_while_gated.is_set()} "
            f"active_ops={worker._active_ops} release_calls={fake_c_worker.release_calls})"
        )
        assert worker._lifecycle is worker_module._Lifecycle.CLOSED
        assert worker._active_ops > 0
        assert fake_c_worker.release_calls == []
        assert region.expired is False
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in registry._instances
        assert region.descriptor_scalars()
        assert create_thread.is_alive()
        close_thread.join(0)
        assert close_thread.is_alive()
        release_gate.set()
        create_thread.join(5.0)
        close_thread.join(5.0)
        assert not create_thread.is_alive()
        assert not close_thread.is_alive()
        assert create_error == []
        assert close_error == []
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        release_gate.set()
        if create_thread.ident is not None:
            create_thread.join(5.0)
        if close_thread.ident is not None:
            close_thread.join(5.0)
        _release_started_worker(worker, shm)


def test_worker_owned_region_free_then_sweep_releases_once(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        region_a.free()
        registry = worker._region_instance_registry
        assert id(region_a._instance) in registry._instances
        worker._sweep_region_instances()
        worker._close_worker_chip_orch_comm()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def _stub_region_data_plane(monkeypatch) -> None:
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda *_args: 99)
    monkeypatch.setattr(comm_region, "_host_vmm_copy_to", lambda *_args: None)
    monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *_args: None)
    monkeypatch.setattr(comm_region, "_region_counter_notify", lambda *_args: None)
    monkeypatch.setattr(comm_region, "_region_counter_test", lambda *_args: (True, 0))


def _host_payload():
    return wrap_fork_inherited(0x1234_0000, 16, mint_owner_instance_id(), 1, "L3")


def _owned_gate_message(api: str, region_id: int) -> str:
    return (
        f"Worker.region_instance.{api}: RegionInstance access requires an active orchestration/control context; "
        f"region {region_id} is worker-owned and LIVE, so enter this Worker's region host-access scope between runs"
    )


def _assert_exact_runtime_error(call, expected: str) -> str:
    with pytest.raises(RuntimeError) as exc:
        call()
    message = str(exc.value)
    assert message == expected
    return message


def _close_test_mailbox(shm: SharedMemory) -> None:
    try:
        shm.close()
    finally:
        with contextlib.suppress(FileNotFoundError):
            shm.unlink()


def _release_started_worker(worker: Worker, shm: SharedMemory) -> None:
    try:
        worker._building_run_resources = None
        worker._accepted_run_handles.clear()
        worker._close_worker_chip_orch_comm()
    finally:
        _close_test_mailbox(shm)


@contextlib.contextmanager
def _started_sim_worker():
    worker, shm, fake = _make_started_sim_worker()
    try:
        yield worker, fake
    finally:
        _release_started_worker(worker, shm)


def test_failed_peer_setup_unlinks_the_first_mailbox(monkeypatch):
    first = _make_started_sim_worker()
    factory = MagicMock(side_effect=[first, OSError("second mailbox unavailable")])
    monkeypatch.setattr(sys.modules[__name__], "_make_started_sim_worker", factory)
    with pytest.raises(OSError, match="second mailbox unavailable"):
        with _started_sim_worker(), _started_sim_worker():
            pytest.fail("unexpected second worker")
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=first[1].name)


def test_failed_region_sweep_still_unlinks_the_mailbox():
    worker = MagicMock()
    worker._close_worker_chip_orch_comm.side_effect = RuntimeError("sweep failed")
    mailbox = MagicMock()
    with pytest.raises(RuntimeError, match="sweep failed"):
        _release_started_worker(worker, mailbox)
    mailbox.close.assert_called_once_with()
    mailbox.unlink.assert_called_once_with()


def test_failed_mailbox_close_still_unlinks_the_name():
    mailbox = MagicMock()
    mailbox.close.side_effect = BufferError("exported view")
    with pytest.raises(BufferError, match="exported view"):
        _close_test_mailbox(mailbox)
    mailbox.unlink.assert_called_once_with()


def test_host_access_outside_the_scope_names_the_owned_region(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        _stub_region_data_plane(monkeypatch)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        outside = (
            ("payload_write", lambda: region.payload_write(0, payload, nbytes=8)),
            ("payload_read", lambda: region.payload_read(0, payload, nbytes=8)),
            ("counter", lambda: region.counter(0)),
        )

        def assert_outside() -> None:
            for api, call in outside:
                message = _assert_exact_runtime_error(call, _owned_gate_message(api, region.region_id))
                assert "active orchestration/control context" in message
                assert f"region {region.region_id}" in message
                assert "worker-owned" in message
                assert "LIVE" in message
                assert "enter this Worker's region host-access scope between runs" in message

        assert_outside()
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            region.counter(0)
        assert_outside()
    finally:
        _release_started_worker(worker, shm)


def test_run_owned_region_refusal_message_is_unchanged(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    try:
        _stub_region_data_plane(monkeypatch)
        region = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert worker._region_instance_registry.is_worker_owned(region._instance) is False
        _assert_exact_runtime_error(
            lambda: region.payload_write(0, _host_payload(), nbytes=8),
            (
                "Worker.region_instance.payload_write: RegionInstance access requires an active "
                "orchestration/control context"
            ),
        )
    finally:
        _release_started_worker(worker, shm)


def test_entering_the_host_access_scope_while_a_run_is_in_flight_is_refused(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    try:
        _stub_region_data_plane(monkeypatch)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        worker._accepted_run_handles.add(handle)
        assert handle._cleanup_published is False
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                pass
        message = str(exc.value)
        assert message.startswith("Worker._worker_chip_region_host_access:")
        assert "run(s) still in flight" in message
        assert "wait for the outstanding run handles to finish before entering this scope" in message
        assert "orchestration callback" not in message
        assert message == (
            "Worker._worker_chip_region_host_access: 1 run(s) still in flight. Device control that belongs to no "
            "run is only ordered when nothing else is: wait for the outstanding run handles to finish before "
            "entering this scope"
        )
        gate = _assert_exact_runtime_error(
            lambda: region.payload_write(0, _host_payload(), nbytes=8),
            _owned_gate_message("payload_write", region.region_id),
        )
        assert "active orchestration/control context" in gate
        assert f"region {region.region_id}" in gate
        assert "worker-owned" in gate
    finally:
        _release_started_worker(worker, shm)


def test_the_default_in_flight_advice_is_unchanged():
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    worker._accepted_run_handles.add(handle)
    try:
        with pytest.raises(RuntimeError) as exc:
            with worker._control_reservation("Worker.malloc"):
                pass
        assert str(exc.value) == (
            "Worker.malloc: 1 run(s) still in flight. Device control that belongs to no "
            "run is only ordered when nothing else is: wait on the outstanding handles first, "
            "or issue it from inside a run's orchestration callback"
        )
    finally:
        _release_started_worker(worker, shm)


def test_host_access_scope_is_refused_inside_an_orchestration_callback():
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        with _callback_run(1, worker):
            with pytest.raises(RuntimeError, match="orchestration callback") as exc:
                with worker._worker_chip_region_host_access():
                    pass
            assert str(exc.value) == (
                "Worker._worker_chip_region_host_access: host access inside an orchestration callback "
                "is already permitted; this scope is for the gap between runs"
            )
            assert id(worker) not in worker_module._held_control_reservations()
    finally:
        _release_started_worker(worker, shm)


def test_host_access_scope_requires_a_hierarchical_worker():
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    worker.level = 2
    try:
        with pytest.raises(RuntimeError, match="hierarchical Worker") as exc:
            with worker._worker_chip_region_host_access():
                pass
        assert str(exc.value) == "Worker._worker_chip_region_host_access: requires a hierarchical Worker"
    finally:
        _release_started_worker(worker, shm)


def test_region_close_refusal_distinguishes_worker_owned(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    try:
        _stub_region_data_plane(monkeypatch)
        run_region = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        owned = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        _assert_exact_runtime_error(
            lambda: run_region._instance.close(),
            "Worker.region_instance.close: RegionInstance access requires an active orchestration/control context",
        )
        message = _assert_exact_runtime_error(
            lambda: owned._instance.close(),
            _owned_gate_message("close", owned.region_id),
        )
        assert f"region {owned.region_id}" in message
        assert "worker-owned" in message
        assert "LIVE" in message
        assert "enter this Worker's region host-access scope between runs" in message
    finally:
        _release_started_worker(worker, shm)


def _record_direct_region_host_ops(monkeypatch, calls: list[tuple]) -> None:
    monkeypatch.setattr(
        worker_module,
        "_worker_host_mapped_region_import_sim",
        lambda token, mapping_bytes, owner_token: calls.append(("import", token, mapping_bytes, owner_token)) or 99,
    )
    monkeypatch.setattr(
        comm_region,
        "_host_vmm_copy_to",
        lambda handle, offset, src, nbytes: calls.append(("write", handle, offset, src, nbytes)),
    )
    monkeypatch.setattr(
        comm_region,
        "_host_vmm_copy_from",
        lambda handle, offset, dst, nbytes: calls.append(("read", handle, offset, dst, nbytes)),
    )
    monkeypatch.setattr(
        comm_region,
        "_region_counter_notify",
        lambda handle, offset, value, op: calls.append(("notify", handle, offset, value, op)),
    )
    monkeypatch.setattr(
        comm_region,
        "_region_counter_test",
        lambda handle, offset, value, cmp: calls.append(("test", handle, offset, value, cmp)) or (True, 7),
    )


def _assert_context_refusal_leaves_region_live(region, call, expected: str) -> None:
    message = _assert_exact_runtime_error(call, expected)
    assert "active orchestration/control context" in message
    assert "poisoned" not in message
    assert region._instance.data_plane_error is None


def test_a_refused_host_access_leaves_the_region_usable(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        _assert_context_refusal_leaves_region_live(
            region,
            lambda: region.payload_write(0, payload, nbytes=8),
            _owned_gate_message("payload_write", region.region_id),
        )

        before = len(calls)
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            counter = region.counter(0)
            counter.notify(3, NotifyOp.Set)
            result = counter.test(7, WaitCmp.EQ)
        assert region._instance.data_plane_error is None
        assert result == SignalTestResult(matched=True, observed=7)
        assert [call[:3] for call in calls[before:]] == [
            ("write", 99, 0),
            ("read", 99, 0),
            ("notify", 99, 0),
            ("test", 99, 0),
        ]

        _assert_context_refusal_leaves_region_live(
            region,
            lambda: region.payload_write(0, payload, nbytes=8),
            _owned_gate_message("payload_write", region.region_id),
        )
        _assert_context_refusal_leaves_region_live(
            region,
            lambda: region.payload_read(0, payload, nbytes=8),
            _owned_gate_message("payload_read", region.region_id),
        )
        _assert_context_refusal_leaves_region_live(
            region,
            lambda: region.counter(0),
            _owned_gate_message("counter", region.region_id),
        )
        _assert_context_refusal_leaves_region_live(
            region,
            lambda: counter.notify(4, NotifyOp.Set),
            _owned_gate_message("counter", region.region_id),
        )
        _assert_context_refusal_leaves_region_live(
            region,
            lambda: counter.test(7, WaitCmp.EQ),
            _owned_gate_message("counter", region.region_id),
        )

        before = len(calls)
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            counter.notify(3, NotifyOp.Set)
            result = counter.test(7, WaitCmp.EQ)
        assert region._instance.data_plane_error is None
        assert result == SignalTestResult(matched=True, observed=7)
        assert [call[:3] for call in calls[before:]] == [
            ("write", 99, 0),
            ("read", 99, 0),
            ("notify", 99, 0),
            ("test", 99, 0),
        ]
    finally:
        _release_started_worker(worker, shm)


def test_a_refused_counter_wait_leaves_the_owned_region_usable(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        with worker._worker_chip_region_host_access():
            counter = region.counter(0)

        _assert_context_refusal_leaves_region_live(
            region,
            lambda: counter.wait(1, WaitCmp.EQ, timeout=0.001),
            _owned_gate_message("counter", region.region_id),
        )

        payload = _host_payload()
        before = len(calls)
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            result = counter.test(7, WaitCmp.EQ)
        assert region._instance.data_plane_error is None
        assert result == SignalTestResult(matched=True, observed=7)
        assert [call[:3] for call in calls[before:]] == [
            ("write", 99, 0),
            ("read", 99, 0),
            ("test", 99, 0),
        ]
    finally:
        _release_started_worker(worker, shm)


def test_a_refused_host_access_does_not_poison_a_run_owned_region(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    calls: list[tuple] = []
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert worker._region_instance_registry.is_worker_owned(region._instance) is False
        payload = _host_payload()

        def refused(api: str, call) -> None:
            _assert_context_refusal_leaves_region_live(
                region,
                call,
                (
                    f"Worker.region_instance.{api}: RegionInstance access requires an active "
                    "orchestration/control context"
                ),
            )

        refused("payload_write", lambda: region.payload_write(0, payload, nbytes=8))

        before = len(calls)
        with worker._control_reservation("test_a_refused_host_access"):
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            counter = region.counter(0)
            counter.notify(3, NotifyOp.Set)
            result = counter.test(7, WaitCmp.EQ)
        assert region._instance.data_plane_error is None
        assert result == SignalTestResult(matched=True, observed=7)
        assert [call[:3] for call in calls[before:]] == [
            ("write", 99, 0),
            ("read", 99, 0),
            ("notify", 99, 0),
            ("test", 99, 0),
        ]

        refused("payload_write", lambda: region.payload_write(0, payload, nbytes=8))
        refused("payload_read", lambda: region.payload_read(0, payload, nbytes=8))
        refused("counter", lambda: region.counter(0))
        refused("counter", lambda: counter.notify(4, NotifyOp.Set))
        refused("counter", lambda: counter.test(7, WaitCmp.EQ))

        before = len(calls)
        with worker._control_reservation("test_a_refused_host_access"):
            region.payload_write(0, payload, nbytes=8)
            counter.notify(3, NotifyOp.Set)
            result = counter.test(7, WaitCmp.EQ)
        assert region._instance.data_plane_error is None
        assert result == SignalTestResult(matched=True, observed=7)
        assert [call[:3] for call in calls[before:]] == [
            ("write", 99, 0),
            ("notify", 99, 0),
            ("test", 99, 0),
        ]
    finally:
        _release_started_worker(worker, shm)


def _sim_runtime_or_skip(platform: str) -> None:
    try:
        RuntimeBuilder(platform=platform).get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as e:
        pytest.skip(f"{platform} runtime binaries unavailable: {e}")


def _assert_owned_region_live(region, registry) -> None:
    assert region.expired is False
    assert region._instance._state is comm_region.RegionInstanceState.LIVE
    assert id(region._instance) in registry._instances


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_host_access_between_runs(platform):
    _sim_runtime_or_skip(platform)

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        releases = _install_delegated_release_probe(worker)
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        owned_identity = _owned_release_identity(region_a)
        assert owned_identity[1] >= 1
        registry = worker._region_instance_registry

        def orch(_orch_handle, _args, _cfg):
            return None

        root_entry = worker.register(orch, kind="orch")
        worker.run(root_entry)
        _assert_owned_region_live(region_a, registry)

        nbytes = 16
        pattern = (ctypes.c_uint8 * nbytes)(*(index + 1 for index in range(nbytes)))
        out = (ctypes.c_uint8 * nbytes)()
        counter_value = 0x13579BDF
        with worker._worker_chip_region_host_access():
            region_a.payload_write(0, pattern, nbytes=nbytes)
            region_a.payload_read(0, out, nbytes=nbytes)
            written = bytes(pattern)
            read_back = bytes(out)
            assert read_back == written == bytes(range(1, nbytes + 1))
            region_a.counter(0).notify(counter_value, NotifyOp.Set)
            result = region_a.counter(0).test(counter_value, WaitCmp.EQ)
            assert result == SignalTestResult(matched=True, observed=counter_value)

        worker.run(root_entry)
        _assert_owned_region_live(region_a, registry)
        assert _releases_for_identity(releases, owned_identity) == []

        worker.close()
        owned_releases_after_close = _releases_for_identity(releases, owned_identity)
        assert len(owned_releases_after_close) == 1
        assert region_a._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        worker.close()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_host_access_scope_defers_another_threads_run(platform):
    _sim_runtime_or_skip(platform)

    thread: Optional[threading.Thread] = None
    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        registry = worker._region_instance_registry
        entered: list[str] = []
        errors: list[BaseException] = []

        def orch(_orch_handle, _args, _cfg):
            entered.append(threading.current_thread().name)

        def run_deferred() -> None:
            try:
                worker.run(worker.register(orch, kind="orch"))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        run_waiting = threading.Event()
        thread = threading.Thread(target=run_deferred, name="deferred-run")
        with worker._worker_chip_region_host_access():
            worker._submit_mu._cv = ObservedCondition(
                worker._submit_mu._cv,
                wait_entered=run_waiting,
            )
            thread.start()
            assert run_waiting.wait(_TEST_WALL_BUDGET_S), "submit thread did not enter admission wait"
            accepted_while_waiting = set(worker._accepted_run_handles)
            assert thread.is_alive()
            assert entered == []
            assert accepted_while_waiting == set()
            assert worker._submit_mu._waiting_exclusive == 1
            assert worker._submit_mu._shared == 1
            assert worker._submit_mu._exclusive is False
        thread.join(_TEST_WALL_BUDGET_S)
        assert thread.is_alive() is False
        assert errors == []
        assert entered == ["deferred-run"]
        _assert_owned_region_live(region_a, registry)
    finally:
        if thread is not None and thread.is_alive():
            thread.join(_TEST_WALL_BUDGET_S)
        worker.close()


def _assert_host_access_scope_released(worker: Worker, active_ops: int) -> None:
    assert worker._active_ops == active_ops
    assert id(worker) not in worker_module._held_control_reservations()
    assert worker._submit_mu._shared == 0
    assert worker._submit_mu._shared_threads == {}
    assert worker._submit_mu._waiting_exclusive == 0


def test_worker_owned_region_host_access_admits_payload_round_trip(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    counter_value = 0x5A5A_00FF
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        before = len(calls)
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
            region.payload_read(0, payload, nbytes=8)
            region.counter(0).notify(counter_value, NotifyOp.Set)
            region.counter(0).test(counter_value, WaitCmp.EQ)
        admitted = calls[before:]
        assert [call[0] for call in admitted] == ["write", "read", "notify", "test"]
        assert admitted[0][:3] == ("write", 99, 0)
        assert admitted[0][4] == 8
        assert admitted[1][:3] == ("read", 99, 0)
        assert admitted[1][4] == 8
        assert admitted[2] == ("notify", 99, 0, counter_value, int(NotifyOp.Set))
        assert admitted[3] == ("test", 99, 0, counter_value, int(WaitCmp.EQ))
    finally:
        _release_started_worker(worker, shm)


def test_run_owned_region_stays_expired_inside_the_host_access_scope(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    resources = worker_module._RunResources()
    calls: list[tuple] = []
    counter_value = 0x5A5A_00FF
    worker._building_run_resources = resources
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region_b = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        worker._region_instance_registry.cleanup_run(resources)
        region_a = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        expired = f"L3-L2 region {region_b.region_id} expired after orchestration run"
        with worker._worker_chip_region_host_access():
            before_owned = len(calls)
            _assert_exact_runtime_error(lambda: region_b.payload_write(0, payload, nbytes=8), expired)
            _assert_exact_runtime_error(lambda: region_b.payload_read(0, payload, nbytes=8), expired)
            _assert_exact_runtime_error(lambda: region_b.counter(0), expired)
            assert len(calls) == before_owned
            region_a.payload_write(0, payload, nbytes=8)
            region_a.payload_read(0, payload, nbytes=8)
            counter = region_a.counter(0)
            counter.notify(counter_value, NotifyOp.Set)
            result = counter.test(counter_value, WaitCmp.EQ)
            assert result.matched is True
            owned = calls[before_owned:]
            assert [call[0] for call in owned] == ["write", "read", "notify", "test"]
            assert owned[0][:3] == ("write", 99, 0)
            assert owned[0][4] == 8
            assert owned[1][:3] == ("read", 99, 0)
            assert owned[1][4] == 8
            assert owned[2] == ("notify", 99, 0, counter_value, int(NotifyOp.Set))
            assert owned[3] == ("test", 99, 0, counter_value, int(WaitCmp.EQ))
        assert region_a.expired is False
        assert region_b.expired is True
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_nesting_the_host_access_scope_is_reentrant(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        writes_after_inner = 0
        with worker._worker_chip_region_host_access():
            with worker._worker_chip_region_host_access():
                region.payload_write(0, payload, nbytes=8)
            writes_after_inner = sum(call[0] == "write" for call in calls)
            assert writes_after_inner == 1
            assert calls[-1][:3] == ("write", 99, 0)
            region.payload_write(0, payload, nbytes=8)
            assert sum(call[0] == "write" for call in calls) == writes_after_inner + 1
        _assert_exact_runtime_error(
            lambda: region.payload_write(0, payload, nbytes=8),
            _owned_gate_message("payload_write", region.region_id),
        )
        assert sum(call[0] == "write" for call in calls) == writes_after_inner + 1
    finally:
        _release_started_worker(worker, shm)


def test_a_refused_scope_entry_leaves_no_residue(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    try:
        _stub_region_data_plane(monkeypatch)
        worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        worker._accepted_run_handles.add(handle)
        assert handle._cleanup_published is False
        active_ops = worker._active_ops
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                pass
        assert str(exc.value) == (
            "Worker._worker_chip_region_host_access: 1 run(s) still in flight. Device control that belongs to no "
            "run is only ordered when nothing else is: wait for the outstanding run handles to finish before "
            "entering this scope"
        )
        _assert_host_access_scope_released(worker, active_ops)
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_an_exception_inside_the_scope_releases_everything(monkeypatch):
    class _HostAccessBodyFailed(Exception):
        pass

    worker, shm, _fake_c_worker = _make_started_sim_worker()
    calls: list[tuple] = []
    try:
        _record_direct_region_host_ops(monkeypatch, calls)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        payload = _host_payload()
        active_ops = worker._active_ops
        with pytest.raises(_HostAccessBodyFailed, match="host-access body failed"):
            with worker._worker_chip_region_host_access():
                raise _HostAccessBodyFailed("host-access body failed")
        _assert_host_access_scope_released(worker, active_ops)

        before = len(calls)
        with worker._worker_chip_region_host_access():
            region.payload_write(0, payload, nbytes=8)
        assert calls[before][:3] == ("write", 99, 0)
        assert calls[before][4] == 8

        submitted: list[tuple[Any, ...]] = []

        def _record_submit(*args: Any) -> None:
            submitted.append(args)

        def orch(*_args: Any) -> None:
            return None

        worker._submit_l3_locked = cast(Any, _record_submit)
        root_entry = worker.register(orch, kind="orch")
        worker.submit(root_entry)
        assert len(submitted) == 1
        assert root_entry in submitted[0]
        _assert_host_access_scope_released(worker, active_ops)
    finally:
        _release_started_worker(worker, shm)


def _host_access_self_lock_message(api: str) -> str:
    return (
        f"{api}: this thread already holds this Worker's run-admission serializer for "
        "Worker._worker_chip_region_host_access; this call needs it exclusively and waiting here would "
        "never return. Leave that scope first, or make this call from another thread."
    )


def _device_malloc_handle(worker: Worker):
    return wrap_device_malloc(0x4000, 256, worker._owner_instance_id, 7, "L3", owner_worker_id=0)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_submitting_from_inside_the_host_access_scope_is_refused():
    """A submit on the thread holding the host-access scope is refused before admission."""
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    submitted: list[tuple[Any, ...]] = []

    def _record_submit(*args: Any) -> None:
        submitted.append(args)

    def orch(*_args: Any) -> None:
        return None

    try:
        worker._submit_l3_locked = cast(Any, _record_submit)
        root_entry = worker.register(orch, kind="orch")
        active_ops = worker._active_ops
        with worker._worker_chip_region_host_access():
            with pytest.raises(RuntimeError) as exc:
                worker.submit(root_entry)
            message = str(exc.value)
            assert message == _host_access_self_lock_message("Worker.submit")
            assert "Worker.submit" in message
            assert "_worker_chip_region_host_access" in message
            assert "Leave that scope first, or make this call from another thread." in message
            # The recorder runs only after exclusive() is acquired. The refusal raises first and
            # does not register a waiter, so the call neither admitted a run nor blocked.
            assert submitted == []
            assert worker._submit_mu._waiting_exclusive == 0
        worker.submit(root_entry)
        assert len(submitted) == 1
        assert root_entry in submitted[0]
        _assert_host_access_scope_released(worker, active_ops)
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_another_thread_submit_waits_for_the_host_access_scope():
    """Another thread's submission stays in exclusive() until the host-access scope exits."""
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    submit_entered = threading.Event()
    errors: list[BaseException] = []
    submitter: Optional[threading.Thread] = None

    def _mark_admitted(*_args: Any) -> None:
        submit_entered.set()

    def _submit() -> None:
        try:
            worker._submit_locked(lambda *_args: None, None, None)
        except BaseException as exc:  # noqa: BLE001 -- handed back to the test thread
            errors.append(exc)

    try:
        worker._submit_l3_locked = cast(Any, _mark_admitted)
        with worker._worker_chip_region_host_access():
            submit_waiting = threading.Event()
            worker._submit_mu._cv = ObservedCondition(
                worker._submit_mu._cv,
                wait_entered=submit_waiting,
            )
            submitter = threading.Thread(target=_submit, name="waiting-submit", daemon=True)
            submitter.start()
            assert submit_waiting.wait(_TEST_WALL_BUDGET_S), f"submit thread did not enter admission wait ({errors})"
            # wait_entered is set from inside Condition.wait, while this thread still holds the
            # shared reservation. Admission runs only after exclusive() returns, which that hold
            # prevents, so the recorder is still clear and the waiter is still registered.
            assert not submit_entered.is_set()
            assert submitter.is_alive()
            assert worker._submit_mu._waiting_exclusive == 1
            assert worker._submit_mu._shared == 1
            assert worker._submit_mu._exclusive is False
        assert submit_entered.wait(_TEST_WALL_BUDGET_S), f"submission stayed blocked after the scope exited ({errors})"
        submitter.join(_TEST_WALL_BUDGET_S)
        assert not submitter.is_alive()
        assert errors == []
        assert submit_entered.is_set()
    finally:
        if submitter is not None:
            submitter.join(_TEST_WALL_BUDGET_S)
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_concurrent_close_does_not_sweep_while_the_host_access_scope_is_open(monkeypatch):
    """Close drains a live host-access lease and sweeps only after that lease ends.

    The access thread creates the region, enters the scope, and waits. The close
    thread only calls close. This thread watches drain, the sweep hook, and the region.
    """
    worker, shm, fake_c_worker = _make_started_sim_worker()
    at_gate = threading.Event()
    release_gate = threading.Event()
    drain_entered = threading.Event()
    swept_while_gated = threading.Event()
    created: dict[str, Any] = {}
    access_error: list[BaseException] = []
    close_error: list[BaseException] = []
    real_wait = worker._hierarchical_start_cv.wait
    real_sweep = worker._sweep_region_instances

    def observe_close_wait(timeout=None):
        if (
            threading.current_thread() is close_thread
            and worker._lifecycle is worker_module._Lifecycle.CLOSED
            and worker._active_ops > 0
            and at_gate.is_set()
            and not release_gate.is_set()
        ):
            drain_entered.set()
        return real_wait(timeout)

    def observe_sweep():
        if at_gate.is_set() and not release_gate.is_set():
            swept_while_gated.set()
        return real_sweep()

    def run_access() -> None:
        try:
            created["region"] = worker._create_owned_worker_chip_region(
                worker_id=0, payload_bytes=64, counter_bytes=128
            )
            with worker._worker_chip_region_host_access():
                at_gate.set()
                if not release_gate.wait(_TEST_WALL_BUDGET_S):
                    raise TimeoutError("host-access gate was not released")
        except BaseException as exc:  # noqa: BLE001 -- handed back to the test thread
            access_error.append(exc)

    def run_close() -> None:
        try:
            if not at_gate.wait(_TEST_WALL_BUDGET_S):
                raise TimeoutError("host-access scope was not entered before close")
            worker.close()
        except BaseException as exc:  # noqa: BLE001 -- handed back to the test thread
            close_error.append(exc)

    close_thread = threading.Thread(target=run_close, name="close-host-access")
    access_thread = threading.Thread(target=run_access, name="host-access-scope")
    worker._init_owner_thread = close_thread
    try:
        monkeypatch.setattr(
            worker_module, "_worker_host_mapped_region_import_sim", lambda _token, _size, _owner_token: 55
        )
        monkeypatch.setattr(worker._hierarchical_start_cv, "wait", observe_close_wait)
        monkeypatch.setattr(worker, "_sweep_region_instances", observe_sweep)
        access_thread.start()
        assert at_gate.wait(_TEST_WALL_BUDGET_S), f"access thread did not enter the host-access scope ({access_error})"
        assert access_thread.is_alive()
        assert not release_gate.is_set()
        assert worker._active_ops > 0
        region = created["region"]
        registry = worker._region_instance_registry
        close_thread.start()
        assert drain_entered.wait(_TEST_WALL_BUDGET_S), (
            "close did not enter drain "
            f"(drain={drain_entered.is_set()} swept={swept_while_gated.is_set()} "
            f"lifecycle={worker._lifecycle} active_ops={worker._active_ops} close_error={close_error})"
        )
        assert worker._lifecycle is worker_module._Lifecycle.CLOSED
        assert worker._active_ops > 0
        assert not release_gate.is_set()
        assert not swept_while_gated.is_set(), (
            "close swept the owned region while the host-access scope was still open "
            f"(drain={drain_entered.is_set()} swept={swept_while_gated.is_set()} "
            f"active_ops={worker._active_ops} release_calls={fake_c_worker.release_calls})"
        )
        assert region.expired is False
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in registry._instances
        assert fake_c_worker.release_calls == []
        assert close_thread.is_alive()
        release_gate.set()
        access_thread.join(_TEST_WALL_BUDGET_S)
        close_thread.join(_TEST_WALL_BUDGET_S)
        assert not access_thread.is_alive()
        assert not close_thread.is_alive()
        assert access_error == []
        assert close_error == []
        assert not swept_while_gated.is_set()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert registry._instances == {}
    finally:
        release_gate.set()
        if access_thread.ident is not None:
            access_thread.join(_TEST_WALL_BUDGET_S)
        if close_thread.ident is not None:
            close_thread.join(_TEST_WALL_BUDGET_S)
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_release_buffer_from_inside_the_host_access_scope_is_refused():
    """release_buffer on the scope's thread is refused before the buffer is closed."""
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        buffer = worker.create_buffer(64)
        try:
            assert buffer.closed is False
            with worker._worker_chip_region_host_access():
                with pytest.raises(RuntimeError) as exc:
                    worker.release_buffer(buffer)
                assert str(exc.value) == _host_access_self_lock_message("Worker.release_buffer")
                assert buffer.closed is False
                assert worker._submit_mu._waiting_exclusive == 0
        finally:
            buffer.close()
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_device_free_from_inside_the_host_access_scope_is_refused():
    """Device free on the scope's thread is refused before the buffer is released."""
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    handle = _device_malloc_handle(worker)
    try:
        with worker._worker_chip_region_host_access():
            with pytest.raises(RuntimeError) as exc:
                worker.device_memory(worker_id=0).free(handle)
            assert str(exc.value) == _host_access_self_lock_message("Worker.free")
            assert worker._submit_mu._waiting_exclusive == 0
    finally:
        _release_started_worker(worker, shm)


def _install_delegated_allocate_probe(worker: Worker) -> list[dict[str, object]]:
    allocates: list[dict[str, object]] = []
    original = worker._dispatch_delegated_allocate

    def _probe(staged):
        allocates.append({"nbytes": len(staged)})
        return original(staged)

    worker._dispatch_delegated_allocate = _probe
    return allocates


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_allocates_once_across_runs(platform):
    _sim_runtime_or_skip(platform)

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        # Probe before the region exists, so the count starts at zero and is one after create.
        allocates = _install_delegated_allocate_probe(worker)
        releases = _install_delegated_release_probe(worker)
        assert allocates == []
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        owned_identity = _owned_release_identity(region)
        registry = worker._region_instance_registry
        assert len(allocates) == 1

        def orch(_orch_handle, _args, _cfg):
            return None

        root_entry = worker.register(orch, kind="orch")
        for _ in range(3):
            worker.run(root_entry)

        allocate_count = len(allocates)
        next_transaction_id = registry._next_delegated_transaction_id
        LOGGER.info(
            "worker-owned platform=%s allocate_count=%s next_delegated_transaction_id=%s",
            platform,
            allocate_count,
            next_transaction_id,
        )
        assert allocate_count == 1
        assert next_transaction_id == 2
        _assert_owned_region_live(region, registry)
        assert releases == []

        worker.close()
        release_count = len(_releases_for_identity(releases, owned_identity))
        LOGGER.info("worker-owned platform=%s release_count_after_close=%s", platform, release_count)
        assert release_count == 1
    finally:
        worker.close()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_run_owned_regions_allocate_once_per_run(platform):
    _sim_runtime_or_skip(platform)

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        allocates = _install_delegated_allocate_probe(worker)
        registry = worker._region_instance_registry
        created = []

        def orch(orch_handle, _args, _cfg):
            created.append(orch_handle.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128))

        root_entry = worker.register(orch, kind="orch")
        for run_index in range(3):
            worker.run(root_entry)
            assert len(created) == run_index + 1
            assert created[run_index].expired is True

        allocate_count = len(allocates)
        next_transaction_id = registry._next_delegated_transaction_id
        LOGGER.info(
            "run-owned platform=%s allocate_count=%s next_delegated_transaction_id=%s",
            platform,
            allocate_count,
            next_transaction_id,
        )
        assert allocate_count == 3
        assert next_transaction_id == 4
        assert registry._instances == {}
    finally:
        worker.close()


def _owned_region(worker: Worker, monkeypatch):
    _stub_region_data_plane(monkeypatch)
    return worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)


def _run_owned_region(worker: Worker, monkeypatch):
    resources = worker_module._RunResources()
    worker._building_run_resources = resources
    _stub_region_data_plane(monkeypatch)
    region = worker._create_worker_chip_region(0, 64, 128)
    worker._building_run_resources = None
    return resources, region


def _not_worker_owned_release_message(region_id: int, state_name: str) -> str:
    return (
        f"Worker._release_owned_worker_chip_region: region {region_id} is not worker-owned and "
        f"{state_name}; a region that belongs to a run is reclaimed by that run's fence"
    )


def _callback_release_message(region_id: int, state_name: str) -> str:
    return (
        f"Worker._release_owned_worker_chip_region: region {region_id} is worker-owned and {state_name}; "
        "it cannot be released from inside an orchestration callback, where this run's tasks may still "
        "hold its descriptor; release it between runs"
    )


def _released_worker_owned_message(region_id: int) -> str:
    return f"L3-L2 worker-owned region {region_id} has been released; create a new region to continue"


def _reclaim_failed_worker_owned_message(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} could not be fully reclaimed; no further work "
        "is admitted on this Worker, which has to be closed"
    )


def _closed_worker_owned_message(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} was reclaimed when this Worker closed; "
        "create a new region on a new Worker"
    )


def _in_flight_release_message(region_id: int, state_name: str) -> str:
    return (
        "Worker._release_owned_worker_chip_region: 1 run(s) still in flight. Device control that belongs to no "
        f"run is only ordered when nothing else is: region {region_id} is worker-owned and {state_name}; "
        "wait for the outstanding run handles to finish, then release it between runs"
    )


def _unreclaimable_release_message() -> str:
    return (
        "Worker._release_owned_worker_chip_region: a prior run's ordered cleanup failed, so this worker's "
        "device state is unreclaimed and no further work is admitted. "
        "Retire any live buffer exports, then close() this worker"
    )


def test_releasing_a_worker_owned_region_closes_it_and_releases_once(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.timeout(_TEST_WALL_BUDGET_S)
def test_release_waits_for_host_access_and_rejects_an_upgrade(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        waiting = threading.Event()
        worker._submit_mu._cv = ObservedCondition(worker._submit_mu._cv, wait_entered=waiting)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with worker._worker_chip_region_host_access():
                with pytest.raises(RuntimeError, match="leave the active control or Host access scope"):
                    worker._release_owned_worker_chip_region(region)
                assert not region._owned_release_attempted
                release = pool.submit(worker._release_owned_worker_chip_region, region)
                assert waiting.wait(_TEST_WALL_BUDGET_S)
                assert not release.done()
                assert fake.release_calls == []
                assert region._instance.state is comm_region.RegionInstanceState.LIVE
            release.result(timeout=_TEST_WALL_BUDGET_S)
        assert fake.release_calls == [(0, 1)]
        assert region.expired
    finally:
        _release_started_worker(worker, shm)


def test_releasing_a_worker_owned_region_twice_is_a_quiet_no_op(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker._release_owned_worker_chip_region(region)
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def test_a_second_release_is_a_no_op_even_while_a_run_is_in_flight(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    try:
        region = _owned_region(worker, monkeypatch)
        worker._release_owned_worker_chip_region(region)
        worker._accepted_run_handles.add(handle)
        assert handle._cleanup_published is False
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)


def test_access_after_release_names_the_lifetime_and_the_release(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        with worker._worker_chip_region_host_access():
            counter = region.counter(0)
        worker._release_owned_worker_chip_region(region)
        released = _released_worker_owned_message(region.region_id)
        payload = _host_payload()
        for call in (
            lambda: region.payload_write(0, payload, nbytes=8),
            lambda: region.payload_read(0, payload, nbytes=8),
            lambda: region.counter(0),
            lambda: region.descriptor_scalars(),
            lambda: counter.notify(1, NotifyOp.Set),
        ):
            _assert_exact_runtime_error(call, released)
        assert fake_c_worker.release_calls == [(0, 1)]
    finally:
        _release_started_worker(worker, shm)


def test_a_run_owned_region_still_expires_with_the_unchanged_message(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        resources, region = _run_owned_region(worker, monkeypatch)
        worker._region_instance_registry.cleanup_run(resources)
        _assert_exact_runtime_error(
            lambda: region.descriptor_scalars(),
            f"L3-L2 region {region.region_id} expired after orchestration run",
        )
    finally:
        _release_started_worker(worker, shm)


def test_releasing_while_a_run_is_in_flight_is_refused(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    handle = worker_module.RunHandle(worker, 1, ())
    try:
        region = _owned_region(worker, monkeypatch)
        worker._accepted_run_handles.add(handle)
        assert handle._cleanup_published is False
        _assert_exact_runtime_error(
            lambda: worker._release_owned_worker_chip_region(region),
            _in_flight_release_message(region.region_id, "LIVE"),
        )
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
        assert fake_c_worker.release_calls == []
        worker._accepted_run_handles.discard(handle)
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def test_close_after_an_explicit_release_does_not_release_again(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker._release_owned_worker_chip_region(region)
        worker._sweep_region_instances()
        worker._close_worker_chip_orch_comm()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def test_releasing_inside_an_orchestration_callback_is_refused(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        with _callback_run(1, worker):
            _assert_exact_runtime_error(
                lambda: worker._release_owned_worker_chip_region(region),
                _callback_release_message(region.region_id, "LIVE"),
            )
        assert fake_c_worker.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
    finally:
        _release_started_worker(worker, shm)


def test_a_poisoned_worker_owned_region_can_still_be_released_and_replaced(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        registry = worker._region_instance_registry
        registry.record_data_plane_failure(registry.worker_scope, region.region_id, RuntimeError("endpoint"))
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert registry._instances == {}
        _assert_exact_runtime_error(
            lambda: region.descriptor_scalars(),
            _released_worker_owned_message(region.region_id),
        )
        replacement = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        assert replacement._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(replacement._instance) in registry._instances
        assert fake_c_worker.release_calls == [(0, 1)]
    finally:
        _release_started_worker(worker, shm)


def test_releasing_a_run_owned_region_is_refused(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        _resources, region = _run_owned_region(worker, monkeypatch)
        _assert_exact_runtime_error(
            lambda: worker._release_owned_worker_chip_region(region),
            _not_worker_owned_release_message(region.region_id, "LIVE"),
        )
        assert fake_c_worker.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
    finally:
        _release_started_worker(worker, shm)


def test_free_then_release_still_returns_the_backend(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        region.free()
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
    finally:
        _release_started_worker(worker, shm)


def test_release_is_refused_while_the_worker_is_unreclaimable(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker._record_unreclaimable("ordered cleanup already failed", RuntimeError("x"))
        _assert_exact_runtime_error(
            lambda: worker._release_owned_worker_chip_region(region),
            _unreclaimable_release_message(),
        )
        assert fake_c_worker.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
    finally:
        _release_started_worker(worker, shm)


def test_a_failed_release_is_reraised_and_never_retried(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    dispatches: list[object] = []

    class _CleanupIncomplete:
        status = ProviderReleaseStatus.CLEANUP_INCOMPLETE

    def _incomplete_release(*, session_instance_id, transaction_id, provider_path):
        del session_instance_id, transaction_id, provider_path
        dispatches.append(object())
        return _CleanupIncomplete()

    try:
        region = _owned_region(worker, monkeypatch)
        worker._dispatch_delegated_release = _incomplete_release
        with pytest.raises(RuntimeError) as first:
            worker._release_owned_worker_chip_region(region)
        assert len(dispatches) == 1
        assert worker._ordered_cleanup_error is not None
        assert region._instance._state is comm_region.RegionInstanceState.CLOSE_FAILED
        _assert_exact_runtime_error(
            lambda: region.descriptor_scalars(),
            _reclaim_failed_worker_owned_message(region.region_id),
        )
        with pytest.raises(RuntimeError) as second:
            worker._release_owned_worker_chip_region(region)
        assert second.value is first.value
        assert len(dispatches) == 1
        worker._sweep_region_instances()
        worker._close_worker_chip_orch_comm()
        assert len(dispatches) == 1
    finally:
        _release_started_worker(worker, shm)


def test_a_region_reclaimed_by_close_says_so(monkeypatch):
    """White-box check of the close sweep.

    ``Worker.close()`` is not called. The test runs ``_close_worker_chip_orch_comm``,
    the orchestration-mapping step the close journal executes, which reclaims a
    region that was never released explicitly.
    """
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker._close_worker_chip_orch_comm()
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
        _assert_exact_runtime_error(
            lambda: region.descriptor_scalars(),
            _closed_worker_owned_message(region.region_id),
        )
    finally:
        _release_started_worker(worker, shm)


def test_release_after_worker_close_does_not_call_the_region_run_owned(monkeypatch):
    """A worker-owned region reclaimed by Worker.close() stays worker-owned.

    The release entry is refused because the Worker is no longer READY.
    """
    worker, shm, fake_c_worker = _make_started_sim_worker()
    try:
        region = _owned_region(worker, monkeypatch)
        worker.close()
        assert worker._lifecycle is worker_module._Lifecycle.CLOSED
        assert fake_c_worker.release_calls == [(0, 1)]
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert worker._region_instance_registry._instances == {}
        refused = "Worker._release_owned_worker_chip_region: requires an initialized (READY) worker"
        message = _assert_exact_runtime_error(
            lambda: worker._release_owned_worker_chip_region(region),
            refused,
        )
        assert message != _not_worker_owned_release_message(region.region_id, "CLOSED")
        assert "is not worker-owned" not in message
        assert fake_c_worker.release_calls == [(0, 1)]
    finally:
        _close_test_mailbox(shm)


def _empty_orch(_orch_handle, _args, _cfg):
    return None


def _print_owned_release_count(platform: str, step: str, count: int) -> None:
    LOGGER.info("worker-owned release platform=%s step=%s count=%s", platform, step, count)


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_releases_between_runs(platform):
    """A region released between runs is reclaimed once, and close leaves that count."""
    _sim_runtime_or_skip(platform)

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        releases = _install_delegated_release_probe(worker)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        owned_identity = _owned_release_identity(region)
        registry = worker._region_instance_registry
        count_after_create = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_create", count_after_create)
        assert count_after_create == 0

        root_entry = worker.register(_empty_orch, kind="orch")
        worker.run(root_entry)
        count_after_first_run = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_first_run", count_after_first_run)
        assert count_after_first_run == 0

        worker._release_owned_worker_chip_region(region)
        count_after_release = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_release", count_after_release)
        assert count_after_release == 1
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert id(region._instance) not in registry._instances

        worker._release_owned_worker_chip_region(region)
        count_after_second_release = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_second_release", count_after_second_release)
        assert count_after_second_release == 1
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED

        worker.run(root_entry)
        count_after_second_run = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_second_run", count_after_second_run)
        assert count_after_second_run == 1
        assert worker._lifecycle is worker_module._Lifecycle.READY

        worker.close()
        count_after_close = len(_releases_for_identity(releases, owned_identity))
        _print_owned_release_count(platform, "after_close", count_after_close)
        assert count_after_close == 1
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
    finally:
        worker.close()


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_sim_worker_owned_region_access_after_release_is_refused(platform):
    """Host payload access after an explicit release reports that the region was released."""
    _sim_runtime_or_skip(platform)

    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        worker.run(worker.register(_empty_orch, kind="orch"))
        worker._release_owned_worker_chip_region(region)
        expected = _released_worker_owned_message(region.region_id)
        payload = (ctypes.c_uint8 * 8)()
        with worker._worker_chip_region_host_access():
            message = _assert_exact_runtime_error(
                lambda: region.payload_write(0, payload, nbytes=8),
                expected,
            )
        LOGGER.info("worker-owned release platform=%s access_after_release=%r", platform, message)
        assert message == (
            f"L3-L2 worker-owned region {region.region_id} has been released; create a new region to continue"
        )
    finally:
        worker.close()


def _foreign_worker_release_message(region_id: int) -> str:
    return (
        f"Worker._release_owned_worker_chip_region: region {region_id} belongs to another "
        "Worker; release it on the Worker that created it"
    )


def test_releasing_another_workers_region_is_refused_and_leaves_the_entry_usable(monkeypatch):
    with _started_sim_worker() as (owner, owner_fake), _started_sim_worker() as (other, other_fake):
        region = _owned_region(owner, monkeypatch)
        _assert_exact_runtime_error(
            lambda: other._release_owned_worker_chip_region(region),
            _foreign_worker_release_message(region.region_id),
        )
        assert region._owned_release_attempted is False
        assert owner_fake.release_calls == []
        assert other_fake.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in owner._region_instance_registry._instances
        owner._release_owned_worker_chip_region(region)
        assert owner_fake.release_calls == [(0, 1)]
        assert other_fake.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert owner._region_instance_registry._instances == {}


def test_releasing_another_workers_region_from_the_owners_callback_is_refused(monkeypatch):
    with _started_sim_worker() as (owner, owner_fake), _started_sim_worker() as (other, other_fake):
        region = _owned_region(owner, monkeypatch)
        with _callback_run(1, owner):
            message = _assert_exact_runtime_error(
                lambda: other._release_owned_worker_chip_region(region),
                _foreign_worker_release_message(region.region_id),
            )
        assert message != _callback_release_message(region.region_id, "LIVE")
        assert region._owned_release_attempted is False
        assert owner_fake.release_calls == []
        assert other_fake.release_calls == []
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in owner._region_instance_registry._instances


class _RunReleaseRecorder:
    def __init__(self) -> None:
        self.released: list[int] = []

    def _take_endpoint_failures(self, run_id: int) -> list:
        return []

    def _run_cancel_cleanup_failed(self, run_id: int) -> bool:
        return False

    def _release_run(self, run_id: int) -> None:
        self.released.append(int(run_id))


def _finalize_recorded_run(worker: Worker, resources, run_id: int, native_error: Optional[BaseException]):
    previous = worker._orch
    recorder = _RunReleaseRecorder()
    worker._orch = recorder
    try:
        handle = worker_module.RunHandle(worker, run_id, (), resources)
        worker._accepted_run_handles.add(handle)
        return worker._finalize_run_handle(handle, run_id, native_error), recorder
    finally:
        worker._orch = previous


def _install_scribbling_payload_read(monkeypatch, reads: list[int]) -> None:
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda *_args: 99)

    def copy_from(_handle, _offset, host_ptr, nbytes):
        reads.append(int(nbytes))
        ctypes.memset(int(host_ptr), 0xAB, int(nbytes))

    monkeypatch.setattr(comm_region, "_host_vmm_copy_from", copy_from)
    monkeypatch.setattr(comm_region, "_host_vmm_copy_to", lambda *_args: None)
    monkeypatch.setattr(comm_region, "_region_counter_notify", lambda *_args: None)
    monkeypatch.setattr(comm_region, "_region_counter_test", lambda *_args: (True, 0))


def _sentinel_host_payload():
    storage = ctypes.create_string_buffer(b"\x11" * 16)
    payload = wrap_fork_inherited(ctypes.addressof(storage), 16, mint_owner_instance_id(), 1, "L3")
    return storage, payload


def _assert_first_read_raises_run_failed(worker: Worker, region, reads: list[int]) -> None:
    storage, payload = _sentinel_host_payload()
    before = bytes(storage)
    with pytest.raises(RuntimeError) as exc:
        with worker._worker_chip_region_host_access():
            region.payload_read(0, payload, nbytes=8)
    assert str(exc.value) == (
        f"L3-L2 worker-owned region {region.region_id} is unusable because the previous run failed; "
        "release it and create another"
    )
    assert reads == []
    assert bytes(storage) == before


def test_a_run_failure_refuses_the_first_worker_owned_read(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    reads: list[int] = []
    try:
        _install_scribbling_payload_read(monkeypatch, reads)
        resources = worker_module._RunResources()
        worker._building_run_resources = resources
        run_owned = worker._create_worker_chip_region(0, 64, 128)
        worker._building_run_resources = None
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        other = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        assert region._instance.unusable_reason is None
        assert other._instance.unusable_reason is None
        result, _recorder = _finalize_recorded_run(worker, resources, 3, RuntimeError("run failed"))
        assert result is not None
        registry = worker._region_instance_registry
        assert region.expired is False
        assert other.expired is False
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert other._instance._state is comm_region.RegionInstanceState.LIVE
        assert region._instance.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
        assert other._instance.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
        assert id(region._instance) in registry._instances
        assert id(other._instance) in registry._instances
        with pytest.raises(RuntimeError) as expired:
            run_owned.descriptor_scalars()
        assert str(expired.value) == f"L3-L2 region {run_owned.region_id} expired after orchestration run"
        _assert_first_read_raises_run_failed(worker, region, reads)
    finally:
        _release_started_worker(worker, shm)


def test_a_lane_poison_fatal_marks_the_worker_owned_region_run_failed(monkeypatch):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    reads: list[int] = []
    try:
        _install_scribbling_payload_read(monkeypatch, reads)
        resources = worker_module._RunResources()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        failure = RuntimeError("finalize_native_run failed with code 507018")
        result, _recorder = _finalize_recorded_run(worker, resources, 5, failure)
        assert result is failure
        assert region._instance.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
        _assert_first_read_raises_run_failed(worker, region, reads)
    finally:
        _release_started_worker(worker, shm)


@pytest.mark.parametrize(
    "reason",
    [
        comm_region.WorkerOwnedRegionReason.PEER_RELEASED,
        comm_region.WorkerOwnedRegionReason.FATE_UNKNOWN,
    ],
)
def test_run_failed_does_not_overwrite_a_more_specific_reason(monkeypatch, reason):
    worker, shm, _fake_c_worker = _make_started_sim_worker()
    try:
        _install_scribbling_payload_read(monkeypatch, [])
        resources = worker_module._RunResources()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        region._instance._unusable_reason = reason
        result, _recorder = _finalize_recorded_run(worker, resources, 9, RuntimeError("run failed"))
        assert result is not None
        assert region._instance.unusable_reason is reason
        assert region._instance._state is comm_region.RegionInstanceState.LIVE
        assert id(region._instance) in worker._region_instance_registry._instances
    finally:
        _release_started_worker(worker, shm)


def test_a_run_failed_worker_owned_region_releases_once_and_its_replacement_completes_a_run(monkeypatch):
    worker, shm, fake_c_worker = _make_started_sim_worker()
    reads: list[int] = []
    writes: list[int] = []
    try:
        _install_scribbling_payload_read(monkeypatch, reads)

        def copy_to(_handle, _offset, _src, nbytes):
            writes.append(int(nbytes))

        monkeypatch.setattr(comm_region, "_host_vmm_copy_to", copy_to)
        resources = worker_module._RunResources()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        result, _recorder = _finalize_recorded_run(worker, resources, 6, RuntimeError("run failed"))
        assert result is not None
        assert region._instance.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
        assert id(region._instance) in worker._region_instance_registry._instances
        worker._release_owned_worker_chip_region(region)
        assert fake_c_worker.release_calls == [(0, 1)]
        assert len(fake_c_worker.release_calls) == 1
        assert region._instance._state is comm_region.RegionInstanceState.CLOSED
        assert id(region._instance) not in worker._region_instance_registry._instances
        replacement = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        success, recorder = _finalize_recorded_run(worker, worker_module._RunResources(), 7, None)
        assert success is None
        assert recorder.released == [7]
        assert replacement._instance._state is comm_region.RegionInstanceState.LIVE
        assert replacement._instance.unusable_reason is None
        assert id(replacement._instance) in worker._region_instance_registry._instances
        assert len(fake_c_worker.release_calls) == 1
        _storage, payload = _sentinel_host_payload()
        with worker._worker_chip_region_host_access():
            replacement.payload_write(0, payload, nbytes=8)
        assert writes == [8]
    finally:
        _release_started_worker(worker, shm)
