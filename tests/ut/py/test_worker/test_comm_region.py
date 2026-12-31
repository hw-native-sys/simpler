# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Unit tests for the private region materializer."""

import dataclasses
import struct
import threading
from types import SimpleNamespace
from typing import Any, Optional, Union

import pytest
from _task_interface import (  # pyright: ignore[reportMissingImports]
    _ENDPOINT_FAILURE_IDENTITY_MAGIC,
    _decode_mailbox_endpoint_identity,
)
from simpler import WorkerSpec, comm_region
from simpler import comm_endpoints as ce
from simpler.buffer import AccessMode, AddressSpace, BackendKind, BufferDescriptor, CanonicalIdentity
from simpler.comm_provider import (
    ProviderCleanupFailure,
    ProviderReleaseResult,
    ProviderReleaseStatus,
    RegionAllocationError,
    RegionCleanupCause,
    RegionControlError,
    RegionControlErrorKind,
    RegionOperationKind,
    RegionPartKind,
)
from simpler.comm_region import (
    CounterPart,
    DelegatedSingleOwnerRegionShape,
    HostVmmCopyAccess,
    MaterializationContext,
    MaterializationError,
    MaterializationRefusal,
    NotifyOp,
    PayloadPart,
    RefusalReason,
    RegionCounter,
    RegionInstance,
    RegionInstanceRegistry,
    RegionInstanceState,
    RegionPartSpan,
    SignalTestResult,
    WaitCmp,
    _RegionPartAttachment,
    materialize_region_instance,
    project_region_allocation_spec,
    validate_single_owner_region_shape,
)
from simpler.orchestrator import _callback_frame_for, _callback_run
from simpler.task_interface import MAILBOX_RUN_ENTRY_STRIDE
from simpler.worker import (
    _OFF_ENTRY_ENDPOINT_DEVICE_ID,
    _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC,
    _OFF_ENTRY_ENDPOINT_KIND,
    _OFF_ENTRY_ENDPOINT_OP,
    _OFF_ENTRY_ENDPOINT_RESOURCE_ID,
    _OFF_ENTRY_RUN_ID,
    Worker,
    _Lifecycle,
    _RunResources,
)
from simpler.worker_chip_orch_comm import WorkerChipOrchRegion, worker_chip_orch_region_desc_from_local_views


def _ready(worker: Worker) -> Worker:
    worker._lifecycle = _Lifecycle.READY
    return worker


def _l3(device_ids=(0,)) -> Worker:
    worker = _ready(
        Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in device_ids]), transport="mailbox")
    )
    worker._worker = object()
    worker._next_level_worker_ids = list(range(len(device_ids)))
    return worker


def _l4_with_local_l3(device_ids=(0,)) -> Worker:
    child = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in device_ids])
    return _ready(Worker(WorkerSpec(4, children=[child]), transport="mailbox"))


def _context(worker: Worker, members, topology, layout=None) -> MaterializationContext:
    layout = layout or ce.RegionLayoutSpec(payload_bytes=64, counter_bytes=128)
    registry = worker._get_endpoint_registry()
    resolved = registry.resolve_region_spec(members, topology)
    plan = ce.BackendResolver(registry, worker._get_region_access_service()).plan(resolved, layout)
    return MaterializationContext(
        worker=worker,
        registry=registry,
        plan=plan,
        layout=layout,
    )


def _accepted_context(worker: Optional[Worker] = None) -> MaterializationContext:
    worker = worker or _l3(device_ids=[8, 9])
    worker._config = {
        **worker._config,
        "platform": "a2a3sim",
        "device_ids": list(worker._config.get("device_ids", [8, 9])),
    }
    return _context(
        worker,
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[1]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L3/L2[1]", ce.DEVICE_AICPU)),
    )


def _assert_refusal(ctx: MaterializationContext, reason: RefusalReason) -> None:
    with pytest.raises(MaterializationRefusal) as excinfo:
        validate_single_owner_region_shape(ctx)
    assert excinfo.value.reason is reason


def _owner_nonce_for(registry, provider: ce.EndpointRecord) -> bytes:
    for nonce, record in registry._by_owner_instance_id.items():
        if record.identity == provider.identity:
            return bytes(nonce)
    raise AssertionError(f"no owner nonce bound to {provider.path} {provider.deployment.value}")


def _aicpu_owner_nonce(worker: Worker, worker_id: int) -> bytes:
    worker._ensure_local_device_endpoint_identities()
    return bytes(worker._device_endpoint_identities[(int(worker_id), ce.DEVICE_AICPU)][0])


def _attachments(part: ce.RegionPartPlan) -> dict[ce.EndpointIdentity, ce.MemberAttachmentPlan]:
    return {attachment.member: attachment for attachment in part.attachments}


def _posix_descriptor(
    *,
    owner_nonce: bytes,
    buffer_id: int,
    nbytes: int,
    token: str,
    generation: int = 1,
    access: AccessMode = AccessMode.READWRITE,
) -> BufferDescriptor:
    return BufferDescriptor(
        CanonicalIdentity(bytes(owner_nonce), int(buffer_id), int(generation)),
        AddressSpace.HOST,
        access,
        BackendKind.POSIX_SHM,
        int(nbytes),
        token.encode("ascii"),
    )


def _vmm_shareable_body(*, device_id: int, shareable_handle: int, mapping_bytes: int) -> bytes:
    return (
        int(device_id).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + int(shareable_handle).to_bytes(8, "little")
        + int(mapping_bytes).to_bytes(8, "little")
    )


def _vmm_descriptor(
    *,
    owner_nonce: bytes,
    buffer_id: int,
    nbytes: int,
    device_id: int,
    shareable_handle: int,
    mapping_bytes: int,
    generation: int = 1,
) -> BufferDescriptor:
    return BufferDescriptor(
        CanonicalIdentity(bytes(owner_nonce), int(buffer_id), int(generation)),
        AddressSpace.DEVICE,
        AccessMode.READWRITE,
        BackendKind.VMM_SHAREABLE,
        int(nbytes),
        _vmm_shareable_body(device_id=device_id, shareable_handle=shareable_handle, mapping_bytes=mapping_bytes),
    )


def _materialize_default_region(worker: Worker, *, worker_owned: bool = False):
    return worker._materialize_region_instance(
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[1]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L3/L2[1]", ce.DEVICE_AICPU)),
        ce.RegionLayoutSpec(payload_bytes=64, counter_bytes=128),
        worker_owned=worker_owned,
    )


def _tracked(worker: Worker) -> tuple[RegionInstance, ...]:
    return tuple(worker._region_instance_registry._instances.values())


def _manual_two_member_context(
    worker: Worker,
    provider: ce.EndpointRecord,
    consumer: ce.EndpointRecord,
    layout: Optional[ce.RegionLayoutSpec] = None,
) -> MaterializationContext:
    layout = layout or ce.RegionLayoutSpec(payload_bytes=64, counter_bytes=128)
    registry = ce.EndpointRegistry(
        root_level=3,
        session_instance_id=worker._owner_instance_id,
        registry_epoch=worker._endpoint_registry_epoch,
        records=(consumer, provider),
    )
    provider_attachment = ce.MemberAttachmentPlan(
        member=provider.identity,
        role=ce.AttachmentRole.PROVIDER,
        adapter_kind=None,
        adapter_profile=None,
    )
    consumer_attachment = ce.MemberAttachmentPlan(
        member=consumer.identity,
        role=ce.AttachmentRole.CONSUMER,
        adapter_kind=ce.AdapterKind.OWNER_DELEGATED_COPY,
        adapter_profile=ce.AdapterProfile.HOST_VMM_COPY,
    )
    part_attachments = (provider_attachment, consumer_attachment)
    plan = ce.BackendPlan(
        ordered_members=(consumer.identity, provider.identity),
        payload=ce.RegionPartPlan(
            part=ce.RegionPartKind.PAYLOAD,
            backend_kind=ce.BackendKind.VMM_SHAREABLE,
            attachments=part_attachments,
        ),
        counter=ce.RegionPartPlan(
            part=ce.RegionPartKind.COUNTER,
            backend_kind=ce.BackendKind.VMM_SHAREABLE,
            attachments=(
                provider_attachment,
                dataclasses.replace(
                    consumer_attachment,
                    adapter_kind=ce.AdapterKind.DIRECT_MAP,
                    adapter_profile=ce.AdapterProfile.HOST_SVM_MAP,
                ),
            ),
        ),
        topology_plan=ce.SingleOwnerPlan(provider_endpoint=provider.identity),
    )
    return MaterializationContext(worker=worker, registry=registry, plan=plan, layout=layout)


def test_payload_part_validates_before_issue_and_uses_byte_span():
    access = _FakeAccess()
    part = PayloadPart(RegionPartSpan(offset=16, nbytes=8), access)
    payload = bytearray(b"abcdefgh")

    part.write(4, payload, 4)

    assert len(access.write_calls) == 1
    span, offset, _host_ptr, nbytes = access.write_calls[0]
    assert span == RegionPartSpan(offset=16, nbytes=8)
    assert (offset, nbytes) == (4, 4)

    with pytest.raises(ValueError, match="payload range"):
        part.write(6, payload, 4)
    assert len(access.write_calls) == 1


def test_host_vmm_copy_access_passes_absolute_mapping_offsets(monkeypatch):
    calls: list[tuple[str, int, int, int, int]] = []

    monkeypatch.setattr(
        "simpler.comm_region._host_vmm_copy_to",
        lambda handle, offset, host_ptr, nbytes: calls.append(("write", handle, offset, host_ptr, nbytes)),
    )
    monkeypatch.setattr(
        "simpler.comm_region._host_vmm_copy_from",
        lambda handle, offset, host_ptr, nbytes: calls.append(("read", handle, offset, host_ptr, nbytes)),
    )

    access = HostVmmCopyAccess(handle=7)
    span = RegionPartSpan(offset=64, nbytes=16)
    access.write_bytes(span, 4, 1234, 8)
    access.read_bytes(span, 8, 5678, 4)

    assert calls == [("write", 7, 68, 1234, 8), ("read", 7, 72, 5678, 4)]


def test_counter_part_owns_signal_semantics(monkeypatch):
    access = _FakeAccess()
    part = CounterPart(RegionPartSpan(offset=64, nbytes=16), access, handle=11)
    calls: list[tuple[Any, ...]] = []

    monkeypatch.setattr(
        "simpler.comm_region._region_counter_notify",
        lambda handle, offset, value, op: calls.append(("notify", handle, offset, value, op)),
    )
    monkeypatch.setattr(
        "simpler.comm_region._region_counter_test",
        lambda handle, offset, value, cmp: calls.append(("test", handle, offset, value, cmp)) or (False, 3),
    )
    monkeypatch.setattr(
        "simpler.comm_region._region_counter_wait",
        lambda handle, offset, value, cmp, timeout_ns: calls.append(("wait", handle, offset, value, cmp, timeout_ns))
        or (0, 0, 9, True, ""),
    )

    counter = part.counter(4)
    assert isinstance(counter, RegionCounter)
    counter.notify(5, NotifyOp.Set)
    result = counter.test(7, WaitCmp.GE)
    observed = counter.wait(9, WaitCmp.EQ, 0.25)

    assert result == SignalTestResult(matched=False, observed=3)
    assert observed == 9
    assert calls == [
        ("notify", 11, 68, 5, int(NotifyOp.Set)),
        ("test", 11, 68, 7, int(WaitCmp.GE)),
        ("wait", 11, 68, 9, int(WaitCmp.EQ), 250_000_000),
    ]

    with pytest.raises(ValueError, match="counter offset"):
        part.counter(2)
    with pytest.raises(ValueError, match="positive timeout"):
        counter.wait(1, WaitCmp.EQ, 0)


class _FakeAccess:
    def __init__(self) -> None:
        self.write_calls: list[tuple[RegionPartSpan, int, int, int]] = []
        self.read_calls: list[tuple[RegionPartSpan, int, int, int]] = []
        self.fail_write = False

    def write_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        self.write_calls.append((span, int(offset), int(host_ptr), int(nbytes)))
        if self.fail_write:
            raise RuntimeError("issued write failed")

    def read_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        self.read_calls.append((span, int(offset), int(host_ptr), int(nbytes)))


def test_shape_validation_accepts_l3_host_to_local_l2_aicpu_copy_plan():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)

    assert shape.consumer.path == "L3"
    assert shape.consumer.deployment is ce.HOST_CPU
    assert shape.provider.path == "L3/L2[1]"
    assert shape.provider.deployment is ce.DEVICE_AICPU
    assert shape.worker_id == 1


def test_shape_validation_accepts_l4_host_to_descendant_aicpu_plan():
    worker = _l4_with_local_l3(device_ids=[4])
    ctx = _context(
        worker,
        [ce.at("L4", ce.HOST_CPU), ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)),
    )
    shape = validate_single_owner_region_shape(ctx)
    assert isinstance(shape, DelegatedSingleOwnerRegionShape)
    assert shape.consumer.path == "L4"
    assert shape.provider.path == "L4/L3[0]/L2[0]"
    assert shape.first_hop_child_id == 0
    assert shape.provider_device_id == 4


def test_shape_validation_rejects_aicore_provider_until_it_has_a_materializer():
    worker = _l3(device_ids=[0])
    ctx = _context(
        worker,
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[0]", ce.DEVICE_AICORE)],
        ce.SingleOwner(provider=ce.at("L3/L2[0]", ce.DEVICE_AICORE)),
    )

    _assert_refusal(ctx, RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT)


def test_shape_validation_rejects_non_l2_child_provider_path():
    worker = _l3(device_ids=[0])
    session_id = worker._owner_instance_id
    registry_epoch = worker._endpoint_registry_epoch
    consumer = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 0),
        path="L3",
        deployment=ce.HOST_CPU,
        node_scope_id=0,
    )
    provider = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 1),
        path="L3/L1[0]",
        deployment=ce.DEVICE_AICPU,
        node_scope_id=0,
    )

    _assert_refusal(_manual_two_member_context(worker, provider, consumer), RefusalReason.NEEDS_DELEGATION)


def test_shape_validation_translates_worker_chip_id_value_error():
    worker = _l3(device_ids=[0])
    session_id = worker._owner_instance_id
    registry_epoch = worker._endpoint_registry_epoch
    consumer = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 0),
        path="L3",
        deployment=ce.HOST_CPU,
        node_scope_id=0,
    )
    provider = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 1),
        path="L3/L2[1]",
        deployment=ce.DEVICE_AICPU,
        node_scope_id=0,
    )

    _assert_refusal(_manual_two_member_context(worker, provider, consumer), RefusalReason.UNSUPPORTED_MEMBER_SHAPE)


def test_shape_validation_rejects_unsupported_plan_and_non_vmm_backing():
    unsupported = _context(
        _l3(device_ids=[0]),
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[0]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L3", ce.HOST_CPU)),
    )
    _assert_refusal(unsupported, RefusalReason.UNSUPPORTED_PLAN)

    ctx = _accepted_context()
    posix_payload = dataclasses.replace(ctx.plan.payload, backend_kind=ce.BackendKind.POSIX_SHM)
    _assert_refusal(
        dataclasses.replace(ctx, plan=dataclasses.replace(ctx.plan, payload=posix_payload)),
        RefusalReason.UNSUPPORTED_BACKEND_KIND,
    )


def test_shape_validation_rejects_swapped_payload_and_counter():
    ctx = _accepted_context()
    swapped = dataclasses.replace(ctx.plan, payload=ctx.plan.counter, counter=ctx.plan.payload)
    _assert_refusal(dataclasses.replace(ctx, plan=swapped), RefusalReason.UNSUPPORTED_ATTACHMENT)


def test_shape_validation_rejects_payload_mapping_and_extra_consumers():
    ctx = _accepted_context()
    host = validate_single_owner_region_shape(ctx).consumer.identity
    payload_by_member = _attachments(ctx.plan.payload)
    payload_by_member[host] = dataclasses.replace(
        payload_by_member[host],
        adapter_kind=ce.AdapterKind.DIRECT_MAP,
        adapter_profile=ce.AdapterProfile.HOST_SVM_MAP,
    )
    direct_map_payload = dataclasses.replace(ctx.plan.payload, attachments=tuple(payload_by_member.values()))
    _assert_refusal(
        dataclasses.replace(ctx, plan=dataclasses.replace(ctx.plan, payload=direct_map_payload)),
        RefusalReason.UNSUPPORTED_ATTACHMENT,
    )

    worker = _l3(device_ids=[0])
    decisions: dict[
        tuple[Any, ce.AdapterKind, ce.AdapterProfile],
        Union[ce.RegionAccessDecision, bool],
    ] = {
        (
            ce.BackendKind.VMM_SHAREABLE,
            ce.AdapterKind.OWNER_DELEGATED_COPY,
            ce.AdapterProfile.HOST_VMM_COPY,
        ): True,
        (
            ce.BackendKind.VMM_SHAREABLE,
            ce.AdapterKind.DIRECT_MAP,
            ce.AdapterProfile.HOST_SVM_MAP,
        ): True,
        (
            ce.BackendKind.VMM_SHAREABLE,
            ce.AdapterKind.DEVICE_PEER,
            ce.AdapterProfile.DEVICE_VMM_PEER_IMPORT,
        ): True,
    }
    worker._region_access_service = ce.StaticRegionAccessService(decisions)
    extra = _context(
        worker,
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[0]", ce.DEVICE_AICPU), ce.at("L3/L2[0]", ce.DEVICE_AICORE)],
        ce.SingleOwner(provider=ce.at("L3/L2[0]", ce.DEVICE_AICPU)),
    )
    _assert_refusal(extra, RefusalReason.UNSUPPORTED_MEMBER_SHAPE)


def test_shape_validation_rejects_remote_endpoint_member():
    worker = _l3(device_ids=[0])
    session_id = worker._owner_instance_id
    registry_epoch = worker._endpoint_registry_epoch
    consumer = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 0),
        path="L3",
        deployment=ce.HOST_CPU,
        node_scope_id=0,
    )
    remote_provider = ce.EndpointRecord(
        identity=ce.EndpointIdentity(session_id, registry_epoch, 1),
        path="L3/L2[0]",
        deployment=ce.DEVICE_AICPU,
        node_scope_id=1,
    )

    _assert_refusal(
        _manual_two_member_context(worker, remote_provider, consumer),
        RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
    )


def test_shape_validation_rejects_device_peer_consumer_attachment():
    ctx = _accepted_context()
    host = validate_single_owner_region_shape(ctx).consumer.identity
    payload_by_member = _attachments(ctx.plan.payload)
    payload_by_member[host] = dataclasses.replace(
        payload_by_member[host],
        adapter_kind=ce.AdapterKind.DEVICE_PEER,
        adapter_profile=ce.AdapterProfile.DEVICE_VMM_PEER_IMPORT,
    )
    device_peer_payload = dataclasses.replace(ctx.plan.payload, attachments=tuple(payload_by_member.values()))

    _assert_refusal(
        dataclasses.replace(ctx, plan=dataclasses.replace(ctx.plan, payload=device_peer_payload)),
        RefusalReason.UNSUPPORTED_ATTACHMENT,
    )


def test_shape_validation_rejects_duplicate_attachment_members():
    ctx = _accepted_context()
    duplicate_payload = dataclasses.replace(
        ctx.plan.payload,
        attachments=ctx.plan.payload.attachments + (ctx.plan.payload.attachments[-1],),
    )

    _assert_refusal(
        dataclasses.replace(ctx, plan=dataclasses.replace(ctx.plan, payload=duplicate_payload)),
        RefusalReason.UNSUPPORTED_ATTACHMENT,
    )


class _FakeLease:
    def __init__(
        self,
        calls: list[tuple],
        name: str,
        handle: int,
        *,
        fail_close: bool = False,
        mapped_base: Optional[int] = 0,
        worker: Any = None,
    ) -> None:
        self._calls = calls
        self._name = name
        self.handle = handle
        self.mapped_base = None if mapped_base is None else int(mapped_base)
        self.closed = False
        self._fail_close = fail_close
        self._worker = worker

    def close(self) -> None:
        if self.closed:
            return
        record_region = self._worker is not None and getattr(self._worker, "_mapping_close_records_region", False)
        if record_region:
            self._calls.append(("mapping_close", self._name, _region_id_of_lease(self._worker, self)))
        else:
            self._calls.append(("mapping_close", self._name))
        if self._fail_close:
            raise RuntimeError(f"{self._name} mapping close failed")
        self.closed = True


class _FakeNativeWorker:
    def __init__(
        self,
        calls: list[tuple],
        *,
        owner_nonce: bytes,
        fail_release: bool = False,
        allocate_error: Optional[BaseException] = None,
        mutate_success=None,
    ) -> None:
        self._calls = calls
        self._owner_nonce = bytes(owner_nonce)
        self._fail_release = fail_release
        self._allocate_error = allocate_error
        self._mutate_success = mutate_success
        self._last_resource_id = 42

    def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
        from simpler.comm_provider import ProviderReleaseResult, ProviderReleaseStatus, RegionAllocationError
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
            request = envelope.decode_terminal()
            spec = request.spec
            self._calls.append(("allocate", int(spec.payload.logical_bytes), int(spec.counter.logical_bytes)))
            if self._allocate_error is not None:
                if isinstance(self._allocate_error, RegionAllocationError):
                    committed = encode_reply(
                        DelegatedAllocateReply(
                            tag=DelegatedAllocateReplyTag.ERROR,
                            session_instance_id=envelope.session_instance_id,
                            transaction_id=envelope.transaction_id,
                            error=self._allocate_error,
                        )
                    )
                    publish_reply(memoryview(staged), committed)
                    return bytes(staged)
                raise self._allocate_error
            result, payload_view, counter_view = _committed_success(spec, owner_nonce=self._owner_nonce)
            self._last_resource_id = int(result.provider_resource_id)
            committed = encode_reply(
                DelegatedAllocateReply(
                    tag=DelegatedAllocateReplyTag.ALLOCATED,
                    session_instance_id=envelope.session_instance_id,
                    transaction_id=envelope.transaction_id,
                    result=result,
                    payload_view=payload_view,
                    counter_view=counter_view,
                )
            )
            publish_reply(memoryview(staged), committed)
            if self._mutate_success is not None:
                self._mutate_success(staged)
            return bytes(staged)
        self._calls.append(("release", int(worker_id), int(self._last_resource_id)))
        request = envelope.decode_terminal()
        committed = encode_reply(
            DelegatedReleaseReply(
                tag=DelegatedReleaseReplyTag.RELEASED,
                session_instance_id=envelope.session_instance_id,
                transaction_id=request.transaction_id,
                result=ProviderReleaseResult(
                    provider_resource_id=int(self._last_resource_id),
                    status=ProviderReleaseStatus.RELEASED,
                ),
            )
        )
        publish_reply(memoryview(staged), committed)
        if self._fail_release:
            raise RuntimeError("release failed")
        return bytes(staged)


def _committed_success(
    spec,
    *,
    resource_id: int = 42,
    shm_names=None,
    payload_base: int = 0,
    counter_base: int = 64,
    owner_nonce: bytes,
):
    from simpler.comm_provider import (
        RegionAllocationResult,
        RegionExportDescriptor,
        RegionPartKind,
        RegionPartLocalView,
    )

    names = shm_names or (f"pto_payload_{resource_id}", f"pto_counter_{resource_id}")
    result = RegionAllocationResult(
        provider_resource_id=int(resource_id),
        export_descriptor=RegionExportDescriptor(
            payload=_posix_descriptor(
                owner_nonce=owner_nonce,
                buffer_id=1,
                nbytes=int(spec.payload.logical_bytes),
                token=names[0].lstrip("/"),
            ),
            counter=_posix_descriptor(
                owner_nonce=owner_nonce,
                buffer_id=2,
                nbytes=int(spec.counter.logical_bytes),
                token=names[1].lstrip("/"),
            ),
        ),
    )
    payload_view = RegionPartLocalView(RegionPartKind.PAYLOAD, int(payload_base), int(spec.payload.logical_bytes))
    counter_view = RegionPartLocalView(RegionPartKind.COUNTER, int(counter_base), int(spec.counter.logical_bytes))
    return result, payload_view, counter_view


def _lease_name(part: Optional[RegionPartKind]) -> str:
    if part is RegionPartKind.PAYLOAD:
        return "payload"
    if part is RegionPartKind.COUNTER:
        return "counter"
    raise AssertionError(f"imported region part {part!r} is neither payload nor counter")


def _region_id_of_lease(worker: Any, lease: _FakeLease) -> int:
    for instance in worker._region_instance_registry._instances.values():
        for attachment in (instance._payload_attachment, instance._counter_attachment):
            if attachment is not None and attachment.native_lease is lease:
                return int(instance.provider_resource_id)
    raise AssertionError("mapping close has no owning region")


@pytest.fixture
def region_worker(monkeypatch):
    def build(
        *,
        fail_mapping_close: bool = False,
        fail_release: bool = False,
        fail_first_import: bool = False,
        fail_second_import: bool = False,
        allocate_error: Optional[BaseException] = None,
        mutate_success=None,
        device_ids=(8, 9),
    ):
        worker = _l3(device_ids=device_ids)
        worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": list(device_ids)}
        calls: list[tuple] = []
        leases: list[_FakeLease] = []
        worker._worker = _FakeNativeWorker(
            calls,
            owner_nonce=_aicpu_owner_nonce(worker, 1),
            fail_release=fail_release,
            allocate_error=allocate_error,
            mutate_success=mutate_success,
        )
        monkeypatch.setattr(worker, "_consume_worker_host_mapped_cleanup_error", lambda _api: None)

        def fake_import(
            _worker_id,
            _resource_id,
            descriptor,
            *,
            part=None,
            expected_device_id=None,
            import_owner=None,
            map_counter=False,
        ):
            name = _lease_name(part)
            lease = _FakeLease(
                calls,
                name,
                handle=100 + len(leases),
                fail_close=fail_mapping_close,
                mapped_base=0 if part is RegionPartKind.PAYLOAD else 64,
                worker=worker,
            )
            calls.append(("import", name, int(descriptor.nbytes), part))
            if fail_first_import and part is RegionPartKind.PAYLOAD:
                raise RuntimeError("first import failed")
            if fail_second_import and part is RegionPartKind.COUNTER:
                raise RuntimeError("second import failed")
            leases.append(lease)
            return lease

        monkeypatch.setattr(worker, "_import_region_part_lease", fake_import)
        return worker, calls, leases

    return build


def test_worker_materializes_region_instance_and_closes_single_region(region_worker):
    worker, calls, leases = region_worker()
    instance = _materialize_default_region(worker)

    assert instance.state is RegionInstanceState.LIVE
    assert instance.worker_id == 1
    assert instance._payload_attachment is not None
    assert instance._counter_attachment is not None
    assert instance._payload_attachment.native_lease is leases[0]
    assert instance._counter_attachment.native_lease is leases[1]
    assert instance._payload_part is not None
    assert instance._counter_part is not None
    assert instance._payload_attachment is not instance._counter_attachment
    assert instance._payload_attachment.native_lease.handle != instance._counter_attachment.native_lease.handle
    assert instance._payload_attachment.identity != instance._counter_attachment.identity
    assert instance._payload_part.span == RegionPartSpan(offset=0, nbytes=64)
    assert instance._counter_part.span == RegionPartSpan(offset=0, nbytes=128)

    with worker._control_reservation("test_region_instance"):
        instance.close()
        instance.close()
    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]
    assert all(lease.closed for lease in leases)


def test_region_instance_constructs_separate_w4_part_slots_and_routes_access(region_worker, monkeypatch):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker)
    routed: list[tuple[Any, ...]] = []

    def payload_write(self, offset, host_buffer, nbytes=None, *, on_error):
        assert on_error == instance.record_data_plane_error
        routed.append(("payload_write", self.span, offset, host_buffer, nbytes))

    def payload_read(self, offset, host_buffer, nbytes=None, *, on_error):
        assert on_error == instance.record_data_plane_error
        routed.append(("payload_read", self.span, offset, host_buffer, nbytes))

    def counter(self, offset):
        routed.append(("counter", self.span, offset))
        return "w4-counter"

    monkeypatch.setattr(PayloadPart, "write", payload_write)
    monkeypatch.setattr(PayloadPart, "read", payload_read)
    monkeypatch.setattr(CounterPart, "counter", counter)

    assert instance._payload_part is not instance._counter_part
    with worker._control_reservation("test_region_instance"):
        instance.payload_write(4, "src", nbytes=8)
        instance.payload_read(12, "dst")
        assert instance.counter(16) == "w4-counter"

    assert routed == [
        ("payload_write", RegionPartSpan(offset=0, nbytes=64), 4, "src", 8),
        ("payload_read", RegionPartSpan(offset=0, nbytes=64), 12, "dst", None),
        ("counter", RegionPartSpan(offset=0, nbytes=128), 16),
    ]


def test_region_instance_rejects_access_construction_from_non_host_vmm_copy_attachment(region_worker):
    worker, calls, _leases = region_worker()
    ctx = _accepted_context(worker)
    consumer = validate_single_owner_region_shape(ctx).consumer.identity
    payload_by_member = _attachments(ctx.plan.payload)
    payload_by_member[consumer] = dataclasses.replace(
        payload_by_member[consumer],
        adapter_kind=ce.AdapterKind.DIRECT_MAP,
        adapter_profile=ce.AdapterProfile.HOST_SHM_MAP,
    )
    bad_payload = dataclasses.replace(ctx.plan.payload, attachments=tuple(payload_by_member.values()))
    bad_ctx = dataclasses.replace(ctx, plan=dataclasses.replace(ctx.plan, payload=bad_payload))

    with pytest.raises(MaterializationRefusal) as excinfo:
        from simpler.comm_region import materialize_region_instance

        materialize_region_instance(bad_ctx)

    assert excinfo.value.reason is RefusalReason.UNSUPPORTED_ATTACHMENT
    assert calls == []
    assert worker._region_instance_registry._instances == {}


def test_live_region_instance_close_reuses_one_shot_cleanup(region_worker):
    worker, calls, _leases = region_worker()
    instance = _materialize_default_region(worker)

    with worker._control_reservation("test_region_instance"):
        instance.close()
        instance.close()

    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]
    with worker._control_reservation("test_region_instance"):
        instance.close()
    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    with pytest.raises(MaterializationError, match="not live"):
        instance.payload_write(0, "src")


def test_region_instance_close_failure_marks_failed_and_poisons_worker(region_worker):
    worker, calls, _leases = region_worker(fail_mapping_close=True)
    instance = _materialize_default_region(worker)

    with worker._control_reservation("test_region_instance"):
        with pytest.raises(RuntimeError, match="mapping close failed"):
            instance.close()

    assert instance.state is RegionInstanceState.CLOSE_FAILED
    assert _tracked(worker) == (instance,)
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    with pytest.raises(RuntimeError, match="not live"):
        instance.payload_write(0, "src")
    with pytest.raises(RuntimeError, match="mapping close failed"):
        instance.close()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
    ]


def test_region_instance_close_failure_replays_cached_error(region_worker):
    worker, calls, _leases = region_worker(fail_mapping_close=True)
    instance = _materialize_default_region(worker)

    with worker._control_reservation("test_region_instance"):
        with pytest.raises(RuntimeError, match="mapping close failed") as first_excinfo:
            instance.close()
        with pytest.raises(RuntimeError, match="mapping close failed") as second_excinfo:
            instance.close()

    assert instance.state is RegionInstanceState.CLOSE_FAILED
    assert _tracked(worker) == (instance,)
    assert second_excinfo.value is first_excinfo.value
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
    ]


def test_callback_region_close_before_submit_retired_from_run_cleanup(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with _callback_run(17, worker):
            instance = _materialize_default_region(worker)
            instance.close()
    finally:
        worker._building_run_resources = None

    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    worker._region_instance_registry.cleanup_run(resources)
    assert _tracked(worker) == ()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_callback_region_run_cleanup_then_later_close_is_idempotent(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with _callback_run(18, worker):
            instance = _materialize_default_region(worker)
            frame = _callback_frame_for(worker)
            assert frame is not None
            frame.has_submitted_task = True
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                instance.close()
    finally:
        worker._building_run_resources = None

    worker._region_instance_registry.cleanup_run(resources)

    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    instance.close()
    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_callback_region_data_plane_after_submit_uses_mapped_view(region_worker, monkeypatch):
    worker, _calls, _leases = region_worker()
    routed: list[str] = []

    def payload_write(self, offset, host_buffer, nbytes=None, *, on_error):
        assert on_error == instance.record_data_plane_error
        routed.append("payload_write")

    def payload_read(self, offset, host_buffer, nbytes=None, *, on_error):
        assert on_error == instance.record_data_plane_error
        routed.append("payload_read")

    def counter(self, offset):
        routed.append("counter")
        return "counter"

    monkeypatch.setattr(PayloadPart, "write", payload_write)
    monkeypatch.setattr(PayloadPart, "read", payload_read)
    monkeypatch.setattr(CounterPart, "counter", counter)

    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with _callback_run(19, worker):
            instance = _materialize_default_region(worker)
            frame = _callback_frame_for(worker)
            assert frame is not None
            frame.has_submitted_task = True
            instance.payload_write(0, "src")
            instance.payload_read(0, "dst")
            assert instance.counter(0) == "counter"
            with pytest.raises(RuntimeError, match="cannot follow a task submission"):
                instance.close()
    finally:
        worker._building_run_resources = None

    assert routed == ["payload_write", "payload_read", "counter"]


def test_materialize_tracks_before_allocate_and_create_failure_is_not_live(region_worker):
    worker, calls, _leases = region_worker(allocate_error=RuntimeError("create failed"))

    with pytest.raises(RuntimeError, match="create failed"):
        worker._materialize_region_instance(
            [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[1]", ce.DEVICE_AICPU)],
            ce.SingleOwner(provider=ce.at("L3/L2[1]", ce.DEVICE_AICPU)),
            ce.RegionLayoutSpec(payload_bytes=64, counter_bytes=128),
        )

    assert calls == [("allocate", 64, 128)]
    assert _tracked(worker) == ()
    assert worker._delegated_session_fatal is not None


def test_materialize_tracks_before_allocate(region_worker, monkeypatch):
    worker, calls, _leases = region_worker()
    seen: list[int] = []
    native = worker._worker
    original = native.control_payload

    def observe(*args, **kwargs):
        seen.append(len(worker._region_instance_registry._instances))
        return original(*args, **kwargs)

    native.control_payload = observe
    instance = _materialize_default_region(worker)
    assert seen == [1]
    assert instance.state is RegionInstanceState.LIVE
    assert calls[:1] == [("allocate", 64, 128)]


def test_first_import_failure_releases_once_and_poisons(region_worker):
    worker, calls, leases = region_worker(fail_first_import=True)
    with pytest.raises(RuntimeError, match="first import failed"):
        _materialize_default_region(worker)

    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("release", 1, 42),
    ]
    assert leases == []


def test_second_import_failure_closes_first_lease_and_poisons(region_worker):
    worker, calls, leases = region_worker(fail_second_import=True)
    with pytest.raises(RuntimeError, match="second import failed"):
        _materialize_default_region(worker)

    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("release", 1, 42),
    ]
    assert leases[0].closed is True
    assert len(leases) == 1


def _overlap_allocated_counter_view(staged: bytearray) -> None:
    from simpler.comm_provider import RegionPartKind
    from simpler.comm_provider_control import ALLOCATE_COUNTER_VIEW_OFFSET

    struct.pack_into("<IIQQ", staged, ALLOCATE_COUNTER_VIEW_OFFSET, int(RegionPartKind.COUNTER), 0, 0, 128)


def test_invalid_success_reply_releases_once_and_never_imports(region_worker):
    worker, calls, leases = region_worker(mutate_success=_overlap_allocated_counter_view)
    with pytest.raises(RegionControlError, match="must not overlap") as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value.kind is RegionControlErrorKind.INVALID_FIELD_VALUE

    assert _tracked(worker) == ()
    assert worker._delegated_session_fatal is not None
    assert calls == [("allocate", 64, 128)]
    assert leases == []


def test_invalid_success_compensation_debt_releases_once_and_survives_until_sweep(region_worker):
    worker, calls, leases = region_worker(fail_release=True, mutate_success=_overlap_allocated_counter_view)
    with pytest.raises(RegionControlError, match="must not overlap") as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value.kind is RegionControlErrorKind.INVALID_FIELD_VALUE

    assert _tracked(worker) == ()
    assert worker._delegated_session_fatal is not None
    assert calls == [("allocate", 64, 128)]
    assert leases == []


def test_successful_close_then_materialize_and_close_again(region_worker):
    worker, calls, _leases = region_worker()
    first = _materialize_default_region(worker)
    with worker._control_reservation("test_region_instance"):
        first.close()
    assert first.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()

    second = _materialize_default_region(worker)
    assert second.state is RegionInstanceState.LIVE
    assert second is not first
    with worker._control_reservation("test_region_instance"):
        second.close()
    assert second.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls.count(("allocate", 64, 128)) == 2
    assert sum(1 for item in calls if item[0] == "import") == 4
    assert sum(1 for item in calls if item[0] == "mapping_close") == 4
    assert [item for item in calls if item[0] == "release"] == [
        ("release", 1, 42),
        ("release", 1, 42),
    ]


def test_committed_local_base_zero_is_not_treated_as_absent(region_worker):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker)
    assert instance._payload_part is not None
    assert instance._counter_part is not None
    assert instance._payload_part.span.offset == 0
    assert instance._counter_part.span.offset == 0
    assert instance.state is RegionInstanceState.LIVE


def test_allocation_error_without_debt_retires_closed_without_release(region_worker):
    from simpler.comm_provider import RegionAllocationError, RegionControlErrorKind, RegionOperationKind, RegionPartKind

    error = RegionAllocationError(
        provisional_resource_id=9,
        control_kind=RegionControlErrorKind.BACKEND_FAILURE,
        failed_part=RegionPartKind.PAYLOAD,
        failed_operation=RegionOperationKind.MATERIALIZE,
        cleanup_debt_remaining=False,
        message="create failed cleanly",
    )
    worker, calls, _leases = region_worker(allocate_error=error)
    with pytest.raises(RegionAllocationError):
        _materialize_default_region(worker)

    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert worker._delegated_session_fatal is None
    assert calls == [("allocate", 64, 128)]


def test_allocation_error_with_debt_is_close_failed_without_release_client(region_worker):
    from simpler.comm_provider import RegionAllocationError, RegionControlErrorKind, RegionOperationKind, RegionPartKind

    error = RegionAllocationError(
        provisional_resource_id=9,
        control_kind=RegionControlErrorKind.BACKEND_FAILURE,
        failed_part=RegionPartKind.PAYLOAD,
        failed_operation=RegionOperationKind.MATERIALIZE,
        cleanup_debt_remaining=True,
        message="create left debt",
    )
    worker, calls, _leases = region_worker(allocate_error=error)
    with pytest.raises(RegionAllocationError) as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value.control_kind is RegionControlErrorKind.BACKEND_FAILURE
    assert excinfo.value.cleanup_debt_remaining is True

    tracked = _tracked(worker)
    assert len(tracked) == 1
    assert tracked[0]._state is RegionInstanceState.CLOSE_FAILED
    assert tracked[0]._delegated_release_edge is False
    assert worker._delegated_session_fatal is not None
    assert calls == [("allocate", 64, 128)]


def test_registry_run_membership_cleanup_closes_only_that_run(region_worker):
    worker, calls, _leases = region_worker()
    first = _RunResources()
    second = _RunResources()
    worker._building_run_resources = first
    try:
        first_instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    worker._building_run_resources = second
    try:
        second_instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None

    assert {first_instance, second_instance} == set(_tracked(worker))
    worker._region_instance_registry.cleanup_run(first)
    assert first_instance.state is RegionInstanceState.CLOSED
    assert second_instance.state is RegionInstanceState.LIVE
    assert _tracked(worker) == (second_instance,)
    assert [item for item in calls if item[0] == "release"] == [("release", 1, 42)]

    worker._region_instance_registry.cleanup_run(second)
    assert second_instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert [item for item in calls if item[0] == "release"] == [("release", 1, 42), ("release", 1, 42)]


def test_worker_owned_scope_survives_run_and_none_cleanup_until_sweep(region_worker):
    worker, _calls, _leases = region_worker()
    registry = worker._region_instance_registry
    first = _RunResources()
    worker._building_run_resources = first
    try:
        run_instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    none_instance = _materialize_default_region(worker)
    worker_instance = _materialize_default_region(worker, worker_owned=True)

    assert {run_instance, none_instance, worker_instance} == set(_tracked(worker))
    assert registry._run_scopes[id(worker_instance)] is registry.worker_scope
    assert registry._run_scopes[id(worker_instance)] is not None

    registry.cleanup_run(first)
    assert run_instance.state is RegionInstanceState.CLOSED
    assert none_instance.state is RegionInstanceState.LIVE
    assert worker_instance.state is RegionInstanceState.LIVE
    assert id(worker_instance) in registry._instances
    assert _tracked(worker) == (none_instance, worker_instance)
    assert registry._run_scopes[id(worker_instance)] is registry.worker_scope

    registry.cleanup_run(None)
    assert none_instance.state is RegionInstanceState.CLOSED
    assert worker_instance.state is RegionInstanceState.LIVE
    assert id(worker_instance) in registry._instances
    assert _tracked(worker) == (worker_instance,)
    assert registry._run_scopes[id(worker_instance)] is registry.worker_scope

    registry.sweep()
    assert registry._instances == {}
    assert _tracked(worker) == ()


def test_registry_run_cleanup_closes_live_instances(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None

    assert instance.state is RegionInstanceState.LIVE
    assert _tracked(worker) == (instance,)
    worker._region_instance_registry.cleanup_run(resources)
    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_allocation_error_with_debt_survives_run_cleanup_until_sweep_without_release(region_worker):
    from simpler.comm_provider import RegionAllocationError, RegionControlErrorKind, RegionOperationKind, RegionPartKind

    error = RegionAllocationError(
        provisional_resource_id=9,
        control_kind=RegionControlErrorKind.BACKEND_FAILURE,
        failed_part=RegionPartKind.PAYLOAD,
        failed_operation=RegionOperationKind.MATERIALIZE,
        cleanup_debt_remaining=True,
        message="create left debt",
    )
    worker, calls, _leases = region_worker(allocate_error=error)
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with pytest.raises(RegionAllocationError) as excinfo:
            _materialize_default_region(worker)
        assert excinfo.value.control_kind is RegionControlErrorKind.BACKEND_FAILURE
        assert excinfo.value.cleanup_debt_remaining is True
    finally:
        worker._building_run_resources = None

    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    assert instance._delegated_release_edge is False
    worker._region_instance_registry.cleanup_run(resources)
    assert _tracked(worker) == (instance,)
    assert calls == [("allocate", 64, 128)]
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert calls == [("allocate", 64, 128)]


@pytest.mark.parametrize("part", [RegionPartKind.PAYLOAD, RegionPartKind.COUNTER])
def test_interrupted_import_recovers_registered_mapping_before_release(region_worker, monkeypatch, part):
    worker, calls, leases = region_worker()
    original_import = worker._import_region_part_lease
    pending = {}

    def interrupt_import(*args, import_owner, **kwargs):
        lease = original_import(*args, **kwargs)
        if kwargs["part"] is part:
            pending[import_owner] = lease
            raise KeyboardInterrupt
        return lease

    def close_owner(owner):
        pending.pop(owner).close()

    monkeypatch.setattr(worker, "_import_region_part_lease", interrupt_import)
    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_close_owner", close_owner)
    with pytest.raises(KeyboardInterrupt):
        _materialize_default_region(worker)
    assert not pending
    assert leases and all(lease.closed for lease in leases)
    assert calls[-1] == ("release", 1, 42)
    assert not _tracked(worker)


@pytest.mark.parametrize("recovered", [False, True])
def test_mpi_provider_release_debt_survives_sweep(region_worker, recovered):
    worker, calls, leases = region_worker(fail_release=True)
    instance = _materialize_default_region(worker)
    instance._mpi_provider = True
    worker._mpi_direct_worker_ids = (1,)
    native = worker._worker
    from simpler.worker import _CTRL_DELEGATED_REGION  # noqa: PLC0415

    native.remote_domain_control = lambda worker_id, _command, payload: native.control_payload(
        None, worker_id, _CTRL_DELEGATED_REGION, payload, None
    )
    with worker._control_reservation("test_region_instance"):
        with pytest.raises(RuntimeError, match="release failed"):
            instance.close()
    assert all(lease.closed for lease in leases)
    if recovered:
        worker._worker._fail_release = False
        worker._region_instance_registry.sweep()
        assert not _tracked(worker)
        assert instance.state is RegionInstanceState.CLOSED
    else:
        with pytest.raises(RuntimeError, match="release failed"):
            worker._region_instance_registry.sweep()
        assert _tracked(worker) == (instance,)
    assert calls.count(("release", 1, 42)) == 2
    assert [call for call in calls if call[0] == "mapping_close"] == [
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
    ]


@pytest.mark.parametrize("route_unavailable", [False, True])
def test_nested_provider_release_forwards_only_terminal_route_failure(region_worker, route_unavailable):
    from simpler.comm_provider_control import (
        RELEASE_REPLY_BYTES,
        DelegatedReleaseReplyTag,
        DelegatedReleaseRequest,
        encode_request,
        parse_reply,
    )
    from simpler.worker import _forward_delegated_region

    worker, _, _ = region_worker()
    parent_path = "L4/L3[0]"
    spec = SimpleNamespace(worker_id=1, level=2)
    hub = SimpleNamespace(session_snapshot=lambda: (False, "", [1] if route_unavailable else []))
    worker._mpi_direct_worker_ids = (1,)
    worker._mpi_direct_session = SimpleNamespace(
        hub=hub, retired=False, topology=SimpleNamespace(children_of=lambda _rank: [spec]), parent_rank=1
    )

    def fail(*_args):
        raise TimeoutError("provider release reply timed out")

    worker._worker.remote_domain_control = fail
    request = DelegatedReleaseRequest(
        session_instance_id=bytes.fromhex("0102030405060708"), transaction_id=1, provider_path=b"L4/L3[0]/L2[1]"
    )
    staged = encode_request(request, staged_capacity=RELEASE_REPLY_BYTES)
    with memoryview(staged) as view:
        if not route_unavailable:
            with pytest.raises(TimeoutError, match="provider release reply timed out"):
                _forward_delegated_region(worker, parent_path, view)
            return
        _forward_delegated_region(worker, parent_path, view)
        reply = parse_reply(view).decode_outcome()
    assert reply.tag == DelegatedReleaseReplyTag.ERROR
    assert reply.error_kind == RegionControlErrorKind.STORE_LIFECYCLE
    assert reply.transaction_id == request.transaction_id


def test_mpi_region_close_retries_when_only_planning_session_is_retired(region_worker, monkeypatch):
    worker, calls, leases = region_worker()
    instance = _materialize_default_region(worker)
    instance._mpi_provider = True
    worker._mpi_direct_worker_ids = (1,)
    hub = SimpleNamespace(session_snapshot=lambda: (False, "", []))
    session = SimpleNamespace(hub=hub, retired=False, active=True, session_epoch=1, failure="")
    worker._mpi_direct_session = session
    worker._worker.check_control_payloads_retired = lambda: None
    worker._worker.close = lambda: calls.append(("ordered_shutdown",))

    def release(**_route):
        assert session.retired and all(lease.closed for lease in leases)
        calls.append(("release_attempt",))
        if calls.count(("release_attempt",)) == 1:
            raise TimeoutError("provider release reply timed out")
        return ProviderReleaseResult(42, ProviderReleaseStatus.ALREADY_GONE)

    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
    with pytest.raises(TimeoutError, match="provider release reply timed out"):
        worker.close()
    assert _tracked(worker) == (instance,) and ("ordered_shutdown",) not in calls
    assert worker._region_instance_registry.terminal_release_error is None

    worker.close()
    assert not _tracked(worker)
    assert calls.count(("release_attempt",)) == 2
    assert calls.count(("ordered_shutdown",)) == 1


@pytest.mark.parametrize("failure", ["provider_reply", "hub_terminal", "route_unavailable", "vmm_unconfirmed"])
def test_mpi_terminal_region_release_aborts_without_ordered_shutdown(region_worker, monkeypatch, failure):
    from simpler.comm_provider_control import DelegatedReleaseReply, DelegatedReleaseReplyTag  # noqa: PLC0415

    worker, calls, leases = region_worker()
    instance = _materialize_default_region(worker)
    instance._mpi_provider = True

    def release(*, session_instance_id, transaction_id, provider_path):
        calls.append(("terminal_release", transaction_id))
        assert all(lease.closed for lease in leases)
        if failure == "vmm_unconfirmed":
            return ProviderReleaseResult(
                42,
                ProviderReleaseStatus.CLEANUP_INCOMPLETE,
                (
                    ProviderCleanupFailure(
                        RegionPartKind.PAYLOAD,
                        RegionOperationKind.RELEASE,
                        RegionCleanupCause.RELEASE_OUTCOME_UNCONFIRMED,
                    ),
                ),
            )
        if failure != "provider_reply":
            raise RuntimeError("Direct MPI release did not get a reply")
        return DelegatedReleaseReply(
            tag=DelegatedReleaseReplyTag.ERROR,
            session_instance_id=session_instance_id,
            transaction_id=transaction_id,
            error_kind=RegionControlErrorKind.INTERNAL_INVARIANT,
        )

    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)

    class Hub:
        terminal_error = ""

        def fail(self, message):
            self.terminal_error = message
            calls.append(("mpi_failure",))

        def session_snapshot(self):
            error = "health check failed" if failure == "hub_terminal" else ""
            unavailable = [1] if failure == "route_unavailable" else []
            return False, error, unavailable

    hub = Hub()
    worker._mpi_direct_session = SimpleNamespace(hub=hub, retired=False, active=True, session_epoch=1, failure="")
    worker._mpi_direct_worker_ids = (1,)
    worker._worker.check_control_payloads_retired = lambda: None
    worker._worker.close = lambda: calls.append(("abort" if hub.terminal_error else "ordered_shutdown",))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="provider release.*unconfirmed"):
            worker.close()

    assert calls.count(("terminal_release", 1)) == 1
    assert calls[-2:] == [("mpi_failure",), ("abort",)]
    assert not _tracked(worker)
    assert instance.state is RegionInstanceState.CLOSE_FAILED
    completion = worker._close_completion
    assert completion is not None and completion._outcome is not None
    assert not completion._outcome.cleanup_complete


def test_mpi_host_acknowledges_only_successfully_processed_releases():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)
    instances = []
    for tx in (1, 2, 3, 4):
        instance = RegionInstance.planned(ctx, shape)
        instance._mpi_provider = True
        ctx.worker._region_instance_registry.track(instance, None)
        instance._bind_delegated_identity(_DELEGATED_SESSION_A, tx, b"L3/L2[1]")
        instance._commit_delegated_allocation(tx)
        instance._state = RegionInstanceState.LIVE
        instances.append(instance)
    calls = []

    def release(*, transaction_id, acknowledged_transaction_id=None, **_route):
        calls.append((transaction_id, acknowledged_transaction_id))
        if len(calls) == 2:
            raise RuntimeError("release reply lost")
        return ProviderReleaseResult(transaction_id, ProviderReleaseStatus.RELEASED)

    ctx.worker._dispatch_delegated_release = release
    instances[0]._close_owned(poison_on_error=False)
    with pytest.raises(RuntimeError, match="reply lost"):
        instances[1]._close_owned(poison_on_error=False)
    instances[2]._close_owned(poison_on_error=False)
    instances[1]._close_owned(poison_on_error=False, retry_cleanup=True)
    instances[3]._close_owned(poison_on_error=False)
    assert calls == [(1, None), (2, 1), (3, 1), (2, 3), (4, 2)]


@pytest.mark.parametrize("status", [ProviderReleaseStatus.CLEANUP_INCOMPLETE, ProviderReleaseStatus.UNKNOWN_RESOURCE])
def test_mailbox_terminal_release_is_reported_after_unmap_retry(region_worker, monkeypatch, status):
    worker, calls, leases = region_worker(fail_mapping_close=True)
    instance = _materialize_default_region(worker)
    failures = (
        (ProviderCleanupFailure(RegionPartKind.COUNTER, RegionOperationKind.RELEASE, RegionCleanupCause.BACKEND_ERROR),)
        if status is ProviderReleaseStatus.CLEANUP_INCOMPLETE
        else ()
    )

    def release(**_route):
        assert all(lease.closed for lease in leases)
        calls.append(("release_attempt",))
        return ProviderReleaseResult(42, status, failures)

    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
    worker._worker.check_control_payloads_retired = lambda: None
    worker._worker.close = lambda: calls.append(("mailbox_shutdown",))
    with pytest.raises(RuntimeError, match="mapping close failed"):
        worker.close()
    assert _tracked(worker) == (instance,)
    assert ("release_attempt",) not in calls

    for lease in leases:
        lease._fail_close = False
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"provider release unconfirmed.*{status.name}"):
            worker.close()
    assert not _tracked(worker) and not instance._provider_release_committed
    assert calls.count(("release_attempt",)) == 1
    assert calls.count(("mailbox_shutdown",)) == 1


def test_provider_release_failure_keeps_diagnostic_until_sweep(region_worker):
    worker, calls, _leases = region_worker(fail_release=True)
    instance = _materialize_default_region(worker)
    with worker._control_reservation("test_region_instance"):
        with pytest.raises(RuntimeError, match="release failed"):
            instance.close()

    assert instance.state is RegionInstanceState.CLOSE_FAILED
    assert _tracked(worker) == (instance,)
    worker._region_instance_registry.cleanup_run(None)
    assert _tracked(worker) == (instance,)
    release_calls = [item for item in calls if item[0] == "release"]
    assert release_calls == [("release", 1, 42)]
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert [item for item in calls if item[0] == "release"] == release_calls


def test_unpublished_close_failed_survives_cleanup_run_until_sweep(region_worker):
    worker, calls, _leases = region_worker(fail_second_import=True, fail_release=True)
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with pytest.raises(RuntimeError, match="second import failed"):
            _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None

    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    worker._region_instance_registry.cleanup_run(resources)
    assert _tracked(worker) == (instance,)
    assert calls.count(("release", 1, 42)) == 1
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert calls.count(("release", 1, 42)) == 1


def _raise_on_part_validation(monkeypatch, failing_part: RegionPartKind, primary: BaseException):
    from simpler import comm_region

    def _validate(_descriptor, _lease, *, part, expected_backend_kind):
        del expected_backend_kind
        if RegionPartKind(part) is failing_part:
            raise primary

    monkeypatch.setattr(comm_region, "_validate_imported_lease", _validate)
    return primary


def test_payload_validation_close_failure_keeps_primary_and_poisons(region_worker, monkeypatch):
    worker, calls, leases = region_worker(fail_mapping_close=True)
    primary = MaterializationError("payload runtime validation failed")
    _raise_on_part_validation(monkeypatch, RegionPartKind.PAYLOAD, primary)
    with pytest.raises(MaterializationError) as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value is primary
    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    assert instance._cleanup_error is not None
    assert "payload mapping close failed" in str(instance._cleanup_error)
    assert not leases[0].closed
    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("mapping_close", "payload"),
    ]
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    with pytest.raises(RuntimeError, match="payload mapping close failed"):
        worker._region_instance_registry.sweep()
    assert _tracked(worker) == (instance,)
    assert ("release", 1, 42) not in calls
    leases[0]._fail_close = False
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert calls.count(("release", 1, 42)) == 1


def test_counter_validation_both_close_failures_keep_primary_and_hold_provider(region_worker, monkeypatch):
    worker, calls, leases = region_worker(fail_mapping_close=True)
    primary = MaterializationError("counter runtime validation failed")
    _raise_on_part_validation(monkeypatch, RegionPartKind.COUNTER, primary)
    with pytest.raises(MaterializationError) as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value is primary
    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    assert instance._cleanup_error is not None
    assert str(instance._cleanup_error) == "payload mapping close failed"
    assert [item for item in calls if item[0] in ("mapping_close", "release")] == [
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
    ]
    assert not leases[0].closed
    assert not leases[1].closed
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    worker._region_instance_registry.cleanup_run(None)
    with pytest.raises(RuntimeError, match="payload mapping close failed"):
        worker._region_instance_registry.sweep()
    assert _tracked(worker) == (instance,)
    assert ("release", 1, 42) not in calls
    for lease in leases:
        lease._fail_close = False
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert calls.count(("release", 1, 42)) == 1
    assert calls.count(("mapping_close", "counter")) == 3
    assert calls.count(("mapping_close", "payload")) == 3


def test_clean_partial_import_rollback_closes_and_does_not_poison(region_worker, monkeypatch):
    worker, calls, leases = region_worker()
    primary = MaterializationError("counter runtime validation failed")
    _raise_on_part_validation(monkeypatch, RegionPartKind.COUNTER, primary)
    with pytest.raises(MaterializationError) as excinfo:
        _materialize_default_region(worker)
    assert excinfo.value is primary
    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert leases[0].closed is True
    assert leases[1].closed is True
    assert [item for item in calls if item[0] in ("mapping_close", "release")] == [
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_partial_import_provider_release_failure_poisons_without_retry(region_worker, monkeypatch):
    worker, calls, _leases = region_worker(fail_release=True)
    primary = MaterializationError("counter runtime validation failed")
    _raise_on_part_validation(monkeypatch, RegionPartKind.COUNTER, primary)
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        with pytest.raises(MaterializationError) as excinfo:
            _materialize_default_region(worker)
        assert excinfo.value is primary
    finally:
        worker._building_run_resources = None
    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    assert calls.count(("release", 1, 42)) == 1
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    worker._region_instance_registry.cleanup_run(resources)
    assert _tracked(worker) == (instance,)
    worker._region_instance_registry.sweep()
    assert _tracked(worker) == ()
    assert calls.count(("release", 1, 42)) == 1


def _install_mapped_base_imports(
    worker,
    calls: list[tuple],
    leases: list[_FakeLease],
    monkeypatch,
    *,
    payload_base: Optional[int] = 0,
    counter_base: Optional[int] = 64,
    fail_close: bool = False,
) -> None:
    def fake_import(
        _worker_id,
        _resource_id,
        descriptor,
        *,
        part=None,
        expected_device_id=None,
        import_owner=None,
        map_counter=False,
    ):
        name = _lease_name(part)
        lease = _FakeLease(
            calls,
            name,
            handle=100 + len(leases),
            fail_close=fail_close,
            mapped_base=payload_base if part is RegionPartKind.PAYLOAD else counter_base,
        )
        calls.append(("import", name, int(descriptor.nbytes), part))
        leases.append(lease)
        return lease

    monkeypatch.setattr(worker, "_import_region_part_lease", fake_import)


def test_counter_mapped_base_aligned_publishes_live(region_worker, monkeypatch):
    worker, calls, leases = region_worker()
    _install_mapped_base_imports(worker, calls, leases, monkeypatch, counter_base=64)
    instance = _materialize_default_region(worker)
    assert instance.state is RegionInstanceState.LIVE
    assert leases[1].mapped_base == 64
    with worker._control_reservation("test_region_instance"):
        instance.close()
    assert instance.state is RegionInstanceState.CLOSED
    worker._require_no_ordered_cleanup_failure("test")


def test_counter_mapped_base_misaligned_is_materialization_error(region_worker, monkeypatch):
    worker, calls, leases = region_worker()
    _install_mapped_base_imports(worker, calls, leases, monkeypatch, counter_base=32)
    with pytest.raises(MaterializationError, match="64-byte aligned") as excinfo:
        _materialize_default_region(worker)
    assert isinstance(excinfo.value, MaterializationError)
    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert leases[0].closed is True
    assert leases[1].closed is True
    assert [item for item in calls if item[0] in ("mapping_close", "release")] == [
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_counter_mapped_base_getter_failure_is_materialization_error(region_worker, monkeypatch):
    from simpler import comm_region

    worker, calls, leases = region_worker()
    _install_mapped_base_imports(worker, calls, leases, monkeypatch, counter_base=None)

    def _boom(_handle: int) -> int:
        raise OSError("mapped base unavailable")

    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_mapped_base", _boom)
    with pytest.raises(MaterializationError, match="unavailable") as excinfo:
        _materialize_default_region(worker)
    assert isinstance(excinfo.value, MaterializationError)
    assert isinstance(excinfo.value.__cause__, OSError)
    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")
    assert leases[0].closed is True
    assert leases[1].closed is True
    assert [item for item in calls if item[0] in ("mapping_close", "release")] == [
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_counter_mapped_base_getter_failure_with_close_diagnostic_poisons(region_worker, monkeypatch):
    from simpler import comm_region

    worker, calls, leases = region_worker()
    _install_mapped_base_imports(worker, calls, leases, monkeypatch, counter_base=None, fail_close=True)

    def _boom(_handle: int) -> int:
        raise OSError("mapped base unavailable")

    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_mapped_base", _boom)
    with pytest.raises(MaterializationError, match="unavailable") as excinfo:
        _materialize_default_region(worker)
    primary = excinfo.value
    tracked = _tracked(worker)
    assert len(tracked) == 1
    instance = tracked[0]
    assert instance._state is RegionInstanceState.CLOSE_FAILED
    assert instance._cleanup_error is not None
    assert str(instance._cleanup_error) == "payload mapping close failed"
    assert primary is not instance._cleanup_error
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    assert ("release", 1, 42) not in calls
    with pytest.raises(RuntimeError, match="payload mapping close failed"):
        worker._region_instance_registry.sweep()
    for lease in leases:
        lease._fail_close = False
    worker._region_instance_registry.sweep()
    assert calls.count(("release", 1, 42)) == 1


def test_data_plane_does_not_consult_registry(region_worker, monkeypatch):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker)
    registry = worker._region_instance_registry

    def boom(*_args, **_kwargs):
        raise AssertionError("data-plane must not consult the region instance registry")

    for name in (
        "track",
        "close",
        "cleanup_run",
        "sweep",
        "record_data_plane_failure",
        "_iter_run",
        "_settle",
        "_retire",
    ):
        monkeypatch.setattr(registry, name, boom)
    monkeypatch.setattr(PayloadPart, "write", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(PayloadPart, "read", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(CounterPart, "counter", lambda *_args, **_kwargs: "counter")

    with worker._control_reservation("test_region_instance"):
        instance.payload_write(0, "src")
        instance.payload_read(0, "dst")
        assert instance.counter(0) == "counter"

    assert not hasattr(RegionInstanceRegistry, "get")
    assert not hasattr(RegionInstanceRegistry, "find")
    assert not hasattr(RegionInstanceRegistry, "__getitem__")


def test_live_region_instance_access_requires_control_context(region_worker):
    worker, calls, _leases = region_worker()
    instance = _materialize_default_region(worker)

    with pytest.raises(RuntimeError, match="active orchestration/control context"):
        instance.payload_write(0, "src")
    with pytest.raises(RuntimeError, match="active orchestration/control context"):
        instance.counter(0)
    with pytest.raises(RuntimeError, match="active orchestration/control context"):
        instance.close()

    with worker._control_reservation("test_region_instance"):
        instance.close()

    assert calls == [
        ("allocate", 64, 128),
        ("import", "payload", 64, RegionPartKind.PAYLOAD),
        ("import", "counter", 128, RegionPartKind.COUNTER),
        ("mapping_close", "payload"),
        ("mapping_close", "counter"),
        ("release", 1, 42),
    ]


def test_local_view_returns_completed_materialization_only(region_worker):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker)
    assert instance.provider_resource_id == 42
    payload = instance.local_view(RegionPartKind.PAYLOAD)
    counter = instance.local_view(RegionPartKind.COUNTER)
    assert payload is instance._payload_local_view
    assert counter is instance._counter_local_view
    assert payload is not None and counter is not None
    instance._state = RegionInstanceState.CLOSED
    assert instance.local_view(RegionPartKind.PAYLOAD) is None
    assert instance.local_view(RegionPartKind.COUNTER) is None


def test_live_resource_inventory_reports_registry_instance_count(region_worker):
    worker, _calls, _leases = region_worker()
    assert "region instance" not in worker._describe_live_resources()
    _materialize_default_region(worker)
    assert "1 region instance(s)" in worker._describe_live_resources()


def test_record_data_plane_failure_matches_single_region(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    error = RuntimeError("issued local operation failed")
    worker._region_instance_registry.record_data_plane_failure(resources, instance.provider_resource_id, error)
    assert instance.data_plane_error is error
    assert instance._close_attempted is False
    assert instance.state is RegionInstanceState.LIVE
    assert [item for item in calls if item[0] == "release"] == []


def test_record_data_plane_failure_matches_only_target_among_multiple(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        first = _materialize_default_region(worker)
        second = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    second._provider_resource_id = 43
    error = RuntimeError("issued local operation failed")
    worker._region_instance_registry.record_data_plane_failure(resources, first.provider_resource_id, error)
    assert first.data_plane_error is error
    assert second.data_plane_error is None
    assert first._close_attempted is False
    assert second._close_attempted is False
    assert [item for item in calls if item[0] == "release"] == []


def test_record_data_plane_failure_unknown_resource_is_routing_error(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    with pytest.raises(MaterializationError, match="no region instance for resource 99"):
        worker._region_instance_registry.record_data_plane_failure(resources, 99, RuntimeError("unused"))
    assert instance.data_plane_error is None
    assert instance._close_attempted is False


def test_record_data_plane_failure_duplicate_match_is_invariant_error(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        first = _materialize_default_region(worker)
        second = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    second._provider_resource_id = first.provider_resource_id
    with pytest.raises(MaterializationError, match="duplicate region instances for resource 42"):
        worker._region_instance_registry.record_data_plane_failure(
            resources, first.provider_resource_id, RuntimeError("unused")
        )
    assert first.data_plane_error is None
    assert second.data_plane_error is None


def _endpoint_error(resource_id: int) -> RuntimeError:
    return RuntimeError(
        f"L3-L2 endpoint error op=payload_write kind=5 region={int(resource_id)} msg=issued local operation failed"
    )


def test_endpoint_unknown_resource_poisons_worker(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(99), resources) is True
    assert instance.data_plane_error is None
    assert instance._close_attempted is False
    assert [item for item in calls if item[0] == "release"] == []
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


def test_draining_provider_without_device_record_fences_admission_only(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    poison = worker._poison_worker_chip_region_from_endpoint_error
    error = RuntimeError("device error 507018")
    assert not poison(error, resources)
    worker._poison_run_endpoint(error, resources, True, 1)
    assert instance.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    worker._region_instance_registry.cleanup_run(resources)
    assert len([item for item in calls if item[0] == "release"]) == 1


def test_endpoint_duplicate_match_poisons_worker(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        first = _materialize_default_region(worker)
        second = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    second._provider_resource_id = first.provider_resource_id
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(first.provider_resource_id), resources)
    assert first.data_plane_error is None
    assert second.data_plane_error is None
    assert [item for item in calls if item[0] == "release"] == []
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def _queue_endpoint_error(session: bytes, transaction_id: int) -> RuntimeError:
    bits = int.from_bytes(bytes(session), "little")
    return RuntimeError(
        f"SPSC queue endpoint error [session=0x{bits:016x} transaction={transaction_id}] "
        "op=init kind=6 msg=issued local operation failed"
    )


def test_allocation_identity_returns_bound_session_and_transaction(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = instance._allocation_identity
    assert isinstance(session, bytes)
    assert len(session) == 8
    assert type(transaction_id) is int
    assert transaction_id >= 1
    instance._delegated_session_instance_id = None
    with pytest.raises(MaterializationError, match="incomplete"):
        _ = instance._allocation_identity


def test_record_data_plane_failure_by_allocation_identity_matches_single_region(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = instance._allocation_identity
    error = RuntimeError("issued local operation failed")
    worker._region_instance_registry.record_data_plane_failure_by_allocation_identity(
        resources, session, transaction_id, error
    )
    assert instance.data_plane_error is error
    assert instance._close_attempted is False
    assert instance.state is RegionInstanceState.LIVE
    assert [item for item in calls if item[0] == "release"] == []
    later = RuntimeError("second failure")
    worker._region_instance_registry.record_data_plane_failure_by_allocation_identity(
        resources, session, transaction_id, later
    )
    assert instance.data_plane_error is error


def test_record_data_plane_failure_by_allocation_identity_unknown_is_routing_error(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    other = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = instance._allocation_identity
    with pytest.raises(MaterializationError, match="no region instance for allocation identity"):
        worker._region_instance_registry.record_data_plane_failure_by_allocation_identity(
            other, session, transaction_id, RuntimeError("unused")
        )
    with pytest.raises(MaterializationError, match="no region instance for allocation identity"):
        worker._region_instance_registry.record_data_plane_failure_by_allocation_identity(
            resources, b"\x00" * 8, 99, RuntimeError("unused")
        )
    assert instance.data_plane_error is None
    assert instance._close_attempted is False


def test_record_data_plane_failure_by_allocation_identity_duplicate_match_is_invariant_error(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        first = _materialize_default_region(worker)
        second = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = first._allocation_identity
    second._delegated_session_instance_id = first._delegated_session_instance_id
    second._delegated_transaction_id = first._delegated_transaction_id
    with pytest.raises(MaterializationError, match="duplicate region instances for allocation identity"):
        worker._region_instance_registry.record_data_plane_failure_by_allocation_identity(
            resources, session, transaction_id, RuntimeError("unused")
        )
    assert first.data_plane_error is None
    assert second.data_plane_error is None


@pytest.mark.parametrize("bounded", [False, True])
def test_queue_endpoint_error_correlates_unique_allocation_identity(region_worker, bounded):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = instance._allocation_identity
    if bounded:
        instance._delegated_transaction_id = (1 << 64) - 1
        message = (
            f"SPSC queue endpoint error [session=0x{int.from_bytes(session, 'little'):016x} "
            f"transaction={instance._delegated_transaction_id}] op=output.try_reserve kind=2 msg=failed"
        )
        error = RuntimeError(message[:95].rsplit(" ", 1)[0])
    else:
        error = _queue_endpoint_error(session, transaction_id)
    assert worker._poison_spsc_queue_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is error
    assert instance._close_attempted is False
    assert [item for item in calls if item[0] == "release"] == []
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_queue_endpoint_error_unknown_identity_fail_closed(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    error = _queue_endpoint_error(b"\xff" * 8, 1)
    assert worker._poison_spsc_queue_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


@pytest.mark.parametrize("suffix", ["region", "misplaced", "nested"])
def test_queue_endpoint_error_malformed_does_not_modify_instance_or_fall_back(region_worker, suffix):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, transaction_id = instance._allocation_identity
    marker = "SPSC queue endpoint error op=init kind=2"
    if suffix == "misplaced":
        error = RuntimeError(
            f"{marker} session=0x{int.from_bytes(session, 'little'):016x} transaction={transaction_id} msg=failed"
        )
    elif suffix == "nested":
        error = RuntimeError(f"{marker} msg=invalid queue binding {_queue_endpoint_error(session, transaction_id)}")
    else:
        error = RuntimeError(
            f"{marker} msg=invalid queue binding "
            f"L3-L2 endpoint error op=payload_write kind=5 region={int(instance.provider_resource_id)} "
            "msg=issued local operation failed"
        )
    assert worker._poison_spsc_queue_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_queue_endpoint_error_zero_transaction_does_not_modify_instance(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    session, _transaction_id = instance._allocation_identity
    error = _queue_endpoint_error(session, 0)
    assert worker._poison_spsc_queue_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_legacy_region_parser_still_handles_independent_region_marker(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    error = _endpoint_error(instance.provider_resource_id)
    assert worker._poison_spsc_queue_from_endpoint_error(error, resources) is False
    assert worker._poison_worker_chip_region_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is error


def test_data_plane_poison_still_completes_registry_cleanup_and_release(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    error = _endpoint_error(instance.provider_resource_id)
    assert worker._poison_worker_chip_region_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is error
    assert instance._close_attempted is False
    assert instance.state is RegionInstanceState.LIVE
    worker._region_instance_registry.cleanup_run(resources)
    assert instance.state is RegionInstanceState.CLOSED
    assert calls.count(("release", 1, 42)) == 1
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


def test_shape_validation_rejects_foreign_registry_context():
    owner = _accepted_context(_l3(device_ids=[0, 1]))
    foreign_worker = _l3(device_ids=[0, 1])

    with pytest.raises(MaterializationRefusal) as excinfo:
        validate_single_owner_region_shape(dataclasses.replace(owner, worker=foreign_worker))

    assert excinfo.value.reason is RefusalReason.REGISTRY_MISMATCH


def test_shape_validation_does_not_translate_worker_readiness_errors():
    ctx = _accepted_context()
    ctx.worker._worker = None

    shape = validate_single_owner_region_shape(ctx)
    assert shape.provider.path == "L3/L2[1]"
    assert shape.first_hop_child_id == 1


def test_shape_validation_rejects_stale_registry_epoch():
    ctx = _accepted_context(_l3(device_ids=[0, 1]))
    ctx.worker._invalidate_endpoint_registry()

    with pytest.raises(MaterializationRefusal) as excinfo:
        validate_single_owner_region_shape(ctx)

    assert excinfo.value.reason is RefusalReason.REGISTRY_MISMATCH


def test_projection_copies_admitted_part_backing_and_layout_bytes():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)
    spec = project_region_allocation_spec(ctx.plan, ctx.layout)

    assert shape.worker_id == 1
    assert spec.payload.planned_backing_kind is ctx.plan.payload.backend_kind
    assert spec.counter.planned_backing_kind is ctx.plan.counter.backend_kind
    assert spec.payload.logical_bytes == ctx.layout.payload_bytes
    assert spec.counter.logical_bytes == ctx.layout.counter_bytes
    assert spec.payload.planned_backing_kind is ce.BackendKind.VMM_SHAREABLE
    assert spec.counter.planned_backing_kind is ce.BackendKind.VMM_SHAREABLE
    assert not hasattr(spec, "provider")
    assert not hasattr(spec.payload, "device_id")
    assert not hasattr(spec.payload, "worker_id")


def test_projection_copies_plan_backing_without_selecting_capability():
    ctx = _accepted_context()
    posix_plan = dataclasses.replace(
        ctx.plan,
        payload=dataclasses.replace(ctx.plan.payload, backend_kind=ce.BackendKind.POSIX_SHM),
        counter=dataclasses.replace(ctx.plan.counter, backend_kind=ce.BackendKind.POSIX_SHM),
    )

    spec = project_region_allocation_spec(posix_plan, ctx.layout)

    assert spec.payload.planned_backing_kind is ce.BackendKind.POSIX_SHM
    assert spec.counter.planned_backing_kind is ce.BackendKind.POSIX_SHM


def test_projection_refuses_zero_layout_before_store_invocation():
    ctx = _accepted_context()
    zero_layout = ce.RegionLayoutSpec(payload_bytes=0, counter_bytes=128)

    with pytest.raises(ValueError, match="logical_bytes must be positive"):
        project_region_allocation_spec(ctx.plan, zero_layout)


def test_projection_requires_a_real_backend_plan():
    ctx = _accepted_context()
    unsupported = ce.UnsupportedRegionPlan(
        reason=ce.BackendUnsupportedReason.NO_DEFAULT_PROVIDER,
        message="no default SingleOwner provider is available",
    )

    with pytest.raises(TypeError, match="requires a BackendPlan"):
        project_region_allocation_spec(unsupported, ctx.layout)
    with pytest.raises(TypeError, match="requires a RegionLayoutSpec"):
        project_region_allocation_spec(ctx.plan, object())


def test_compatibility_create_projects_admitted_w2_plan_not_byte_counts(monkeypatch):
    worker = _l3(device_ids=[8, 9])
    spec = worker._project_admitted_worker_chip_region_spec(1, 64, 128)

    assert spec.payload.planned_backing_kind is ce.BackendKind.VMM_SHAREABLE
    assert spec.counter.planned_backing_kind is ce.BackendKind.VMM_SHAREABLE
    assert spec.payload.logical_bytes == 64
    assert spec.counter.logical_bytes == 128


def test_compatibility_create_does_not_allocate_when_admission_refuses(monkeypatch):
    worker = _l3(device_ids=[8, 9])
    calls: list[str] = []
    monkeypatch.setattr(worker, "_consume_worker_host_mapped_cleanup_error", lambda _api: None)

    def refuse(_ctx):
        calls.append("admit")
        raise MaterializationRefusal(RefusalReason.UNSUPPORTED_BACKEND_KIND, "refused")

    def payload(*_args, **_kwargs):
        calls.append("allocate")
        raise AssertionError("unadmitted plans must not reach delegated dispatch")

    monkeypatch.setattr("simpler.comm_region.validate_single_owner_region_shape", refuse)
    worker._worker = type("Native", (), {"control_payload": staticmethod(payload)})()

    with pytest.raises(MaterializationRefusal) as excinfo:
        worker._create_worker_chip_region(1, 64, 128)

    assert excinfo.value.reason is RefusalReason.UNSUPPORTED_BACKEND_KIND
    assert calls == ["admit"]


def test_compatibility_create_uses_projection_result_not_a_fabricated_spec(monkeypatch):
    worker = _l3(device_ids=[8, 9])
    worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": [8, 9]}
    monkeypatch.setattr(worker, "_consume_worker_host_mapped_cleanup_error", lambda _api: None)
    monkeypatch.setattr(
        worker,
        "_import_region_part_lease",
        lambda _worker_id, _resource_id, _desc, *, part=None, **_options: _FakeLease(
            [],
            "payload" if part is RegionPartKind.PAYLOAD else "counter",
            1,
            mapped_base=0 if part is RegionPartKind.PAYLOAD else 64,
        ),
    )
    captured: dict[str, Any] = {}

    def payload(_worker_type, worker_id, sub_cmd, staged, _timeout):
        from simpler.comm_provider_control import (
            DelegatedAllocateReply,
            DelegatedAllocateReplyTag,
            DelegatedRegionOperation,
            encode_reply,
            parse_request,
            publish_reply,
        )
        from simpler.worker import _CTRL_DELEGATED_REGION

        assert int(sub_cmd) == _CTRL_DELEGATED_REGION
        buf = bytearray(staged)
        envelope = parse_request(buf)
        request = envelope.decode_terminal()
        captured["worker_id"] = int(worker_id)
        captured["request"] = request
        captured["plan"] = worker._get_endpoint_registry()
        if envelope.operation is DelegatedRegionOperation.DELEGATED_ALLOCATE:
            result, payload_view, counter_view = _committed_success(
                request.spec, resource_id=1, owner_nonce=_aicpu_owner_nonce(worker, 1)
            )
            committed = encode_reply(
                DelegatedAllocateReply(
                    tag=DelegatedAllocateReplyTag.ALLOCATED,
                    session_instance_id=envelope.session_instance_id,
                    transaction_id=envelope.transaction_id,
                    result=result,
                    payload_view=payload_view,
                    counter_view=counter_view,
                )
            )
            publish_reply(memoryview(buf), committed)
        return bytes(buf)

    worker._worker = type("Native", (), {"control_payload": staticmethod(payload)})()
    region = worker._create_worker_chip_region(1, 64, 128)
    request = captured["request"]
    assert int(captured["worker_id"]) == 1
    assert request.payload_logical_bytes == 64
    assert request.counter_logical_bytes == 128
    assert request.payload_backend_kind is ce.BackendKind.VMM_SHAREABLE
    assert request.counter_backend_kind is ce.BackendKind.VMM_SHAREABLE
    registry = worker._get_endpoint_registry()
    plan = region._instance.plan
    provider = registry.record_for(plan.topology_plan.provider_endpoint)
    consumer = next(registry.record_for(member) for member in plan.ordered_members if member != provider.identity)
    assert provider.path == "L3/L2[1]"
    assert provider.deployment is ce.DEVICE_AICPU
    assert consumer.path == "L3"
    assert consumer.deployment is ce.HOST_CPU


class _StoreControlMailbox:
    def __init__(
        self,
        store,
        *,
        fail_before_allocate: Optional[BaseException] = None,
        fail_after_allocate: Optional[BaseException] = None,
        reply_mode: str = "handler",
    ) -> None:
        from simpler.comm_provider_control import ProviderTransactionTable

        self.store = store
        self.table = ProviderTransactionTable()
        self.allocate_calls = 0
        self.release_calls = 0
        self.released_ids: list[int] = []
        self._fail_before_allocate = fail_before_allocate
        self._fail_after_allocate = fail_after_allocate
        self._reply_mode = reply_mode

    def control_payload(self, _worker_type, worker_id, sub_cmd, payload, _timeout):
        from simpler.comm_provider_control import (
            DelegatedRegionOperation,
            handle_terminal_delegated_region,
            parse_reply,
            parse_request,
        )
        from simpler.worker import _CTRL_DELEGATED_REGION

        del worker_id
        assert int(sub_cmd) == _CTRL_DELEGATED_REGION
        staged = bytearray(payload)
        envelope = parse_request(staged)
        if envelope.operation is DelegatedRegionOperation.DELEGATED_ALLOCATE:
            self.allocate_calls += 1
            if self._fail_before_allocate is not None:
                raise self._fail_before_allocate
            if self._reply_mode == "empty":
                return bytes(len(staged))
            if self._reply_mode == "malformed":
                staged[:] = b"\x00" * len(staged)
                staged[12:16] = (1).to_bytes(4, "little")
                return bytes(staged)
            handle_terminal_delegated_region(memoryview(staged), self.table, self.store)
            if self._fail_after_allocate is not None:
                raise self._fail_after_allocate
            return bytes(staged)
        self.release_calls += 1
        handle_terminal_delegated_region(memoryview(staged), self.table, self.store)
        outcome = parse_reply(staged).decode_outcome()
        resource_id = getattr(getattr(outcome, "result", None), "provider_resource_id", 0)
        self.released_ids.append(int(resource_id or 0))
        return bytes(staged)


def _provider_store(worker: Worker, factory, *, worker_id: int = 1):
    from simpler.buffer import LocalEndpointBufferIdentityAllocator
    from simpler.comm_provider import ProviderRegionStore

    from tests.ut.py.test_worker.test_comm_provider import _sim_context

    return ProviderRegionStore(
        _sim_context(),
        LocalEndpointBufferIdentityAllocator(_aicpu_owner_nonce(worker, worker_id)),
        _shell_factory=factory,
    )


def _live_control_worker(mailbox, monkeypatch, device_ids=(8, 9), worker=None):
    worker = worker or _l3(device_ids=device_ids)
    worker._config = {**worker._config, "platform": "a2a3sim", "device_ids": list(device_ids)}
    worker._worker = mailbox
    monkeypatch.setattr(worker, "_consume_worker_host_mapped_cleanup_error", lambda _api: None)
    return worker


def _assert_poisoned(worker, *, cause: Optional[BaseException] = None) -> RuntimeError:
    with pytest.raises(RuntimeError, match="no further work is admitted") as poison_info:
        worker._require_no_delegated_session_fatal("test")
    if cause is not None:
        chain: list[BaseException] = []
        current: Optional[BaseException] = poison_info.value
        while current is not None and current not in chain:
            chain.append(current)
            current = current.__cause__
        assert any(item is cause or item == cause for item in chain)
    return poison_info.value


def test_handler_commit_then_mailbox_error_releases_once_and_poisons(monkeypatch):
    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    factory = FakeShellFactory()
    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, factory)
    mailbox = _StoreControlMailbox(store, fail_after_allocate=RuntimeError("mailbox down after commit"))
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)
    with pytest.raises(RuntimeError, match="mailbox down after commit") as exc_info:
        _materialize_default_region(worker)
    assert _tracked(worker) == ()
    assert mailbox.release_calls == 0
    assert factory.payloads[0].release_count == 0
    assert factory.counters[0].release_count == 0
    _assert_poisoned(worker, cause=exc_info.value)
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


def test_dispatch_empty_reply_does_not_release_and_poisons(monkeypatch):
    from simpler.comm_provider import RegionControlError

    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, FakeShellFactory())
    mailbox = _StoreControlMailbox(store, reply_mode="empty")
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)
    with pytest.raises(RegionControlError):
        _materialize_default_region(worker)
    assert _tracked(worker) == ()
    assert mailbox.release_calls == 0
    _assert_poisoned(worker)
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


def test_dispatch_malformed_reply_does_not_release_and_poisons(monkeypatch):
    from simpler.comm_provider import RegionControlError

    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, FakeShellFactory())
    mailbox = _StoreControlMailbox(store, reply_mode="malformed")
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)
    with pytest.raises(RegionControlError):
        _materialize_default_region(worker)
    assert _tracked(worker) == ()
    assert mailbox.release_calls == 0
    _assert_poisoned(worker)
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


def test_request_encode_failure_does_not_dispatch_or_poison(monkeypatch):
    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, FakeShellFactory())
    mailbox = _StoreControlMailbox(store)
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("encode failed")

    monkeypatch.setattr("simpler.comm_region.encode_request", _boom)
    with pytest.raises(RuntimeError, match="encode failed"):
        _materialize_default_region(worker)
    assert mailbox.allocate_calls == 0
    assert mailbox.release_calls == 0
    assert _tracked(worker) == ()
    worker._require_no_ordered_cleanup_failure("test")


def test_mailbox_error_before_handler_poisons_and_keeps_transport_type(monkeypatch):
    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, FakeShellFactory())
    mailbox = _StoreControlMailbox(store, fail_before_allocate=RuntimeError("mailbox down before handler"))
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)
    with pytest.raises(RuntimeError, match="mailbox down before handler") as exc_info:
        _materialize_default_region(worker)
    assert mailbox.allocate_calls == 1
    assert mailbox.release_calls == 0
    assert _tracked(worker) == ()
    _assert_poisoned(worker, cause=exc_info.value)
    with pytest.raises(RuntimeError, match="no further work is admitted") as admission_info:
        _materialize_default_region(worker)
    assert admission_info.value.__cause__ is worker._delegated_session_fatal


def test_store_lifecycle_allocate_is_terminal_ambiguity(monkeypatch):
    from simpler.comm_provider import RegionControlError, RegionControlErrorKind

    from tests.ut.py.test_worker.test_comm_provider import FakeShellFactory

    factory = FakeShellFactory()
    worker = _l3(device_ids=[8, 9])
    store = _provider_store(worker, factory)
    store.sweep()
    mailbox = _StoreControlMailbox(store)
    worker = _live_control_worker(mailbox, monkeypatch, worker=worker)
    with pytest.raises(RegionControlError) as exc_info:
        _materialize_default_region(worker)
    assert exc_info.value.kind is RegionControlErrorKind.STORE_LIFECYCLE
    assert mailbox.release_calls == 0
    assert factory.world.calls == []
    assert _tracked(worker) == ()
    _assert_poisoned(worker)
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        _materialize_default_region(worker)


_DELEGATED_SESSION_A = b"\x10\x11\x12\x13\x14\x15\x16\x17"
_DELEGATED_SESSION_B = b"\x20\x21\x22\x23\x24\x25\x26\x27"


def _endpoint_session(session: bytes = _DELEGATED_SESSION_A, epoch: int = 3) -> SimpleNamespace:
    return SimpleNamespace(session_instance_id=session, registry_epoch=epoch)


class _RecordingLease:
    def __init__(self, name: str, calls: list[str], fail: Optional[BaseException] = None) -> None:
        self.name = name
        self.calls = calls
        self.fail = fail
        self.handle = 1
        self.mapped_base = 0 if name == "payload" else 64

    def close(self) -> None:
        self.calls.append(self.name)
        if self.fail is not None:
            raise self.fail


def _recording_attachment(ctx: MaterializationContext, name: str, lease: _RecordingLease) -> _RegionPartAttachment:
    nonce = _owner_nonce_for(ctx.registry, validate_single_owner_region_shape(ctx).provider)
    buffer_id = 1 if name == "payload" else 2
    nbytes = 64 if name == "payload" else 128
    return _RegionPartAttachment(
        RegionPartKind.PAYLOAD if name == "payload" else RegionPartKind.COUNTER,
        _posix_descriptor(owner_nonce=nonce, buffer_id=buffer_id, nbytes=nbytes, token=f"rec_{name}"),
        lease,
    )


def test_delegated_allocate_dispatch_is_serialized_and_burns_ids():
    registry = RegionInstanceRegistry()
    endpoints = _endpoint_session()
    holding = threading.Event()
    second_entered = threading.Event()
    order: list[tuple[str, int]] = []

    def first() -> None:
        with registry._delegated_allocate_dispatch(registry=endpoints, expected_registry_epoch=3) as ident:
            order.append(("first", ident[1]))
            holding.set()
            assert not second_entered.wait(timeout=0.2)
        order.append(("first_done", ident[1]))

    def second() -> None:
        holding.wait(timeout=2)
        with registry._delegated_allocate_dispatch(registry=endpoints, expected_registry_epoch=3) as ident:
            second_entered.set()
            order.append(("second", ident[1]))

    t1 = threading.Thread(target=first)
    t2 = threading.Thread(target=second)
    t1.start()
    t2.start()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert order == [("first", 1), ("first_done", 1), ("second", 2)]
    assert registry._next_delegated_transaction_id == 3
    assert registry._delegated_session_instance_id == _DELEGATED_SESSION_A


def test_delegated_allocate_dispatch_burns_id_when_encode_or_dispatch_fails():
    registry = RegionInstanceRegistry()
    endpoints = _endpoint_session()
    with pytest.raises(RuntimeError, match="encode failed"):
        with registry._delegated_allocate_dispatch(registry=endpoints, expected_registry_epoch=3) as ident:
            assert ident == (_DELEGATED_SESSION_A, 1)
            raise RuntimeError("encode failed")
    with registry._delegated_allocate_dispatch(registry=endpoints, expected_registry_epoch=3) as ident:
        assert ident == (_DELEGATED_SESSION_A, 2)


def test_delegated_allocate_dispatch_rejects_session_and_epoch_mismatch_before_side_effect():
    registry = RegionInstanceRegistry()
    with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3) as ident:
        assert ident[1] == 1
    with pytest.raises(MaterializationRefusal) as session_exc:
        with registry._delegated_allocate_dispatch(
            registry=_endpoint_session(_DELEGATED_SESSION_B), expected_registry_epoch=3
        ):
            raise AssertionError("mismatch must fail before yield")
    assert session_exc.value.reason is RefusalReason.REGISTRY_MISMATCH
    with pytest.raises(MaterializationRefusal) as epoch_exc:
        with registry._delegated_allocate_dispatch(registry=_endpoint_session(epoch=4), expected_registry_epoch=3):
            raise AssertionError("epoch mismatch must fail before yield")
    assert epoch_exc.value.reason is RefusalReason.REGISTRY_MISMATCH
    with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3) as ident:
        assert ident[1] == 2


def test_delegated_allocate_dispatch_closes_admission_at_uint64_limit():
    registry = RegionInstanceRegistry()
    registry._next_delegated_transaction_id = (1 << 64) - 1
    with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3) as ident:
        assert ident[1] == (1 << 64) - 1
    with pytest.raises(MaterializationError, match="exhausted"):
        with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3):
            raise AssertionError("must not wrap")
    registry._next_delegated_transaction_id = 0
    registry._delegated_admission_closed = False
    with pytest.raises(MaterializationError, match="0 is illegal"):
        with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3):
            raise AssertionError("must not recycle 0")


def test_clean_retirement_keeps_allocator_and_has_no_lookup_api():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)
    instance = RegionInstance.planned(ctx, shape)
    registry = ctx.worker._region_instance_registry
    with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3) as ident:
        assert ident[1] == 1
    registry.track(instance, None)
    registry._retire(id(instance))
    assert id(instance) not in registry._instances
    with registry._delegated_allocate_dispatch(registry=_endpoint_session(), expected_registry_epoch=3) as ident:
        assert ident[1] == 2
    assert not hasattr(RegionInstanceRegistry, "get")
    assert not hasattr(RegionInstanceRegistry, "find")
    assert not hasattr(RegionInstanceRegistry, "__getitem__")


def test_delegated_identity_requires_track_and_skips_uncertainty_release():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)
    instance = RegionInstance.planned(ctx, shape)
    releases: list[tuple[bytes, int, bytes]] = []

    def _dispatch(*, session_instance_id, transaction_id, provider_path):
        releases.append((session_instance_id, transaction_id, provider_path))
        return ProviderReleaseResult(provider_resource_id=11, status=ProviderReleaseStatus.RELEASED)

    ctx.worker._dispatch_delegated_release = _dispatch
    with pytest.raises(MaterializationError, match="tracked"):
        instance._bind_delegated_identity(_DELEGATED_SESSION_A, 1, b"L3/L2[1]")
    ctx.worker._region_instance_registry.track(instance, None)
    instance._bind_delegated_identity(_DELEGATED_SESSION_A, 1, b"L3/L2[1]")
    instance._state = RegionInstanceState.LIVE
    mapping_calls: list[str] = []
    instance._payload_attachment = _recording_attachment(ctx, "payload", _RecordingLease("payload", mapping_calls))
    instance._counter_attachment = _recording_attachment(ctx, "counter", _RecordingLease("counter", mapping_calls))
    instance._close_owned(poison_on_error=False)
    assert releases == []
    assert mapping_calls == ["payload", "counter"]
    assert instance._delegated_release_edge is False
    assert instance._provider_resource_id == 0


def test_committed_allocated_installs_release_edge_and_close_sends_once():
    ctx = _accepted_context()
    shape = validate_single_owner_region_shape(ctx)
    instance = RegionInstance.planned(ctx, shape)
    ctx.worker._region_instance_registry.track(instance, None)
    instance._bind_delegated_identity(_DELEGATED_SESSION_A, 4, b"L3/L2[1]")
    instance._commit_delegated_allocation(11)
    assert instance.provider_resource_id == 11
    assert instance._delegated_allocation_committed is True
    assert instance._delegated_release_edge is True
    releases: list[dict[str, object]] = []

    def _dispatch(**kwargs):
        releases.append(kwargs)
        return ProviderReleaseResult(provider_resource_id=11, status=ProviderReleaseStatus.RELEASED)

    ctx.worker._dispatch_delegated_release = _dispatch
    mapping_calls: list[str] = []
    payload_error = RuntimeError("payload mapping close failed")
    instance._state = RegionInstanceState.LIVE
    payload_lease = _RecordingLease("payload", mapping_calls, fail=payload_error)
    instance._payload_attachment = _recording_attachment(ctx, "payload", payload_lease)
    instance._counter_attachment = _recording_attachment(ctx, "counter", _RecordingLease("counter", mapping_calls))
    with pytest.raises(RuntimeError, match="payload mapping close failed"):
        instance._close_owned(poison_on_error=False)
    assert mapping_calls == ["payload", "counter"]
    assert not releases
    with pytest.raises(RuntimeError, match="payload mapping close failed"):
        instance._close_owned(poison_on_error=False)
    payload_lease.fail = None
    ctx.worker._region_instance_registry.sweep()
    assert mapping_calls == ["payload", "counter", "payload"]
    assert releases == [
        {
            "session_instance_id": _DELEGATED_SESSION_A,
            "transaction_id": 4,
            "provider_path": b"L3/L2[1]",
        }
    ]
    instance._close_owned(poison_on_error=False)
    assert len(releases) == 1


def test_delegated_shape_accepts_l3_and_l4():
    l3_ctx = _accepted_context()
    l3_shape = validate_single_owner_region_shape(l3_ctx)
    assert isinstance(l3_shape, DelegatedSingleOwnerRegionShape)
    assert l3_shape.consumer.path == "L3"
    assert l3_shape.provider.path == "L3/L2[1]"
    assert l3_shape.initiator_path == b"L3"
    assert l3_shape.provider_path == b"L3/L2[1]"
    assert l3_shape.first_hop_child_id == 1
    assert l3_shape.provider_device_id == 9

    l4_worker = _l4_with_local_l3(device_ids=[4])
    l4_ctx = _context(
        l4_worker,
        [ce.at("L4", ce.HOST_CPU), ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)),
    )
    l4_shape = validate_single_owner_region_shape(l4_ctx)
    assert l4_shape.consumer.path == "L4"
    assert l4_shape.provider.path == "L4/L3[0]/L2[0]"
    assert l4_shape.first_hop_child_id == 0
    assert l4_shape.provider_device_id == 4


def test_l4_onboard_import_uses_provider_device_id_not_local_device_list(monkeypatch):
    from simpler import worker as worker_mod

    worker = _l4_with_local_l3(device_ids=[4])
    worker._config = {**worker._config, "platform": "a2a3", "device_ids": []}
    imported: list[tuple[int, int, int, bool, bool]] = []
    monkeypatch.setattr(worker_mod, "_region_vmm_granularity", lambda _device_id: 64)
    monkeypatch.setattr(
        worker_mod,
        "_worker_host_mapped_region_import_onboard",
        lambda device_id, handle, mapping_bytes, owner, map_counters, copy_counter: imported.append(
            (device_id, handle, mapping_bytes, map_counters, copy_counter)
        )
        or 21,
    )
    body = (
        (4).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + (21).to_bytes(8, "little")
        + (64).to_bytes(8, "little")
    )
    descriptor = BufferDescriptor(
        CanonicalIdentity(b"\x11\x22\x33\x44\x55\x66\x77\x88", 1, 1),
        AddressSpace.DEVICE,
        AccessMode.READWRITE,
        BackendKind.VMM_SHAREABLE,
        8,
        body,
    )
    with pytest.raises(RuntimeError, match="outside this worker's device namespace"):
        worker._import_provider_part(descriptor, part=RegionPartKind.PAYLOAD, worker_id=0)
    handle = worker._import_region_part_lease(0, 11, descriptor, part=RegionPartKind.PAYLOAD, expected_device_id=4)
    assert handle == 21
    assert imported == [(4, 21, 64, False, False)]


def test_delegated_shape_refuses_aicore_without_dispatch():
    worker = _l3(device_ids=[0])
    ctx = _context(
        worker,
        [ce.at("L3", ce.HOST_CPU), ce.at("L3/L2[0]", ce.DEVICE_AICORE)],
        ce.SingleOwner(provider=ce.at("L3/L2[0]", ce.DEVICE_AICORE)),
    )
    worker._dispatch_delegated_allocate = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("no wire"))
    with pytest.raises(MaterializationRefusal) as excinfo:
        validate_single_owner_region_shape(ctx)
    assert excinfo.value.reason is RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT
    with pytest.raises(MaterializationRefusal) as core:
        materialize_region_instance(ctx)
    assert core.value.reason is RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT


def _posix_allocated_reply(
    session: bytes,
    transaction_id: int,
    *,
    payload_bytes: int,
    counter_bytes: int,
    owner_nonce: bytes,
    payload_token: str = "pto_payload_a",
    counter_token: str = "pto_counter_a",
):
    from simpler.comm_provider import (
        RegionAllocationResult,
        RegionExportDescriptor,
        RegionPartKind,
        RegionPartLocalView,
    )
    from simpler.comm_provider_control import DelegatedAllocateReply, DelegatedAllocateReplyTag, encode_reply

    result = RegionAllocationResult(
        provider_resource_id=11,
        export_descriptor=RegionExportDescriptor(
            payload=_posix_descriptor(
                owner_nonce=owner_nonce,
                buffer_id=1,
                nbytes=payload_bytes,
                token=payload_token,
            ),
            counter=_posix_descriptor(
                owner_nonce=owner_nonce,
                buffer_id=2,
                nbytes=counter_bytes,
                token=counter_token,
            ),
        ),
    )
    payload = RegionPartLocalView(part=RegionPartKind.PAYLOAD, local_base=0x1000, logical_bytes=payload_bytes)
    counter = RegionPartLocalView(part=RegionPartKind.COUNTER, local_base=0x2000, logical_bytes=counter_bytes)
    return encode_reply(
        DelegatedAllocateReply(
            tag=DelegatedAllocateReplyTag.ALLOCATED,
            session_instance_id=session,
            transaction_id=transaction_id,
            result=result,
            payload_view=payload,
            counter_view=counter,
        )
    )


class _TestDelegatedImportFailure(BaseException):
    pass


def _posix_inconsistent_allocated_reply(
    session: bytes, transaction_id: int, *, payload_bytes: int, counter_bytes: int, owner_nonce: bytes
):
    return _posix_allocated_reply(
        session,
        transaction_id,
        payload_bytes=payload_bytes,
        counter_bytes=counter_bytes,
        owner_nonce=owner_nonce,
        payload_token="pto_same_token",
        counter_token="pto_same_token",
    )


def _backend_failure_reply(session: bytes, transaction_id: int):
    from simpler.comm_provider_control import DelegatedAllocateReply, DelegatedAllocateReplyTag, encode_reply

    return encode_reply(
        DelegatedAllocateReply(
            tag=DelegatedAllocateReplyTag.ERROR,
            session_instance_id=session,
            transaction_id=transaction_id,
            error=RegionAllocationError(
                provisional_resource_id=7,
                control_kind=RegionControlErrorKind.BACKEND_FAILURE,
                failed_part=RegionPartKind.COUNTER,
                failed_operation=RegionOperationKind.ZERO_BYTES,
                cleanup_debt_remaining=False,
            ),
        )
    )


def _install_delegated_dispatch(
    worker: Worker,
    dispatches: list[bytes],
    *,
    close_calls: Optional[list[str]] = None,
    import_calls: Optional[list[str]] = None,
    fail_on_import: Optional[int] = None,
    import_error: Optional[BaseException] = None,
    reply_factory=None,
) -> None:
    from simpler.comm_provider_control import parse_request

    close_calls = close_calls if close_calls is not None else []
    import_calls = import_calls if import_calls is not None else []

    def _dispatch(staged):
        view = staged if isinstance(staged, memoryview) else memoryview(staged)
        envelope = parse_request(view)
        request = envelope.decode_terminal()
        dispatches.append(view.tobytes())
        factory = reply_factory if reply_factory is not None else _posix_allocated_reply
        provider = worker._get_endpoint_registry()._by_key[(request.provider_path.decode(), ce.DEVICE_AICPU)]
        return factory(
            request.session_instance_id,
            request.transaction_id,
            payload_bytes=int(request.payload_logical_bytes),
            counter_bytes=int(request.counter_logical_bytes),
            owner_nonce=_owner_nonce_for(worker._get_endpoint_registry(), provider),
        )

    def _import(*_args, **_kwargs):
        name = "payload" if len(import_calls) == 0 else "counter"
        import_calls.append(name)
        if fail_on_import is not None and len(import_calls) == fail_on_import:
            assert import_error is not None
            raise import_error
        return _RecordingLease(name, close_calls)

    worker._dispatch_delegated_allocate = _dispatch
    worker._import_region_part_lease = _import


def test_l3_and_l4_plans_use_the_same_delegated_materializer_core():
    l3_dispatches: list[bytes] = []
    l3_ctx = _accepted_context()
    _install_delegated_dispatch(l3_ctx.worker, l3_dispatches)
    l3_instance = materialize_region_instance(l3_ctx)
    assert l3_instance.state is RegionInstanceState.LIVE
    assert l3_instance.provider_resource_id == 11
    assert l3_instance._delegated_release_edge is True
    assert len(l3_dispatches) == 1

    l4_dispatches: list[bytes] = []
    l4_worker = _l4_with_local_l3(device_ids=[4])
    l4_worker._config = {**l4_worker._config, "platform": "a2a3sim", "device_ids": [4]}
    l4_worker._next_level_workers[0]._config["platform"] = "a2a3sim"
    l4_ctx = _context(
        l4_worker,
        [ce.at("L4", ce.HOST_CPU), ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)],
        ce.SingleOwner(provider=ce.at("L4/L3[0]/L2[0]", ce.DEVICE_AICPU)),
    )
    _install_delegated_dispatch(l4_worker, l4_dispatches)
    l4_instance = materialize_region_instance(l4_ctx)
    assert l4_instance.state is RegionInstanceState.LIVE
    assert l4_instance._delegated_provider_path == b"L4/L3[0]/L2[0]"
    assert len(l4_dispatches) == 1
    from simpler.comm_provider_control import parse_request

    l3_req = parse_request(l3_dispatches[0]).decode_terminal()
    l4_req = parse_request(l4_dispatches[0]).decode_terminal()
    assert type(l3_req) is type(l4_req)
    assert l3_req.provider_path == b"L3/L2[1]"
    assert l4_req.provider_path == b"L4/L3[0]/L2[0]"
    assert len(l3_dispatches[0]) >= 256
    assert len(l4_dispatches[0]) >= 256


@pytest.mark.parametrize(
    ("fail_on_import", "error_factory", "expected_imports", "expected_closes"),
    [
        (1, lambda: RuntimeError("payload import failed"), ["payload"], []),
        (2, lambda: RuntimeError("counter import failed"), ["payload", "counter"], ["payload"]),
        (1, lambda: _TestDelegatedImportFailure("payload import failed"), ["payload"], []),
        (2, lambda: _TestDelegatedImportFailure("counter import failed"), ["payload", "counter"], ["payload"]),
    ],
)
def test_delegated_import_failure_sends_one_release(fail_on_import, error_factory, expected_imports, expected_closes):
    ctx = _accepted_context()
    captured: dict[str, RegionInstance] = {}
    original_track = ctx.worker._region_instance_registry.track

    def _track(instance, resources):
        captured["instance"] = instance
        return original_track(instance, resources)

    ctx.worker._region_instance_registry.track = _track  # type: ignore[method-assign]
    dispatches: list[bytes] = []
    releases: list[dict[str, object]] = []
    close_calls: list[str] = []
    import_calls: list[str] = []
    error = error_factory()
    _install_delegated_dispatch(
        ctx.worker,
        dispatches,
        close_calls=close_calls,
        import_calls=import_calls,
        fail_on_import=fail_on_import,
        import_error=error,
    )

    def _release(**kwargs):
        releases.append(kwargs)
        return ProviderReleaseResult(provider_resource_id=11, status=ProviderReleaseStatus.RELEASED)

    ctx.worker._dispatch_delegated_release = _release
    with pytest.raises(type(error)) as excinfo:
        materialize_region_instance(ctx)
    assert excinfo.value is error
    assert import_calls == expected_imports
    assert close_calls == expected_closes
    assert len(dispatches) == 1
    assert len(dispatches[0]) >= 256
    assert len(releases) == 1
    assert releases[0] == {
        "session_instance_id": ctx.registry.session_instance_id,
        "transaction_id": 1,
        "provider_path": b"L3/L2[1]",
    }
    instance = captured["instance"]
    assert instance._delegated_release_edge is False
    assert id(instance) not in ctx.worker._region_instance_registry._instances
    assert ctx.worker._region_instance_registry._next_delegated_transaction_id == 2


@pytest.mark.parametrize("interrupt_at", ["dispatch", "backend", "foreign"])
def test_mpi_interrupted_allocation_preserves_release_for_retry(monkeypatch, interrupt_at):
    ctx = _accepted_context()
    worker = ctx.worker
    worker._mpi_direct_worker_ids = [1]
    imports = []

    def reply_factory(session, transaction_id, **kwargs):
        if interrupt_at == "foreign":
            transaction_id += 1
        return _posix_allocated_reply(session, transaction_id, **kwargs)

    _install_delegated_dispatch(worker, [], import_calls=imports, reply_factory=reply_factory)
    dispatch = worker._dispatch_delegated_allocate
    interrupt = KeyboardInterrupt("after ALLOCATED")

    def interrupted(staged):
        reply = dispatch(staged)
        staged[: len(reply)] = reply
        raise interrupt

    if interrupt_at != "backend":
        monkeypatch.setattr(worker, "_dispatch_delegated_allocate", interrupted)
    else:

        def fail_backend(*_args):
            raise interrupt

        monkeypatch.setattr(worker, "_provider_import_backend_kind", fail_backend)
    releases = []

    def release(**kwargs):
        releases.append(kwargs)
        if len(releases) == 1:
            raise TimeoutError("lost release reply")
        return ProviderReleaseResult(provider_resource_id=11, status=ProviderReleaseStatus.ALREADY_GONE)

    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
    with pytest.raises(KeyboardInterrupt) as raised:
        materialize_region_instance(ctx)
    assert raised.value is interrupt
    assert not imports
    if interrupt_at == "foreign":
        assert not releases
        assert not _tracked(worker)
        return
    assert releases == [
        {"session_instance_id": ctx.registry.session_instance_id, "transaction_id": 1, "provider_path": b"L3/L2[1]"}
    ]
    assert len(_tracked(worker)) == 1
    worker._region_instance_registry.sweep()
    assert releases == [releases[0]] * 2
    assert not _tracked(worker)


@pytest.mark.parametrize("mpi", [False, True])
def test_invalid_descriptors_block_import_and_compensate_confirmed_mpi_allocation(mpi):
    ctx = _accepted_context()
    if mpi:
        ctx.worker._mpi_direct_worker_ids = [1]
    captured: dict[str, RegionInstance] = {}
    original_track = ctx.worker._region_instance_registry.track

    def _track(instance, resources):
        captured["instance"] = instance
        return original_track(instance, resources)

    ctx.worker._region_instance_registry.track = _track  # type: ignore[method-assign]
    dispatches: list[bytes] = []
    releases: list[dict[str, object]] = []
    close_calls: list[str] = []
    import_calls: list[str] = []
    _install_delegated_dispatch(
        ctx.worker,
        dispatches,
        close_calls=close_calls,
        import_calls=import_calls,
        reply_factory=_posix_inconsistent_allocated_reply,
    )
    ctx.worker._dispatch_delegated_release = lambda **kwargs: releases.append(kwargs) or ProviderReleaseResult(
        provider_resource_id=11, status=ProviderReleaseStatus.RELEASED
    )
    with pytest.raises(RuntimeError, match="POSIX shm tokens must be distinct") as excinfo:
        materialize_region_instance(ctx)
    instance = captured["instance"]
    fatal = ctx.worker._delegated_session_fatal
    assert fatal is not None
    assert excinfo.value is fatal
    assert instance._delegated_allocation_committed is mpi
    assert instance._delegated_release_edge is False
    assert instance._provider_resource_id == (11 if mpi else 0)
    assert import_calls == []
    assert close_calls == []
    if mpi:
        assert releases == [
            {"session_instance_id": ctx.registry.session_instance_id, "transaction_id": 1, "provider_path": b"L3/L2[1]"}
        ]
    else:
        assert releases == []
    assert ctx.worker._region_instance_registry._delegated_admission_closed is True
    assert id(instance) not in ctx.worker._region_instance_registry._instances


def test_delegated_clean_backend_failure_preserves_typed_fields():
    ctx = _accepted_context()
    captured: dict[str, RegionInstance] = {}
    original_track = ctx.worker._region_instance_registry.track

    def _track(instance, resources):
        captured["instance"] = instance
        return original_track(instance, resources)

    ctx.worker._region_instance_registry.track = _track  # type: ignore[method-assign]
    dispatches: list[bytes] = []
    releases: list[dict[str, object]] = []
    close_calls: list[str] = []
    import_calls: list[str] = []

    def _error_reply(session, transaction_id, **_kwargs):
        return _backend_failure_reply(session, transaction_id)

    _install_delegated_dispatch(
        ctx.worker,
        dispatches,
        close_calls=close_calls,
        import_calls=import_calls,
        reply_factory=_error_reply,
    )
    ctx.worker._dispatch_delegated_release = lambda **kwargs: releases.append(kwargs) or ProviderReleaseResult(
        provider_resource_id=7, status=ProviderReleaseStatus.RELEASED
    )
    with pytest.raises(RegionAllocationError) as excinfo:
        materialize_region_instance(ctx)
    error = excinfo.value
    assert error.control_kind is RegionControlErrorKind.BACKEND_FAILURE
    assert error.failed_part is RegionPartKind.COUNTER
    assert error.failed_operation is RegionOperationKind.ZERO_BYTES
    assert error.provisional_resource_id == 7
    assert error.cleanup_debt_remaining is False
    assert ctx.worker._delegated_session_fatal is None
    assert ctx.worker._region_instance_registry._delegated_admission_closed is False
    assert import_calls == []
    assert close_calls == []
    assert releases == []
    instance = captured["instance"]
    assert instance._delegated_release_edge is False
    assert ctx.worker._region_instance_registry._next_delegated_transaction_id == 2
    success_dispatches: list[bytes] = []
    _install_delegated_dispatch(ctx.worker, success_dispatches)
    live = materialize_region_instance(ctx)
    assert live._delegated_transaction_id == 2
    assert live.state is RegionInstanceState.LIVE


@pytest.mark.parametrize("allocator_state", [False, None])
def test_allocator_absent_refuses_before_dispatch(allocator_state):
    ctx = _accepted_context()
    ctx.registry._buffer_identity_allocator_state = lambda *_args, **_kwargs: allocator_state
    ctx.worker._dispatch_delegated_allocate = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("allocator refusal must not dispatch")
    )
    with pytest.raises(MaterializationRefusal) as excinfo:
        materialize_region_instance(ctx)
    assert excinfo.value.reason is RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT
    assert ctx.worker._region_instance_registry._instances == {}
    assert ctx.worker._region_instance_registry._next_delegated_transaction_id == 1


def test_wrong_owner_nonce_is_session_fatal_without_import():
    ctx = _accepted_context()
    captured: dict[str, RegionInstance] = {}
    original_track = ctx.worker._region_instance_registry.track

    def _track(instance, resources):
        captured["instance"] = instance
        return original_track(instance, resources)

    ctx.worker._region_instance_registry.track = _track  # type: ignore[method-assign]
    dispatches: list[bytes] = []
    import_calls: list[str] = []
    releases: list[dict[str, object]] = []
    foreign = bytes(range(8))

    def _wrong_owner(session, transaction_id, *, payload_bytes, counter_bytes, owner_nonce):
        del owner_nonce
        return _posix_allocated_reply(
            session,
            transaction_id,
            payload_bytes=payload_bytes,
            counter_bytes=counter_bytes,
            owner_nonce=foreign,
        )

    _install_delegated_dispatch(ctx.worker, dispatches, import_calls=import_calls, reply_factory=_wrong_owner)
    ctx.worker._dispatch_delegated_release = lambda **kwargs: releases.append(kwargs) or ProviderReleaseResult(
        provider_resource_id=11, status=ProviderReleaseStatus.RELEASED
    )
    with pytest.raises(RuntimeError, match="admitted Provider"):
        materialize_region_instance(ctx)
    assert captured["instance"]._delegated_allocation_committed is False
    assert import_calls == []
    assert releases == []
    assert ctx.worker._delegated_session_fatal is not None


@pytest.mark.parametrize("release_status", [ProviderReleaseStatus.RELEASED, ProviderReleaseStatus.CLEANUP_INCOMPLETE])
def test_epoch_change_after_allocated_releases_without_import(release_status):
    ctx = _accepted_context()
    captured: dict[str, RegionInstance] = {}
    original_track = ctx.worker._region_instance_registry.track

    def _track(instance, resources):
        captured["instance"] = instance
        return original_track(instance, resources)

    ctx.worker._region_instance_registry.track = _track  # type: ignore[method-assign]
    dispatches: list[bytes] = []
    import_calls: list[str] = []
    releases: list[dict[str, object]] = []
    _install_delegated_dispatch(ctx.worker, dispatches, import_calls=import_calls)
    original_dispatch = ctx.worker._dispatch_delegated_allocate

    def _stale(staged):
        reply = original_dispatch(staged)
        ctx.worker._invalidate_endpoint_registry()
        return reply

    ctx.worker._dispatch_delegated_allocate = _stale
    ctx.worker._dispatch_delegated_release = lambda **kwargs: releases.append(kwargs) or ProviderReleaseResult(
        provider_resource_id=11,
        status=release_status,
        failures=(
            (
                ProviderCleanupFailure(
                    RegionPartKind.COUNTER, RegionOperationKind.RELEASE, RegionCleanupCause.BACKEND_ERROR
                ),
            )
            if release_status is ProviderReleaseStatus.CLEANUP_INCOMPLETE
            else ()
        ),
    )
    with pytest.raises(MaterializationRefusal) as excinfo:
        materialize_region_instance(ctx)
    assert excinfo.value.reason is RefusalReason.REGISTRY_MISMATCH
    assert captured["instance"]._delegated_allocation_committed is True
    assert import_calls == []
    assert len(releases) == 1
    assert releases[0]["transaction_id"] == captured["instance"]._delegated_transaction_id
    assert ctx.worker._delegated_session_fatal is None
    assert (ctx.worker._ordered_cleanup_error is not None) == (
        release_status is ProviderReleaseStatus.CLEANUP_INCOMPLETE
    )


def test_typed_attachment_keeps_provider_identity(region_worker):
    worker, _calls, leases = region_worker()
    instance = _materialize_default_region(worker)
    nonce = _aicpu_owner_nonce(worker, 1)
    assert instance._payload_attachment is not None
    assert instance._counter_attachment is not None
    assert bytes(instance._payload_attachment.identity.owner_instance_id) == nonce
    assert bytes(instance._counter_attachment.identity.owner_instance_id) == nonce
    assert instance._payload_attachment.identity.buffer_id != instance._counter_attachment.identity.buffer_id
    assert instance._payload_attachment.identity.generation == 1
    assert instance._payload_attachment.native_lease is leases[0]
    assert not hasattr(instance, "_payload_mapping")
    assert not hasattr(instance, "_counter_mapping")


def test_is_worker_owned_distinguishes_the_three_scopes(region_worker):
    worker, _calls, _leases = region_worker()
    registry = worker._region_instance_registry
    run_resources = _RunResources()
    worker._building_run_resources = run_resources
    try:
        run_instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    none_instance = _materialize_default_region(worker)
    worker_instance = _materialize_default_region(worker, worker_owned=True)

    assert registry.is_worker_owned(worker_instance) is True
    assert registry.is_worker_owned(run_instance) is False
    assert registry.is_worker_owned(none_instance) is False
    assert registry._run_scopes[id(worker_instance)] is registry.worker_scope
    assert registry._run_scopes[id(run_instance)] is run_resources
    assert registry._run_scopes[id(none_instance)] is None


def _orch_region_for(worker: Worker, instance: RegionInstance) -> WorkerChipOrchRegion:
    payload = instance.local_view(RegionPartKind.PAYLOAD)
    counter = instance.local_view(RegionPartKind.COUNTER)
    assert payload is not None
    assert counter is not None
    desc = worker_chip_orch_region_desc_from_local_views(instance.provider_resource_id, payload, counter)
    return WorkerChipOrchRegion(worker, instance, desc)


def test_record_data_plane_failure_finds_a_worker_owned_instance(region_worker):
    worker, calls, _leases = region_worker()
    instance = _materialize_default_region(worker, worker_owned=True)
    resources = _RunResources()
    error = RuntimeError("issued local operation failed")
    found = worker._region_instance_registry.record_data_plane_failure(resources, instance.provider_resource_id, error)
    assert found is instance
    assert instance.data_plane_error is error
    assert instance.state is RegionInstanceState.LIVE
    assert [item for item in calls if item[0] == "release"] == []


def test_worker_owned_endpoint_error_poisons_only_the_region(region_worker):
    worker, calls, _leases = region_worker()
    instance = _materialize_default_region(worker, worker_owned=True)
    resources = _RunResources()
    error = _endpoint_error(instance.provider_resource_id)
    assert worker._poison_worker_chip_region_from_endpoint_error(error, resources) is True
    assert instance.data_plane_error is error
    assert worker._ordered_cleanup_error is None
    worker._require_no_ordered_cleanup_failure("submit")
    assert [item for item in calls if item[0] == "release"] == []


def test_a_run_owned_region_still_routes_while_a_worker_owned_one_is_live(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        run_owned = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    worker_owned = _materialize_default_region(worker, worker_owned=True)
    run_owned._provider_resource_id = 42
    worker_owned._provider_resource_id = 43
    error = _endpoint_error(42)
    assert worker._poison_worker_chip_region_from_endpoint_error(error, resources) is True
    assert run_owned.data_plane_error is error
    assert worker_owned.data_plane_error is None
    assert worker._ordered_cleanup_error is not None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_ambiguous_endpoint_error_routes_to_no_instance(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        run_owned = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    worker_owned = _materialize_default_region(worker, worker_owned=True)
    run_owned._provider_resource_id = 42
    worker_owned._provider_resource_id = 42
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(42), resources) is True
    assert run_owned.data_plane_error is None
    assert worker_owned.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_two_worker_owned_instances_with_one_id_route_to_no_instance(region_worker):
    worker, _calls, _leases = region_worker()
    first = _materialize_default_region(worker, worker_owned=True)
    second = _materialize_default_region(worker, worker_owned=True)
    second._provider_resource_id = first.provider_resource_id
    resources = _RunResources()
    assert (
        worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(first.provider_resource_id), resources)
        is True
    )
    assert first.data_plane_error is None
    assert second.data_plane_error is None
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker._require_no_ordered_cleanup_failure("test")


def test_run_owned_unique_match_message_and_cleanup_are_unchanged(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    resource_id = instance.provider_resource_id
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(resource_id), resources) is True
    observed = str(worker._ordered_cleanup_error)
    assert observed == (
        f"region instance: issued local operation failed for resource {resource_id}; no further work is admitted"
    )
    worker._region_instance_registry.cleanup_run(resources)
    assert instance.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert calls.count(("release", 1, 42)) == 1


def test_unknown_resource_message_is_unchanged(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    unknown_id = 99
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(unknown_id), resources) is True
    observed = str(worker._ordered_cleanup_error)
    assert observed == (
        f"region instance: data-plane failure routing failed for resource {unknown_id}; no further work is admitted"
    )
    assert instance.data_plane_error is None
    assert [item for item in calls if item[0] == "release"] == []


def test_ambiguous_match_message_is_unchanged(region_worker):
    worker, calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        first = _materialize_default_region(worker)
        second = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    second._provider_resource_id = first.provider_resource_id
    resource_id = first.provider_resource_id
    assert worker._poison_worker_chip_region_from_endpoint_error(_endpoint_error(resource_id), resources) is True
    observed = str(worker._ordered_cleanup_error)
    assert observed == (
        f"region instance: data-plane failure routing failed for resource {resource_id}; no further work is admitted"
    )
    assert first.data_plane_error is None
    assert second.data_plane_error is None
    assert [item for item in calls if item[0] == "release"] == []


def test_the_failure_lookup_set_is_this_run_plus_the_worker_scope(region_worker):
    worker, calls, _leases = region_worker()
    registry = worker._region_instance_registry
    run_a = _RunResources()
    run_b = _RunResources()
    worker._building_run_resources = run_a
    try:
        scoped_a = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    owned = _materialize_default_region(worker, worker_owned=True)
    worker._building_run_resources = run_b
    try:
        scoped_b = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    scoped_a._provider_resource_id = 42
    owned._provider_resource_id = 43
    scoped_b._provider_resource_id = 44
    error_a = RuntimeError("issued local operation failed")
    error_owned = RuntimeError("issued local operation failed")
    assert registry.record_data_plane_failure(run_a, 42, error_a) is scoped_a
    assert registry.record_data_plane_failure(run_a, 43, error_owned) is owned
    assert scoped_a.data_plane_error is error_a
    assert owned.data_plane_error is error_owned
    with pytest.raises(MaterializationError) as excinfo:
        registry.record_data_plane_failure(run_a, 44, RuntimeError("unused"))
    assert str(excinfo.value) == "no region instance for resource 44"
    assert scoped_b.data_plane_error is None
    assert [item for item in calls if item[0] == "release"] == []


def test_worker_owned_poisoned_message_names_the_lifetime(region_worker):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker, worker_owned=True)
    resources = _RunResources()
    error = RuntimeError("issued local operation failed")
    worker._region_instance_registry.record_data_plane_failure(resources, instance.provider_resource_id, error)
    region = _orch_region_for(worker, instance)
    with pytest.raises(RuntimeError) as excinfo:
        region.descriptor_scalars()
    observed = str(excinfo.value)
    assert observed == f"L3-L2 worker-owned region {instance.provider_resource_id} is poisoned"


def test_run_owned_poisoned_message_is_unchanged(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    error = RuntimeError("issued local operation failed")
    worker._region_instance_registry.record_data_plane_failure(resources, instance.provider_resource_id, error)
    region = _orch_region_for(worker, instance)
    with pytest.raises(RuntimeError) as excinfo:
        region.descriptor_scalars()
    observed = str(excinfo.value)
    assert observed == f"L3-L2 region {instance.provider_resource_id} is poisoned"


def test_worker_owned_endpoint_error_releases_each_region_once_on_close(region_worker):
    worker, calls, leases = region_worker()
    worker._mapping_close_records_region = True
    instance_a = _materialize_default_region(worker, worker_owned=True)
    instance_b = _materialize_default_region(worker, worker_owned=True)
    instance_a._provider_resource_id = 42
    instance_b._provider_resource_id = 43
    id_a = instance_a.provider_resource_id
    id_b = instance_b.provider_resource_id
    assert id_a != id_b
    assert instance_a._payload_attachment is not None
    assert instance_a._counter_attachment is not None
    assert instance_b._payload_attachment is not None
    assert instance_b._counter_attachment is not None
    # The stand-in records the last allocated resource id on every release.
    # Stamp the id of the transaction actually being released so the log groups by region.
    native = worker._worker
    region_of_transaction = {
        instance_a._delegated_transaction_id: id_a,
        instance_b._delegated_transaction_id: id_b,
    }
    dispatch_release = worker._dispatch_delegated_release

    def release_stamped_with_region(*, session_instance_id, transaction_id, provider_path):
        native._last_resource_id = region_of_transaction[int(transaction_id)]
        return dispatch_release(
            session_instance_id=session_instance_id,
            transaction_id=transaction_id,
            provider_path=provider_path,
        )

    worker._dispatch_delegated_release = release_stamped_with_region
    resources = _RunResources()
    error = _endpoint_error(id_a)
    assert worker._poison_worker_chip_region_from_endpoint_error(error, resources) is True
    assert instance_a.data_plane_error is error
    assert instance_b.data_plane_error is None
    assert worker._ordered_cleanup_error is None
    assert [item for item in calls if item[0] in ("release", "mapping_close")] == []
    assert [lease.closed for lease in leases] == [False, False, False, False]

    worker._region_instance_registry.sweep()

    worker_id = instance_a.worker_id
    for region_id in (id_a, id_b):
        assert calls.count(("mapping_close", "payload", region_id)) == 1
        assert calls.count(("mapping_close", "counter", region_id)) == 1
        assert calls.count(("release", worker_id, region_id)) == 1
    assert sum(1 for item in calls if item[0] == "mapping_close") == 4
    assert sum(1 for item in calls if item[0] == "release") == 2
    assert instance_a.state is RegionInstanceState.CLOSED
    assert instance_b.state is RegionInstanceState.CLOSED
    assert _tracked(worker) == ()
    assert worker._region_instance_registry._instances == {}


def test_record_data_plane_failure_on_the_worker_scope_matches_once(region_worker):
    worker, _calls, _leases = region_worker()
    instance = _materialize_default_region(worker, worker_owned=True)
    registry = worker._region_instance_registry
    error = RuntimeError("issued local operation failed")
    found = registry.record_data_plane_failure(registry.worker_scope, instance.provider_resource_id, error)
    assert found is instance
    assert instance.data_plane_error is error


def _two_worker_owned(worker: Worker, *, device_a: int, device_b: int, resource_id: int = 1):
    first = _materialize_default_region(worker, worker_owned=True)
    second = _materialize_default_region(worker, worker_owned=True)
    for device_id in (first.provider_device_id, second.provider_device_id):
        assert isinstance(device_id, int) and not isinstance(device_id, bool)
    first._provider_resource_id = int(resource_id)
    second._provider_resource_id = int(resource_id)
    first._delegated_provider_device_id = int(device_a)
    second._delegated_provider_device_id = int(device_b)
    return first, second


def _identity(device_id: int, resource_id: int) -> dict[str, int]:
    return {"device_id": device_id, "kind": 2, "op": 3, "provider_resource_id": resource_id}


def _report_failures(worker, run_id, reports):
    pending = {run_id: reports}
    worker._orch = SimpleNamespace(_take_endpoint_failures=lambda rid: pending.pop(rid, []))


_BARE_FATAL = "finalize_native_run failed with code 507018"


def test_endpoint_identity_routes_only_the_instance_on_that_device(region_worker):
    worker, calls, _leases = region_worker()
    on_device_0, on_device_1 = _two_worker_owned(worker, device_a=0, device_b=1)
    registry = worker._region_instance_registry
    with pytest.raises(MaterializationError) as missing:
        registry.worker_owned_instance_for_endpoint(7, 1)
    assert str(missing.value) == "no region instance for resource 1"
    assert registry.worker_owned_instance_for_endpoint(0, 1) is on_device_0
    error = RuntimeError(_BARE_FATAL)
    _report_failures(worker, 11, [(_identity(0, 1), str(error))])
    worker._poison_run_endpoint(error, _RunResources(), False, 11)
    assert on_device_0.data_plane_error is error
    assert on_device_1.data_plane_error is None
    assert worker._ordered_cleanup_error is None
    assert [item for item in calls if item[0] == "release"] == []


def test_consumed_endpoint_identity_does_not_route_a_reused_entry(region_worker):
    worker, _calls, _leases = region_worker()
    on_device_0, on_device_1 = _two_worker_owned(worker, device_a=0, device_b=1)
    entry = bytearray(MAILBOX_RUN_ENTRY_STRIDE)
    struct.pack_into("=Q", entry, _OFF_ENTRY_RUN_ID, 101)
    struct.pack_into(
        "=IIII",
        entry,
        _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC,
        _ENDPOINT_FAILURE_IDENTITY_MAGIC,
        2,
        3,
        0,
    )
    struct.pack_into("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID, 1)
    first = RuntimeError(_BARE_FATAL)
    _report_failures(worker, 101, [(_decode_mailbox_endpoint_identity(bytes(entry)), str(first))])
    worker._poison_run_endpoint(first, _RunResources(), False, 101)
    assert on_device_0.data_plane_error is first
    assert on_device_1.data_plane_error is None
    assert worker._orch._take_endpoint_failures(101) == []

    struct.pack_into("=Q", entry, _OFF_ENTRY_RUN_ID, 102)
    struct.pack_into("=I", entry, _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC, 0)
    assert struct.unpack_from("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID)[0] == 1
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_DEVICE_ID)[0] == 0
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_KIND)[0] == 2
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_OP)[0] == 3
    third = RuntimeError(_BARE_FATAL)
    _report_failures(worker, 102, [(_decode_mailbox_endpoint_identity(bytes(entry)), str(third))])
    worker._poison_run_endpoint(third, _RunResources(), False, 102)
    assert on_device_0.data_plane_error is first
    assert on_device_1.data_plane_error is None
    assert on_device_1.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
    assert worker._ordered_cleanup_error is None
    assert str(third) == _BARE_FATAL
    assert third.__cause__ is None
    assert getattr(third, "__notes__", []) == []


def test_two_instances_on_one_device_stay_on_the_text_route(region_worker):
    worker, _calls, _leases = region_worker()
    first, second = _two_worker_owned(worker, device_a=0, device_b=0)
    registry = worker._region_instance_registry
    with pytest.raises(MaterializationError) as duplicate:
        registry.worker_owned_instance_for_endpoint(0, 1)
    assert str(duplicate.value) == "duplicate region instances for resource 1"
    error = _endpoint_error(1)
    _report_failures(worker, 21, [(_identity(0, 1), str(error))])
    worker._poison_run_endpoint(error, _RunResources(), False, 21)
    assert first.data_plane_error is None
    assert second.data_plane_error is None
    assert str(worker._ordered_cleanup_error) == (
        "region instance: data-plane failure routing failed for resource 1; no further work is admitted"
    )
    assert str(error) == ("L3-L2 endpoint error op=payload_write kind=5 region=1 msg=issued local operation failed")
    assert error.__cause__ is None
    assert getattr(error, "__notes__", []) == []


def test_per_orch_endpoint_failure_text_matches_the_existing_sentence(region_worker):
    worker, _calls, _leases = region_worker()
    resources = _RunResources()
    worker._building_run_resources = resources
    try:
        instance = _materialize_default_region(worker)
    finally:
        worker._building_run_resources = None
    resource_id = int(instance.provider_resource_id)
    error = _endpoint_error(resource_id)
    _report_failures(worker, 31, [(_identity(0, 1), str(error))])
    worker._poison_run_endpoint(error, resources, False, 31)
    assert instance.data_plane_error is error
    assert str(error) == (
        f"L3-L2 endpoint error op=payload_write kind=5 region={resource_id} msg=issued local operation failed"
    )
    assert error.__cause__ is None
    assert getattr(error, "__notes__", []) == []
    region = _orch_region_for(worker, instance)
    with pytest.raises(RuntimeError) as excinfo:
        region.descriptor_scalars()
    assert str(excinfo.value) == f"L3-L2 region {resource_id} is poisoned"
    assert str(worker._ordered_cleanup_error) == (
        f"region instance: issued local operation failed for resource {resource_id}; no further work is admitted"
    )


def test_worker_owned_queue_error_marks_only_its_allocation(region_worker):
    worker, _calls, _leases = region_worker()
    target = _materialize_default_region(worker, worker_owned=True)
    other = _materialize_default_region(worker, worker_owned=True)
    error = _queue_endpoint_error(*target._allocation_identity)
    assert worker._poison_spsc_queue_from_endpoint_error(error, _RunResources())
    assert target.data_plane_error is error
    assert target.unusable_reason is comm_region.WorkerOwnedRegionReason.RUN_FAILED
    assert other.data_plane_error is None
    assert other.unusable_reason is None
    worker._require_no_ordered_cleanup_failure("submit")


@pytest.mark.parametrize("queue_first", [True, False])
def test_endpoint_failures_deduplicate_per_resource_and_queue(region_worker, monkeypatch, queue_first):
    from unittest.mock import Mock

    worker, _calls, _leases = region_worker()
    region, queue = _two_worker_owned(worker, device_a=0, device_b=1)
    other = _materialize_default_region(worker, worker_owned=True)
    for instance in (region, queue):
        monkeypatch.setattr(instance, "note_run_failed", Mock(wraps=instance.note_run_failed))
    reports = [
        (_identity(0, 1), _BARE_FATAL),
        (None, str(_queue_endpoint_error(*queue._allocation_identity))),
    ]
    if queue_first:
        reports.reverse()
    _report_failures(worker, 51, reports * 2)
    first = RuntimeError(reports[0][1])
    worker._poison_run_endpoint(first, _RunResources(), False, 51)
    region.note_run_failed.assert_called_once()
    queue.note_run_failed.assert_called_once()
    assert str(region.data_plane_error) == _BARE_FATAL
    assert str(queue.data_plane_error).startswith("SPSC queue endpoint error")
    assert (queue if queue_first else region).data_plane_error is first
    assert other.unusable_reason is None
    assert worker._ordered_cleanup_error is None
