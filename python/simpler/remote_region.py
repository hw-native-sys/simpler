# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind the ordinary Region facade to an off-node Direct MPI L2."""

from __future__ import annotations

from .comm_provider import (
    RegionAllocationError,
    RegionControlErrorKind,
    RegionOperationKind,
    RegionPartKind,
    RegionPartLocalView,
    validate_independent_local_views,
)
from .comm_region import (
    DirectRegionPlan,
    MaterializationContext,
    PayloadPart,
    RegionInstance,
    RegionInstanceState,
    RegionPartSpan,
    SingleOwnerRegionShape,
)
from .region_mpi import RegionClient, RegionRejected, RemoteHostBuffer


class _MpiPayload(PayloadPart):
    def write(self, offset, host_buffer, nbytes=None):
        if isinstance(host_buffer, RemoteHostBuffer):
            self._access.transfer(host_buffer, offset, nbytes, to_device=True)
        else:
            super().write(offset, host_buffer, nbytes)

    def read(self, offset, host_buffer, nbytes=None):
        if isinstance(host_buffer, RemoteHostBuffer):
            self._access.transfer(host_buffer, offset, nbytes, to_device=False)
        else:
            super().read(offset, host_buffer, nbytes)


class _DirectRegion(RegionInstance):
    def open(self, ctx):
        session = self._worker._mpi_direct_session
        self._client = RegionClient(session, self.worker_id, self._allocation_identity, self.layout)
        try:
            payload, counters = self._client.open()
            self._commit_delegated_allocation(self._allocation_identity[1])
        except RegionRejected:
            raise
        except BaseException as exc:
            # OPEN could already own HBM. Do not retry or infer that a release
            # succeeded from a missing receipt. The registry blocks admission.
            raise RegionAllocationError(
                provisional_resource_id=self._allocation_identity[1],
                control_kind=RegionControlErrorKind.INTERNAL_INVARIANT,
                failed_part=RegionPartKind.INVALID,
                failed_operation=RegionOperationKind.MATERIALIZE,
                cleanup_debt_remaining=True,
                message="unconfirmed Direct MPI Region allocation",
            ) from exc
        self._payload_local_view, self._counter_local_view = validate_independent_local_views(
            RegionPartLocalView(RegionPartKind.PAYLOAD, payload, self.layout.payload_bytes),
            RegionPartLocalView(RegionPartKind.COUNTER, counters, self.layout.counter_bytes),
        )
        self._payload_part = _MpiPayload(RegionPartSpan(0, self.layout.payload_bytes), self._client)
        self._counter_part = self._client
        self._worker._validate_endpoint_registry(ctx.registry, (self.provider, self.consumer))
        self._ever_live = True
        self._state = RegionInstanceState.LIVE

    def host_buffer(self, name: str) -> RemoteHostBuffer:
        self._ensure_live()
        self._worker._require_region_control_context("region.host_buffer")
        return self._client.host_buffer(name)

    def _release_provider_resource(self):
        if not self._delegated_release_edge:
            return None
        if self._release_receipt is None:
            return RuntimeError("Direct MPI Region lost its release receipt")
        try:
            self._client.close()
        except RegionRejected as exc:
            # A confirmed refusal leaves the release edge available to the
            # registry sweep. Only L2 knows which VMM stages can be retried.
            return exc
        except BaseException as exc:
            terminal = self._record_terminal_release("Direct MPI CLOSE outcome unknown")
            terminal.__cause__ = exc
            return exc
        self._release_receipt.committed = True
        return None


def materialize_chip_region(worker, members, topology, layout, worker_id):
    registry = worker._get_endpoint_registry()
    resolved = registry.resolve_region_spec(members, topology)
    worker._validate_endpoint_registry(registry, resolved.members)
    provider = next(m for m in resolved.members if m.identity == resolved.topology.provider_endpoint)
    consumer = next(m for m in resolved.members if m != provider)
    if registry.same_node(provider, consumer):
        return worker._materialize_region_instance(members, topology, layout)
    view = registry.mpi_session_for_endpoint(provider)
    if view is None or view.worker_id != worker_id:
        raise ValueError("Region provider does not belong to this Direct MPI route")
    worker._require_region_control_before_submit("create_worker_chip_region")
    plan = DirectRegionPlan(provider, consumer, worker_id)
    ctx = MaterializationContext(worker, registry, plan, layout)
    instance = _DirectRegion(ctx, SingleOwnerRegionShape(provider, consumer, worker_id))
    resources = worker._building_run_resources
    ledger = worker._region_instance_registry
    ledger.track(instance, resources)
    try:
        with ledger._delegated_allocate_dispatch(
            registry=registry, expected_registry_epoch=registry.registry_epoch
        ) as (session, transaction):
            instance._bind_delegated_identity(session, transaction, provider.path.encode())
            instance.open(ctx)
        return instance
    except BaseException as exc:
        instance._abort_materialization(exc)
        ledger._settle(instance)
        raise
