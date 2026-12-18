# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct L2 Region placement, lifetime and projection onto the Region API."""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, replace

from .comm_provider import RegionPartKind, RegionPartLocalView, validate_independent_local_views
from .comm_region import (
    DirectRegionPlan,
    MaterializationContext,
    PayloadPart,
    RegionInstance,
    RegionInstanceState,
    RegionPartSpan,
    SingleOwnerRegionShape,
)
from .region_owner import RegionOwner
from .region_route import HostLink, RegionRoute
from .region_transport import RegionServer, RegionStream
from .remote_l3_protocol import ControlName

_ID = struct.Struct("!8sQ")
_OPEN = struct.Struct("!QQ")
_RESULT = struct.Struct("!QQ")
_ADDRESS = struct.Struct("!H32sH")


def _modes(route):
    return tuple(dict.fromkeys((route.payload, route.counter)))


class _Services:
    def __init__(self, owner):
        self.owner = owner
        self.channels = []

    def stop(self):
        errors = []
        for channel in self.channels:
            try:
                channel.stop()
            except (RuntimeError, OSError) as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("Region channels failed to drain") from errors[0]


class DirectRegionStore:
    """Owned by one L2 command loop. Only a drained task can reach CLOSE."""

    def __init__(self, manifest):
        self._manifest = manifest
        self._servers = {}
        self._last_transaction = 0
        self._session = None
        self._failed = False

    def __bool__(self):
        return bool(self._servers)

    def control(self, name: ControlName, version: int, command: bytes) -> bytes:
        if version != 1 or not self._manifest.get("mpi_worker_path"):
            raise ValueError("Region control requires a direct L2 and version 1")
        identity = command[: _ID.size]
        session, transaction = _ID.unpack(identity)
        if not transaction or self._session not in (None, session):
            raise ValueError("invalid Region session or transaction")
        if name == ControlName.CLOSE_L2_REGION:
            if command != identity or identity not in self._servers:
                raise ValueError("unknown Region allocation")
            server = self._servers[identity]
            try:
                server.stop()
                server.owner.close()
            except BaseException:
                self._failed = True
                raise
            del self._servers[identity]
            return b""
        if name != ControlName.OPEN_L2_REGION or self._failed or transaction <= self._last_transaction:
            raise ValueError("stale or unavailable Region allocation")
        self._session = session
        self._last_transaction = transaction
        payload, counters = _OPEN.unpack_from(command, _ID.size)
        config = json.loads(command[_ID.size + _OPEN.size :])
        if config.get("urma") is not None:
            config["urma"] = HostLink(**config["urma"])
        route = RegionRoute(**config)
        manifest = self._manifest
        owner = RegionOwner(manifest["platform"], manifest["device_ids"][0], payload, counters)
        services = _Services(owner)
        self._servers[identity] = services
        try:
            result = bytearray(_RESULT.pack(owner.payload_view.local_base, owner.counter_view.local_base))
            for mode in _modes(route):
                channel = RegionServer(route.tcp_target or manifest["host"], owner, mode, route)
                services.channels.append(channel)
                result.extend(_ADDRESS.pack(channel.port, channel.key, len(channel.certificate)))
                result.extend(channel.certificate)
            return bytes(result)
        except BaseException:
            try:
                services.stop()
                owner.close()
                del self._servers[identity]
            except BaseException:
                self._failed = True
                raise
            raise

    def abandon(self) -> None:
        # Without an acknowledged drain and Host disconnect the allocation must
        # remain reachable until executor teardown. No new traffic is admitted.
        self._failed = True
        for server in self._servers.values():
            server.stop()


class _DirectRegion(RegionInstance):
    def __init__(self, ctx, plan):
        super().__init__(ctx, SingleOwnerRegionShape(plan.provider, plan.consumer, plan.worker_id))
        self._paths = {}

    def open(self, ctx, plan, route):
        session, transaction = self._allocation_identity
        command = _ID.pack(session, transaction) + _OPEN.pack(self.layout.payload_bytes, self.layout.counter_bytes)
        command += json.dumps(asdict(route)).encode()
        reply = self._worker._mpi_device_control(self.worker_id, ControlName.OPEN_L2_REGION, command)
        self._commit_delegated_allocation(transaction)
        payload, counters = _RESULT.unpack_from(reply)
        self._payload_local_view, self._counter_local_view = validate_independent_local_views(
            RegionPartLocalView(RegionPartKind.PAYLOAD, payload, self.layout.payload_bytes),
            RegionPartLocalView(RegionPartKind.COUNTER, counters, self.layout.counter_bytes),
        )
        offset = _RESULT.size
        for mode in _modes(route):
            port, key, size = _ADDRESS.unpack_from(reply, offset)
            offset += _ADDRESS.size
            if not port or not size or offset + size > len(reply):
                raise RuntimeError("invalid Region OPEN response")
            self._paths[mode] = RegionStream(
                route.tcp_target or plan.host,
                port,
                key,
                self.layout.counter_bytes,
                mode,
                route,
                reply[offset : offset + size],
            )
            offset += size
        if offset != len(reply):
            raise RuntimeError("trailing bytes in Region OPEN response")
        data, signal = self._paths[route.payload], self._paths[route.counter]
        self.payload_transport = data.transport
        self.counter_transport = signal.transport
        self._payload_part = PayloadPart(RegionPartSpan(0, self.layout.payload_bytes), data)
        self._counter_part = signal
        self._worker._validate_endpoint_registry(ctx.registry, (plan.provider, plan.consumer))
        self._ever_live = True
        self._state = RegionInstanceState.LIVE

    def _release_provider_resource(self):
        try:
            for path in self._paths.values():
                path.close()
            if self._delegated_release_edge:
                result = self._worker._mpi_device_control(
                    self.worker_id, ControlName.CLOSE_L2_REGION, _ID.pack(*self._allocation_identity)
                )
                if result:
                    raise RuntimeError("invalid Region close acknowledgement")
                self._provider_release_committed = True
                self._delegated_release_edge = False
        except BaseException as exc:
            return exc
        return None


def materialize_direct_region(ctx: MaterializationContext) -> RegionInstance:
    plan = ctx.plan
    if not isinstance(plan, DirectRegionPlan):
        raise TypeError("Direct Region requires a DirectRegionPlan")
    worker = ctx.worker
    worker._require_region_control_before_submit("create_worker_chip_region")
    worker._validate_endpoint_registry(ctx.registry, (plan.provider, plan.consumer))
    defaults = worker._region_routes.get(plan.worker_id, RegionRoute())
    route = replace(
        defaults,
        payload=defaults.payload if ctx.remote_payload is None else ctx.remote_payload,
        counter=defaults.counter if ctx.remote_counter is None else ctx.remote_counter,
    )
    instance = _DirectRegion(ctx, plan)
    resources = worker._building_run_resources
    registry = worker._region_instance_registry
    registry.track(instance, resources)
    try:
        with registry._delegated_allocate_dispatch(
            registry=ctx.registry, expected_registry_epoch=ctx.registry.registry_epoch
        ) as (session, transaction):
            instance._bind_delegated_identity(session, transaction, plan.provider.path.encode())
            instance.open(ctx, plan, route)
        if resources is not None:
            resources.requires_ordered_cleanup = True
        return instance
    except BaseException as exc:
        instance._abort_materialization(exc)
        registry._settle(instance)
        raise
