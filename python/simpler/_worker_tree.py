# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared placement for Worker trees."""

from __future__ import annotations

import socket
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from ipaddress import IPv4Address
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .worker_spec import WorkerSpec, WorkerTopology


def _snapshot_settings(settings: Mapping[str, object]) -> Mapping[str, object]:
    from ._runtime_env import RuntimeEnvFields  # noqa: PLC0415
    from .startup_preparation import NodeStartupHook, normalize_startup_artifacts  # noqa: PLC0415

    def freeze(value: object) -> object:
        if value is None or type(value) in (bool, int, float, str, bytes, NodeStartupHook, RuntimeEnvFields):
            return value
        if isinstance(value, Mapping):
            return MappingProxyType({key: freeze(item) for key, item in value.items()})
        if isinstance(value, (list, tuple)):
            return tuple(freeze(item) for item in value)
        raise TypeError(f"unsupported Worker setting type: {type(value).__name__}")

    return MappingProxyType(
        {
            name: normalize_startup_artifacts(value) if name == "startup_artifacts" else freeze(value)
            for name, value in settings.items()
        }
    )


@dataclass(frozen=True)
class WorkerPlan:
    """A view of a subtree with one shared snapshot of the root settings."""

    topology: WorkerTopology
    settings: Mapping[str, object]

    @classmethod
    def resolve(cls, spec: WorkerSpec, settings: Mapping[str, object]) -> WorkerPlan:
        return cls(spec.resolve(), _snapshot_settings(settings))

    @property
    def children(self) -> tuple[WorkerPlan, ...]:
        return tuple(WorkerPlan(child, self.settings) for child in self.topology.children)


def _source_address(peer: str) -> str | None:
    """Ask the kernel for the route's source address without sending a packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect((peer, 9))
        except OSError:
            return None
        return str(probe.getsockname()[0])


def resolve_hosts(
    addresses: Iterable[str | None], root: str | None = None, *, field: str = "host"
) -> tuple[str, dict[str, str]]:
    """Select a single local source and map local interface aliases to it."""
    routes = {
        ip: _source_address(ip)
        for ip in dict.fromkeys(addresses)
        if ip is not None and ip != root and not IPv4Address(ip).is_loopback
    }
    if root is None:
        sources = {source for ip, source in routes.items() if ip != source}
        if None in sources:
            raise ValueError(f"cannot select a route to every remote host. Set {field} explicitly")
        if len(sources) > 1:
            raise ValueError(f"remote hosts use different local addresses. Set {field} explicitly")
        root = next(iter(sources), None) or "127.0.0.1"
    return root, {ip: root if source == ip else ip for ip, source in routes.items()}
