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

import math
import socket
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .worker_spec import WorkerSpec, WorkerTopology


LaunchMode = Literal["local", "mpi", "default_mpi"]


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
    settings: Mapping[str, Any]
    spec: WorkerSpec | None = None

    @classmethod
    def resolve(cls, spec: WorkerSpec, settings: Mapping[str, object]) -> WorkerPlan:
        return cls(spec._resolve(local_root=True), _snapshot_settings(settings), spec)

    @classmethod
    def from_topology(cls, topology: WorkerTopology, settings: Mapping[str, object]) -> WorkerPlan:
        """An attached MPI executor's placement is fixed by its supervisor."""
        return cls(topology, _snapshot_settings(settings))

    @property
    def children(self) -> tuple[WorkerPlan, ...]:
        return tuple(
            WorkerPlan(child, self.settings, self.spec.children[i] if self.spec else None)
            for i, child in enumerate(self.topology.children)
        )

    @property
    def child_id(self) -> int:
        """Logical ID within a parent. Only the application root has no ID."""
        assert self.topology.worker_id is not None
        return self.topology.worker_id

    def _slots(self, kind: str) -> tuple[WorkerPlan, ...]:
        """MPI fixes its own slots. New trees allocate slots by logical ID within each kind."""
        children = (child for child in self.children if child.topology.kind == kind)
        return tuple(
            sorted(children, key=lambda child: child.child_id if child.topology._slot is None else child.topology._slot)
        )

    @property
    def workers(self) -> tuple[WorkerPlan, ...]:
        return self._slots("worker")

    @property
    def subworkers(self) -> tuple[WorkerPlan, ...]:
        return self._slots("sub")


def default_l3_mpi(platform: str, runtime: str) -> bool:
    from .mpi_direct_topology import supports_direct_mpi  # noqa: PLC0415

    return sys.platform == "linux" and platform in ("a2a3", "a2a3sim") and supports_direct_mpi(platform, runtime)


def _descendants(root: WorkerTopology) -> Iterator[WorkerTopology]:
    for child in root.children:
        yield child
        yield from _descendants(child)


def _select_launch_mode(plan: WorkerPlan, transport: str, platform_declared: bool) -> LaunchMode:
    root, settings = plan.topology, plan.settings
    if transport not in ("auto", "mpi", "mailbox"):
        raise ValueError("transport must be 'auto', 'mpi' or 'mailbox'")
    preparation = bool(settings.get("startup_hook") or settings.get("startup_artifacts"))
    interpreter = settings.get("mpi_python_executable") is not None
    if root.level == 2:
        if transport != "auto" or preparation or interpreter:
            raise ValueError("a standalone L2 has no child transport and requires transport='auto'")
        return "local"
    if preparation and not any(child.level >= 3 for child in root.workers):
        raise ValueError("startup_hook and startup_artifacts require a non-root Direct MPI scheduler")
    remote = any(child.host != root.host for child in _descendants(root))
    if remote or preparation or interpreter:
        if transport == "mailbox":
            raise ValueError("cross-host placement, startup preparation and mpi_python_executable require MPI")
        return "mpi"
    if transport == "auto":
        # Only standalone L3s use the platform default. A CPU pool opts in
        # by declaring its platform, and nested schedulers follow the root.
        if (
            root.level == 3
            and (root.workers or (platform_declared and root.subworkers))
            and default_l3_mpi(settings["platform"], settings["runtime"])
        ):
            return "default_mpi"
        return "local"
    return "mpi" if transport == "mpi" else "local"


def validate_heap_ring_size(size: object) -> None:
    """The native Worker takes a uint64 byte count. Zero disables the shared heap."""
    if size is not None and (type(size) is not int or not 0 <= size < 2**64):
        raise ValueError("heap_ring_size must be a non-negative uint64 byte count")


def resolve_launch_plan(spec: WorkerSpec, config: dict[str, Any]) -> tuple[WorkerPlan, LaunchMode]:
    """Resolve one root declaration and choose the transport for every edge."""
    from simpler_setup.platform_info import parse_platform  # noqa: PLC0415

    from .mpi_direct_topology import direct_mpi_comm_profile, supports_direct_mpi  # noqa: PLC0415
    from .startup_preparation import NodeStartupHook  # noqa: PLC0415

    conflicts = config.keys() & {
        "name",
        "kind",
        "worker_id",
        "host",
        "children",
        "level",
        "device_ips",
        "subworker_ids",
        "subworker_ips",
        "deployment",
        "device_id",
        "device_ids",
        "global_device_rank",
        "global_device_ranks",
        "remote_devices",
        "controller_host",
        "l2_transport",
        "num_sub_workers",
        "subworkers",
        "remote_session_timeout_s",
    }
    if conflicts:
        raise TypeError(f"unexpected Worker arguments with WorkerSpec: {sorted(conflicts)}")
    validate_heap_ring_size(config.get("heap_ring_size"))
    platform_declared = "platform" in config
    platform = config.setdefault("platform", "a2a3")
    runtime = config.setdefault("runtime", "tensormap_and_ringbuffer")
    parse_platform(platform)
    if not isinstance(runtime, str) or not runtime.strip():
        raise ValueError("runtime must be a non-empty string")
    if config.get("comm_profile") is None:
        config["comm_profile"] = direct_mpi_comm_profile(platform)
    if config.get("collect_across_runs") is None:
        config["collect_across_runs"] = False
    if not isinstance(config["collect_across_runs"], bool):
        raise TypeError("collect_across_runs must be a bool")
    if config.get("startup_hook") is not None and not isinstance(config["startup_hook"], NodeStartupHook):
        raise TypeError("startup_hook must be a NodeStartupHook")
    config.setdefault("startup_timeout_s", 120.0)
    config.setdefault("session_timeout_s", 30.0)
    for name in (
        "startup_timeout_s",
        "session_timeout_s",
        "health_timeout_s",
        "heartbeat_interval_s",
        "py_control_timeout_s",
    ):
        if name not in config or (name == "health_timeout_s" and config[name] is None):
            continue
        value = config[name]
        if type(value) not in (int, float) or not (value > 0 and math.isfinite(value)):
            raise ValueError(f"Worker {name} must be a positive finite number of seconds")
    health_timeout = config.get("health_timeout_s") or config["session_timeout_s"]
    if config.get("heartbeat_interval_s", 0) >= health_timeout:
        raise ValueError("heartbeat_interval_s must be shorter than the effective health_timeout_s")
    plan = WorkerPlan.resolve(spec, config)
    mode = _select_launch_mode(plan, config.get("transport", "auto"), platform_declared)
    if mode != "local":
        if not supports_direct_mpi(platform, runtime):
            raise ValueError(f"Direct MPI does not support {platform}/{runtime}")
        if config["comm_profile"] != direct_mpi_comm_profile(platform):
            raise ValueError("Worker.comm_profile does not match the MPI deployment platform")
    return plan, mode


def _source_address(peer: str, field: str) -> str:
    """Ask the kernel for the route's source address without sending a packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect((peer, 9))
        except OSError as exc:
            raise ValueError(f"cannot select a route to {peer}. Set {field} explicitly") from exc
        return str(probe.getsockname()[0])


def local_worker_ips(hosts: set[str]) -> set[str]:
    """A route to a local secondary address may use the primary address as its source."""
    if not hosts:
        return set()
    from _task_interface import _local_ipv4_addresses  # noqa: PLC0415

    return hosts.intersection(_local_ipv4_addresses())


def validate_local_ips(ips: set[str]) -> None:
    if len(ips) > 1:
        raise ValueError(
            f"Worker tree uses multiple local IP addresses ({', '.join(sorted(ips))}). "
            "Use one IP address per physical host and omit host on same-host children."
        )


def resolve_hosts(
    addresses: Iterable[str | None], root: str | None = None, *, field: str = "host"
) -> tuple[str, set[str]]:
    """Return the root address and the declared addresses assigned to this machine."""
    declared = {ip for ip in addresses if ip is not None}
    local = local_worker_ips(declared)
    if root is not None:
        return root, local
    remote = declared - local
    if not remote:
        validate_local_ips(local)
        return next(iter(local), "127.0.0.1"), local
    sources = {_source_address(ip, field) for ip in remote}
    if len(sources) > 1:
        raise ValueError(f"remote hosts use different local addresses. Set {field} explicitly")
    return sources.pop(), local
