# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validated static topology for direct-MPI Worker trees."""

from __future__ import annotations

import ipaddress
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import count, groupby, islice
from pathlib import Path
from typing import Any

from ._comm_profiles import FABRIC_PROFILE_BY_PLATFORM, GLOBAL_DOMAIN_PROFILE_SIM
from ._runtime_env import RuntimeEnvFields, a2a3_cleanup_timeout_s, unpack_runtime_env
from ._worker_tree import WorkerPlan, validate_heap_ring_size
from .remote_l3_limits import MAX_FRAME_BYTES
from .worker_spec import WorkerTopology


def supports_direct_mpi(platform: str, runtime: str) -> bool:
    return platform in ("a2a3", "a2a3sim", "a5", "a5sim") and runtime in (
        "tensormap_and_ringbuffer",
        "host_build_graph",
    )


def direct_mpi_comm_profile(platform: str, config: Mapping[str, Any] | None = None) -> str:
    profile = FABRIC_PROFILE_BY_PLATFORM.get(platform, GLOBAL_DOMAIN_PROFILE_SIM)
    if config is not None and config.get("comm_profile", profile) != profile:
        raise ValueError(f"Direct MPI on {platform!r} requires Worker.comm_profile={profile!r} or omitting it")
    return profile


def supports_mpi_l2_host_none(platform: str, runtime: str) -> bool:
    return runtime == "host_build_graph" and supports_direct_mpi(platform, runtime)


def _normalize_device_ips(device_ips: Sequence[str | None] | None, count: int) -> tuple[str | None, ...]:
    if device_ips is None:
        return (None,) * count
    if isinstance(device_ips, str) or len(device_ips) != count:
        raise ValueError("device_ips must have the same length as device_ids")
    return tuple(str(ipaddress.IPv4Address(ip)) if ip is not None else None for ip in device_ips)


def _subworker_count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("num_sub_workers must be a non-negative integer")
    return value


def _subworker_placement(
    ids: Sequence[int] | None, ips: Sequence[str | None] | None, config: Mapping[str, Any]
) -> tuple[tuple[int, str | None], ...]:
    """Pair public IDs with addresses before MPI groups ranks by host."""
    if ids is None:
        if ips is not None:
            raise ValueError("subworker_ips requires subworker_ids")
        return ()
    if "num_sub_workers" in config:
        raise ValueError("subworker_ids and num_sub_workers are mutually exclusive")
    if (
        not isinstance(ids, Sequence)
        or isinstance(ids, (str, bytes))
        or not ids
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("subworker_ids must be a non-empty sequence of unique non-negative integers")
    if ips is None:
        return tuple((i, None) for i in ids)
    if not isinstance(ips, Sequence) or isinstance(ips, (str, bytes)) or len(ips) != len(ids):
        raise ValueError("subworker_ips must have one address per entry in subworker_ids")
    if any(ip is not None and not isinstance(ip, str) for ip in ips):
        raise ValueError("subworker_ips must contain IPv4 strings or None")
    try:
        return tuple((i, str(ipaddress.IPv4Address(ip)) if ip is not None else None) for i, ip in zip(ids, ips))
    except ipaddress.AddressValueError as exc:
        raise ValueError(f"invalid subworker_ips: {exc}") from exc


def _cpu_rank(
    host: str, parent_rank: int, worker_id: int, platform: str, subworker_id: int | None = None
) -> dict[str, Any]:
    return {
        "worker_id": worker_id,
        "subworker_id": subworker_id,
        "level": 0,
        "parent_rank": parent_rank,
        "host": host,
        "platform": platform,
        "runtime": "python",
    }


def expand_l4_mpi_topology(
    data: dict[str, Any], *, host_workers: Sequence[dict[str, Any]] = ()
) -> tuple[dict[str, Any], dict[int, int]]:
    """Expand compact L4 placements and return the original-to-expanded rank map."""
    sources = data.get("executor_ranks", ())
    original = {0: 0, **{int(spec["rank"]): int(spec["rank"]) for spec in sources}}
    if (
        int(data.get("controller_level", 4)) != 4
        or any(int(spec.get("level", 3)) != 3 for spec in sources)
        or not (
            data.get("num_sub_workers", 0)
            or any(spec.get("device_ids") or spec.get("num_sub_workers") or "subworker_ids" in spec for spec in sources)
        )
    ):
        return data, original
    # Reuse the compact topology's validation and its allocation of logical device ranks.
    # Physical device ids can repeat in one compact L3 when their IPs differ, so allocate
    # the logical ranks with placeholder device ids before expanding the actual placement.
    compact_specs = []
    placements = []
    for source in sources:
        compact_spec = {**source, "device_ids": list(range(len(source.get("device_ids", ()))))}
        compact_spec.pop("device_ips", None)
        subworkers = _subworker_placement(
            compact_spec.pop("subworker_ids", None), compact_spec.pop("subworker_ips", None), source
        )
        if subworkers:
            compact_spec["num_sub_workers"] = len(subworkers)
        placements.append(subworkers)
        compact_specs.append(compact_spec)
    compact = MpiDirectTopology.from_dict({**data, "executor_ranks": compact_specs}, require_grouped_hosts=False)
    by_host: dict[str, list[tuple[dict[str, Any], int]]] = {
        compact.controller_host: [
            (
                _cpu_rank(
                    compact.controller_host,
                    0,
                    len(sources) + len(host_workers) + i,
                    data.get("controller_platform", "cpu"),
                ),
                0,
            )
            for i in range(_subworker_count(data.get("num_sub_workers", 0)))
        ]
    }
    for worker in host_workers:
        by_host.setdefault(worker["host"], []).append((worker, 0))
    for spec, source, subworkers in zip(compact.executors, sources, placements):
        parent = spec.to_dict()
        parent["device_ids"] = []
        parent["global_device_ranks"] = []
        parent["num_sub_workers"] = 0
        by_host.setdefault(spec.host, []).append((parent, spec.rank))
        devices = source.get("device_ids", ())
        ips = _normalize_device_ips(source.get("device_ips"), len(devices))
        for index in range(spec.num_sub_workers):
            sub_id, ip = subworkers[index] if subworkers else (None, None)
            host = spec.host if ip is None or _is_loopback_host(ip) else ip
            cpu = _cpu_rank(host, spec.rank, len(devices) + index, spec.platform, sub_id)
            by_host.setdefault(host, []).append((cpu, spec.rank))
        for worker_id, (device, ip, device_rank) in enumerate(zip(devices, ips, spec.global_device_ranks)):
            if type(device) is not int or not 0 <= device < 2**31:
                raise ValueError("device_ids must contain non-negative int32 values")
            host = spec.host if ip is None or _is_loopback_host(ip) else ip
            child = replace(
                spec,
                worker_id=worker_id,
                name=None,
                logical_id=None,
                declaration_index=None,
                level=2,
                num_sub_workers=0,
                host=host,
                parent_rank=spec.rank,
                device_ids=(device,),
                global_device_ranks=(device_rank,),
            ).to_dict()
            by_host.setdefault(host, []).append((child, spec.rank))
    ordered = [entry for group in by_host.values() for entry in group]
    rank_map = {
        0: 0,
        **{source_rank: rank for rank, (record, source_rank) in enumerate(ordered, 1) if record["level"] == 3},
    }
    return {
        **{key: value for key, value in data.items() if key != "num_sub_workers"},
        "executor_ranks": [
            {**record, "rank": rank, "parent_rank": 0 if record["level"] == 3 else rank_map[parent]}
            for rank, (record, parent) in enumerate(ordered, 1)
        ],
    }, rank_map


def _l4_controller_platform(default: str, child_platforms: set[str]) -> str:
    if not child_platforms.intersection(("a5", "a5sim")):
        return default
    if len(child_platforms) != 1:
        raise ValueError("all children of an A5 L4 deployment must share one platform")
    (platform,) = child_platforms
    return platform


def _l4_default_runtime(platform: str, runtime: str) -> str:
    # A2/A3 deployments select HBG per child and otherwise use tensor-ring.
    return runtime if platform in ("a5", "a5sim") else "tensormap_and_ringbuffer"


def build_l4_mpi_topology(
    deployment: Mapping[str, Any],
    *,
    num_sub_workers: int = 0,
    subworkers: Sequence[tuple[int, str | None]] = (),
    platform: str | None = None,
    runtime: str = "tensormap_and_ringbuffer",
) -> dict[str, Any]:
    """Convert a Worker deployment into a rank tree in child declaration order."""
    if not isinstance(deployment, Mapping) or deployment.keys() - {"controller_host", "children"}:
        raise ValueError("L4 deployment requires controller_host and children")
    root = str(ipaddress.IPv4Address(deployment.get("controller_host", "127.0.0.1")))
    children = deployment.get("children")
    if not isinstance(children, Sequence) or isinstance(children, (str, bytes)) or not children:
        raise ValueError("L4 deployment children must be a non-empty sequence")

    host_workers = []
    executors = []
    default_platform = platform or "a2a3"
    child_fields = {
        "role",
        "host",
        "device_ids",
        "device_ips",
        "subworker_ids",
        "subworker_ips",
        "platform",
        "runtime",
        "global_device_ranks",
        "collect_across_runs",
        "num_sub_workers",
    }
    for worker_id, child in enumerate(children):
        if not isinstance(child, Mapping) or child.keys() - child_fields:
            raise ValueError(f"invalid L3 deployment for worker_id {worker_id}")
        host = str(ipaddress.IPv4Address(child.get("host", root)))
        if _is_loopback_host(host):
            host = root
        role = child.get("role", "worker")
        child_platform = child.get("platform", default_platform)
        if platform and child_platform != platform:
            raise ValueError("L4 deployment children must match the parent platform")
        child_runtime = child.get("runtime", _l4_default_runtime(child_platform, runtime))
        if not supports_direct_mpi(child_platform, child_runtime):
            raise ValueError(f"unsupported Direct MPI platform {child_platform!r} with runtime {child_runtime!r}")
        if role == "subworker":
            if child.keys() - {"role", "host", "platform"}:
                raise ValueError("a Host subworker cannot own devices or children")
            host_workers.append(_cpu_rank(host, 0, worker_id, child_platform))
            continue
        if role != "worker" or host_workers:
            raise ValueError("expected worker role before all subworker children")
        devices = child.get("device_ids", ())
        child_subworkers = _subworker_count(child.get("num_sub_workers", 0))
        if (
            not isinstance(devices, Sequence)
            or isinstance(devices, (str, bytes))
            or not (devices or child_subworkers or child.get("subworker_ids") is not None)
        ):
            raise ValueError(f"L3 worker_id {worker_id} requires non-empty device_ids or Python subworkers")
        executors.append(
            {
                **{key: value for key, value in child.items() if key != "role"},
                "rank": worker_id + 1,
                "worker_id": worker_id,
                "host": host,
                "platform": child_platform,
                "runtime": child_runtime,
                "device_ids": list(devices),
                "comm_profile": direct_mpi_comm_profile(child_platform),
            }
        )
    if subworkers and (host_workers or num_sub_workers):
        raise ValueError("subworker_ids cannot be combined with role='subworker' or num_sub_workers on the same L4")
    controller_platform = _l4_controller_platform(
        default_platform, {node["platform"] for node in (*executors, *host_workers)}
    )
    if host_workers and not any(node["device_ids"] for node in executors):
        raise ValueError("L4 Host subworkers require a compute child with devices")
    for slot, (sub_id, ip) in enumerate(subworkers, start=len(executors)):
        host = root if ip is None or _is_loopback_host(ip) else ip
        host_workers.append(_cpu_rank(host, 0, slot, controller_platform, sub_id))
    expanded, _ = expand_l4_mpi_topology(
        {
            "controller_host": root,
            "controller_platform": controller_platform,
            "controller_runtime": _l4_default_runtime(controller_platform, runtime),
            "controller_comm_profile": direct_mpi_comm_profile(controller_platform),
            "executor_ranks": executors,
            "num_sub_workers": _subworker_count(num_sub_workers),
        },
        host_workers=host_workers,
    )
    return expanded


def build_l3_mpi_topology(
    controller_host: str,
    placement: Sequence[tuple[str, int]],
    *,
    platform: str,
    comm_profile: str,
    runtime: str = "tensormap_and_ringbuffer",
    global_device_ranks: Sequence[int] = (),
    num_sub_workers: int = 0,
    subworkers: Sequence[tuple[int, str]] = (),
) -> dict[str, Any]:
    """Group MPI ranks by host while preserving the input order of logical workers."""
    num_sub_workers = _subworker_count(num_sub_workers)
    if not (placement or num_sub_workers or subworkers):
        raise ValueError("Direct MPI requires at least one L2 device or Python subworker")
    if len(set(placement)) != len(placement):
        raise ValueError("a host/device pair may appear only once")
    if global_device_ranks and len(global_device_ranks) != len(placement):
        raise ValueError("global_device_ranks must match device_ids length")
    ranks = tuple(global_device_ranks) or tuple(range(len(placement)))
    if any(type(rank) is not int or rank < 0 for rank in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("global_device_ranks must contain unique non-negative integers")
    by_host: dict[str, list[dict[str, Any]]] = {controller_host: []}
    for worker_id, (host, device) in enumerate(placement):
        by_host.setdefault(host, []).append(
            {
                "parent_rank": 0,
                "worker_id": worker_id,
                "level": 2,
                "host": host,
                "platform": platform,
                "runtime": runtime,
                "comm_profile": comm_profile,
                "device_ids": [device],
                "global_device_ranks": [ranks[worker_id]],
            }
        )
    if subworkers and num_sub_workers:
        raise ValueError("subworker_ids and num_sub_workers are mutually exclusive")
    for index in range(len(subworkers) or num_sub_workers):
        sub_id, host = subworkers[index] if subworkers else (None, controller_host)
        by_host.setdefault(host, []).append(_cpu_rank(host, 0, len(placement) + index, platform, sub_id))
    grouped = (record for records in by_host.values() for record in records)
    return {
        "controller_level": 3,
        "controller_host": controller_host,
        "controller_platform": platform,
        "controller_runtime": runtime,
        "controller_comm_profile": comm_profile,
        "executor_ranks": [{**record, "rank": rank} for rank, record in enumerate(grouped, 1)],
    }


def mpi_deployment(plan: WorkerPlan) -> dict[str, Any]:
    """Assign host-grouped ranks while keeping each parent's native and public child IDs."""
    root, settings = plan.topology, plan.settings
    health_timeout = settings.get("health_timeout_s") or settings["session_timeout_s"]
    platform = settings["platform"]
    groups: dict[str, list[tuple[WorkerTopology, WorkerTopology, dict[str, Any]]]] = {root.host: []}

    def visit(parent: WorkerPlan) -> None:
        if not parent.topology.children:
            raise ValueError("MPI schedulers must declare children or subworkers")
        positions = {node: i for i, node in enumerate(parent.topology.children)}
        for slot, child in enumerate((*parent.workers, *parent.subworkers)):
            node = child.topology
            if node.kind == "sub":
                record = _cpu_rank(node.host, 0, slot, platform, child.child_id)
            else:
                record = {
                    "worker_id": slot,
                    "logical_id": child.child_id,
                    "level": node.level,
                    "host": node.host,
                    "platform": platform,
                    "runtime": settings["runtime"],
                    "comm_profile": settings["comm_profile"],
                    "collect_across_runs": settings["collect_across_runs"],
                }
                if node.level == 2:
                    record.update(device_ids=[node.device_id], global_device_ranks=[node.global_device_rank])
            record.update(name=node.name, declaration_index=positions[node])
            groups.setdefault(node.host, []).append((parent.topology, node, record))
            if node.kind == "worker" and node.level >= 3:
                visit(child)

    visit(plan)
    ordered = [item for group in groups.values() for item in group]
    ranks = {node: rank for rank, (_, node, _) in enumerate(ordered, 1)}
    ranks[root] = 0
    deployment = {
        "controller_level": root.level,
        "controller_host": root.host,
        "controller_name": root.name,
        "controller_platform": platform,
        "controller_runtime": settings["runtime"],
        "controller_disable_pgo": settings.get("disable_pgo", False),
        "controller_comm_profile": settings["comm_profile"],
        "heap_ring_size": settings.get("heap_ring_size"),
        "collect_across_runs": settings["collect_across_runs"],
        "startup_timeout_s": settings["startup_timeout_s"],
        "session_timeout_s": settings["session_timeout_s"],
        "py_control_timeout_s": settings.get("py_control_timeout_s"),
        "health_timeout_s": settings.get("health_timeout_s"),
        "heartbeat_interval_s": settings.get("heartbeat_interval_s", min(1.0, health_timeout / 2)),
        "executor_ranks": [
            {**record, "rank": ranks[node], "parent_rank": ranks[parent]} for parent, node, record in ordered
        ],
    }
    hook = settings.get("startup_hook")
    artifacts = settings.get("startup_artifacts", ())
    if hook or artifacts:
        deployment["scheduler_startup"] = {
            "startup_hook": hook.to_manifest() if hook else None,
            "startup_artifacts": [artifact.to_manifest() for artifact in artifacts],
        }
    return deployment


def _check_name(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("MPI worker name must be a non-empty string")


def _positive_finite(value: Any, field: str) -> float:
    result = float(value)
    if not (result > 0.0 and math.isfinite(result)):
        raise ValueError(f"{field} must be a positive finite number")
    return result


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class MpiDirectExecutorSpec:
    rank: int
    worker_id: int
    host: str
    platform: str
    runtime: str
    device_ids: tuple[int, ...]
    num_sub_workers: int
    comm_profile: str
    global_device_ranks: tuple[int, ...]
    level: int = 3
    parent_rank: int = 0
    collect_across_runs: bool = False
    subworker_id: int | None = None
    runtime_env: RuntimeEnvFields | None = None
    logical_id: int | None = None
    name: str | None = None
    declaration_index: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectExecutorSpec:
        if unsupported := data.keys() & {"enable_sdma", "disable_pgo"}:
            raise ValueError(f"executor does not accept {min(unsupported)}")
        for field in ("device_ips", "subworker_ips", "subworker_ids"):
            if field in data:
                raise ValueError(
                    f"executor rank {data['rank']} has {field} outside compact L4 expansion. "
                    "Use host for explicit rank placement."
                )
        runtime_env = unpack_runtime_env(data.get("runtime_env"))
        spec = cls(
            runtime_env=RuntimeEnvFields.from_env(runtime_env) if runtime_env is not None else None,
            collect_across_runs=data.get("collect_across_runs", False),
            level=int(data.get("level", 3)),
            parent_rank=int(data.get("parent_rank", 0)),
            rank=int(data["rank"]),
            worker_id=int(data["worker_id"]),
            subworker_id=data.get("subworker_id"),
            logical_id=data.get("logical_id"),
            name=data.get("name"),
            declaration_index=data.get("declaration_index"),
            host=str(data["host"]),
            platform=str(data["platform"]),
            runtime=str(data.get("runtime", "tensormap_and_ringbuffer")),
            device_ids=tuple(int(item) for item in data.get("device_ids", ())),
            num_sub_workers=int(data.get("num_sub_workers", 0)),
            comm_profile=str(data.get("comm_profile", "sim")),
            global_device_ranks=tuple(int(item) for item in data.get("global_device_ranks", ())),
        )
        if type(spec.collect_across_runs) is not bool:
            raise ValueError("executor collect_across_runs must be a boolean")
        if spec.rank <= 0:
            raise ValueError("executor rank must be positive; rank 0 is the controller")
        spec._validate_identity()
        if spec.level not in (0, 2, 3, 4, 5) or spec.parent_rank < 0:
            raise ValueError("executor must be a CPU SubWorker or L2 through L5 with a non-negative parent rank")
        if spec.level == 0 and (
            spec.platform not in ("cpu", "a2a3", "a2a3sim", "a5", "a5sim")
            or spec.runtime != "python"
            or spec.runtime_env is not None
            or spec.device_ids
            or spec.num_sub_workers
        ):
            raise ValueError("a CPU SubWorker cannot own devices, children or runtime_env")
        if spec.level == 2 and (len(spec.device_ids) != 1 or spec.num_sub_workers):
            raise ValueError("an MPI L2 executor must own one device and no children")
        if not spec.host or not spec.platform or not spec.runtime or not spec.comm_profile:
            raise ValueError("executor host, platform, runtime, and comm_profile must be non-empty")
        if spec.num_sub_workers < 0:
            raise ValueError("executor num_sub_workers must be non-negative")
        if len(set(spec.device_ids)) != len(spec.device_ids) or any(device < 0 for device in spec.device_ids):
            raise ValueError("executor device_ids must be unique and non-negative")
        if spec.global_device_ranks and len(spec.global_device_ranks) != len(spec.device_ids):
            raise ValueError("executor global_device_ranks must match device_ids length")
        if len(set(spec.global_device_ranks)) != len(spec.global_device_ranks) or any(
            rank < 0 for rank in spec.global_device_ranks
        ):
            raise ValueError("executor global_device_ranks must be unique and non-negative")
        return spec

    def _validate_identity(self) -> None:
        if self.worker_id < 0:
            raise ValueError("executor worker_id must be non-negative")
        if self.subworker_id is not None and (
            self.level != 0 or type(self.subworker_id) is not int or self.subworker_id < 0
        ):
            raise ValueError("subworker_id must be a non-negative integer on a CPU SubWorker")
        _check_name(self.name)
        if self.logical_id is not None and (
            self.level == 0 or type(self.logical_id) is not int or not 0 <= self.logical_id < 2**31
        ):
            raise ValueError("logical_id must be a non-negative int32 on a Worker")

    @property
    def role(self) -> str:
        return "SUB" if self.level == 0 else f"L{self.level}"

    @property
    def public_worker_id(self) -> int:
        """Use the declared ID in diagnostics and the dense worker_id for transport."""
        key = self.subworker_id if self.level == 0 else self.logical_id
        return self.worker_id if key is None else key

    @property
    def declaration_order(self) -> int:
        return self.worker_id if self.declaration_index is None else self.declaration_index

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "device_ids": list(self.device_ids),
            "global_device_ranks": list(self.global_device_ranks),
        }


@dataclass(frozen=True)
class MpiDirectTopology:
    controller_rank: int
    controller_host: str
    executors: tuple[MpiDirectExecutorSpec, ...]
    startup_timeout_s: float
    session_timeout_s: float
    heartbeat_interval_s: float
    max_pending_frame_bytes: int
    launcher_args: tuple[str, ...]
    health_timeout_s: float | None = None
    py_control_timeout_s: float | None = None
    controller_level: int = 4
    controller_platform: str = ""
    controller_runtime: str = "tensormap_and_ringbuffer"
    controller_comm_profile: str = "sim"
    controller_name: str | None = None
    heap_ring_size: int | None = None
    collect_across_runs: bool = False
    controller_disable_pgo: bool = False

    @property
    def effective_health_timeout_s(self) -> float:
        return self.session_timeout_s if self.health_timeout_s is None else self.health_timeout_s

    @property
    def has_a2a3_devices(self) -> bool:
        return any(spec.platform == "a2a3" and spec.device_ids for spec in self.executors)

    @property
    def failure_cleanup_timeout_s(self) -> float:
        if self.has_a2a3_devices:
            return max(self.session_timeout_s, a2a3_cleanup_timeout_s())
        return self.session_timeout_s

    @property
    def world_size(self) -> int:
        return 1 + len(self.executors)

    @property
    def hosts(self) -> tuple[str, ...]:
        return (self.controller_host,) + tuple(spec.host for spec in self.executors)

    def executor_for_rank(self, rank: int) -> MpiDirectExecutorSpec:
        if rank <= 0 or rank >= self.world_size:
            raise ValueError(f"MPI rank {rank} is outside executor range")
        spec = self.executors[rank - 1]
        if spec.rank != rank:
            raise RuntimeError("executor table is not rank ordered")
        return spec

    def deployment_host(self, rank: int) -> str:
        host = self.controller_host if rank == 0 else self.executor_for_rank(rank).host
        return self.controller_host if _is_loopback_host(host) else host

    def supports_host_map(self, spec: MpiDirectExecutorSpec) -> bool:
        return (
            spec.level == 2
            and spec.platform in ("a2a3", "a5")
            and spec.runtime == "tensormap_and_ringbuffer"
            and self.deployment_host(spec.rank) == self.deployment_host(spec.parent_rank)
        )

    def children_of(self, rank: int) -> tuple[MpiDirectExecutorSpec, ...]:
        return tuple(
            sorted((spec for spec in self.executors if spec.parent_rank == rank), key=lambda spec: spec.worker_id)
        )

    def worker_path(self, rank: int) -> str:
        if rank == 0:
            return f"L{self.controller_level}"
        spec = self.executor_for_rank(rank)
        return f"{self.worker_path(spec.parent_rank)}/L{spec.level}[{spec.public_worker_id}]"

    def device_members(self, executor: MpiDirectExecutorSpec) -> tuple[tuple[int, str, int], ...]:
        """Return (device id, host, global device rank) in logical worker order."""
        if executor.device_ids:
            return tuple(
                (device, executor.host, rank) for device, rank in zip(executor.device_ids, executor.global_device_ranks)
            )
        return tuple(
            member
            for child in self.children_of(executor.rank)
            if child.level != 0
            for member in self.device_members(child)
        )

    @property
    def uses_direct_l2(self) -> bool:
        return any(spec.level == 2 for spec in self.executors)

    @property
    def uses_native_progress(self) -> bool:
        return self.uses_direct_l2 or any(spec.level == 0 for spec in self.executors)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, require_grouped_hosts: bool = True) -> MpiDirectTopology:
        if "controller_device_ids" in data:
            raise ValueError("declare every L2 device in executor_ranks for a Direct MPI L3 controller")
        parsed = tuple(MpiDirectExecutorSpec.from_dict(item) for item in data.get("executor_ranks", ()))
        explicit = {rank for spec in parsed for rank in spec.global_device_ranks}
        available_ranks = (rank for rank in count() if rank not in explicit)
        executors = tuple(
            replace(
                spec,
                global_device_ranks=spec.global_device_ranks or tuple(islice(available_ranks, len(spec.device_ids))),
            )
            for spec in parsed
        )
        topology = cls(
            controller_rank=int(data.get("controller_rank", 0)),
            controller_name=data.get("controller_name"),
            heap_ring_size=data.get("heap_ring_size"),
            collect_across_runs=data.get("collect_across_runs", False),
            controller_host=str(data.get("controller_host", "localhost")),
            controller_level=int(data.get("controller_level", 4)),
            controller_disable_pgo=data.get("controller_disable_pgo", False),
            controller_platform=str(data.get("controller_platform", "")),
            controller_runtime=str(data.get("controller_runtime", "tensormap_and_ringbuffer")),
            controller_comm_profile=str(data.get("controller_comm_profile", "sim")),
            executors=executors,
            startup_timeout_s=_positive_finite(data.get("startup_timeout_s", 60.0), "startup_timeout_s"),
            session_timeout_s=_positive_finite(data.get("session_timeout_s", 30.0), "session_timeout_s"),
            py_control_timeout_s=(
                None
                if data.get("py_control_timeout_s") is None
                else _positive_finite(data["py_control_timeout_s"], "py_control_timeout_s")
            ),
            heartbeat_interval_s=_positive_finite(data.get("heartbeat_interval_s", 1.0), "heartbeat_interval_s"),
            max_pending_frame_bytes=int(data.get("max_pending_frame_bytes", 64 * 1024 * 1024)),
            launcher_args=tuple(str(arg) for arg in data.get("launcher_args", ())),
            health_timeout_s=(
                None
                if data.get("health_timeout_s") is None
                else _positive_finite(data["health_timeout_s"], "health_timeout_s")
            ),
        )
        topology.validate(require_grouped_hosts=require_grouped_hosts)
        return topology

    @classmethod
    def load(cls, path: str) -> MpiDirectTopology:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("MPI direct topology root must be an object")
        return cls.from_dict(data)

    def validate(self, *, require_grouped_hosts: bool = True) -> None:
        if self.controller_rank != 0:
            raise ValueError("direct MPI requires controller_rank=0")
        if not self.controller_host:
            raise ValueError("controller_host must be non-empty")
        if not self.executors:
            raise ValueError("executor_ranks must contain at least one executor")
        if len(set(self.hosts)) > 1 and _is_loopback_host(self.controller_host):
            raise ValueError(
                f"controller_host={self.controller_host!r} is a loopback address, but the topology spans multiple "
                "hosts; set controller_host to an address reachable from all MPI hosts"
            )
        host_groups = tuple(host for host, _ranks in groupby(self.hosts))
        if require_grouped_hosts and len(set(host_groups)) != len(host_groups):
            raise ValueError("topology hosts must be contiguous in rank order")
        if [spec.rank for spec in self.executors] != list(range(1, self.world_size)):
            raise ValueError("executor ranks must be dense and ordered from 1 to world_size-1")
        self._validate_worker_tree()
        if type(self.controller_disable_pgo) is not bool:
            raise ValueError("controller_disable_pgo must be a boolean")
        if self.controller_disable_pgo and (
            self.controller_platform not in ("a5", "a5sim")
            or self.controller_runtime != "host_build_graph"
            or any(
                spec.level and (spec.platform != self.controller_platform or spec.runtime != self.controller_runtime)
                for spec in self.executors
            )
        ):
            raise ValueError("controller_disable_pgo requires an A5 host_build_graph tree")
        all_global_ranks = [rank for spec in self.executors for rank in spec.global_device_ranks]
        if len(set(all_global_ranks)) != len(all_global_ranks):
            raise ValueError("global_device_ranks must be unique across all executors")
        if self.max_pending_frame_bytes < MAX_FRAME_BYTES:
            raise ValueError("max_pending_frame_bytes must fit one maximum SLR3 frame")
        health_timeout = _positive_finite(self.effective_health_timeout_s, "health_timeout_s")
        if self.heartbeat_interval_s >= health_timeout:
            raise ValueError("heartbeat_interval_s must be shorter than the effective health_timeout_s")

    def _validate_worker_tree(self) -> None:
        _check_name(self.controller_name)
        if type(self.collect_across_runs) is not bool:
            raise ValueError("controller collect_across_runs must be a boolean")
        validate_heap_ring_size(self.heap_ring_size)
        if not 3 <= self.controller_level <= 6:
            raise ValueError("direct MPI controller must be L3 through L6")
        if self.controller_level == 3 and not self.controller_platform:
            raise ValueError("an L3 controller requires controller_platform")
        for spec in self.executors:
            parent = self.executor_for_rank(spec.parent_rank) if spec.parent_rank else None
            parent_level = parent.level if parent else self.controller_level
            if spec.level == 0:
                if parent_level < 3:
                    raise ValueError(f"CPU SubWorker rank {spec.rank} requires a scheduler parent")
            elif spec.level >= self.controller_level or parent_level != spec.level + 1:
                raise ValueError(f"rank {spec.rank} requires a direct L{spec.level + 1} parent")
        for rank in (0, *(spec.rank for spec in self.executors if spec.level >= 3)):
            self._validate_children(rank)
        if self.uses_direct_l2:
            placements = [(spec.host, device) for spec in self.executors for device in spec.device_ids]
            if len(set(placements)) != len(placements):
                raise ValueError("a device has multiple L2 owners")

    def _validate_children(self, rank: int) -> None:
        children = self.children_of(rank)
        if [spec.worker_id for spec in children] != list(range(len(children))):
            raise ValueError("executor worker_ids must be dense and ordered within each parent")
        names = [child.name for child in children if child.name is not None]
        if len(names) != len(set(names)):
            raise ValueError(f"child names must be unique under rank {rank}")
        positions = [child.declaration_order for child in children]
        if any(type(i) is not int for i in positions) or sorted(positions) != list(range(len(children))):
            raise ValueError(f"declaration_index values must be unique and dense under rank {rank}")
        next_level_count = sum(spec.level != 0 for spec in children)
        if any(spec.level == 0 for spec in children[:next_level_count]):
            raise ValueError("NEXT_LEVEL worker_ids must precede CPU SubWorkers within each parent")
        if len({child.public_worker_id for child in children[:next_level_count]}) != next_level_count:
            raise ValueError(f"logical_ids must be unique among Worker children of rank {rank}")
        ids = [child.subworker_id for child in children[next_level_count:]]
        if any(i is not None for i in ids) and (None in ids or len(set(ids)) != len(ids)):
            raise ValueError("explicit subworker_ids must be unique and cover every SubWorker of the parent")
        if rank:
            parent = self.executor_for_rank(rank)
            if parent.level >= 4 and not children:
                raise ValueError(f"{parent.role} rank {rank} requires child ranks")
            if children or self.uses_direct_l2:
                if parent.num_sub_workers:
                    raise ValueError(
                        f"{parent.role} rank {rank} cannot use num_sub_workers with expanded executor ranks"
                    )
                if parent.device_ids:
                    raise ValueError(f"nested Direct MPI {parent.role} must declare all devices as L2 ranks")

    def worker_topology(self, rank: int = 0) -> WorkerTopology:
        """Recover the declared subtree independently of MPI rank and native slot order."""
        spec = self.executor_for_rank(rank) if rank else None
        level = spec.level if spec else self.controller_level
        host = self.deployment_host(rank)
        children = tuple(
            self.worker_topology(child.rank)
            for child in sorted(self.children_of(rank), key=lambda child: child.declaration_order)
        )
        if spec and level == 3 and not children:
            # A compact L3 with local mailboxes has no separate MPI ranks for its children.
            children = tuple(
                WorkerTopology(2, "worker", None, index, host, device, spec.global_device_ranks[index], ())
                for index, device in enumerate(spec.device_ids)
            ) + tuple(
                WorkerTopology(2, "sub", None, len(spec.device_ids) + index, host, None, None, ())
                for index in range(spec.num_sub_workers)
            )
        if spec and level == 0:
            level = (self.executor_for_rank(spec.parent_rank).level if spec.parent_rank else self.controller_level) - 1
        return WorkerTopology(
            level=level,
            kind="sub" if spec and spec.level == 0 else "worker",
            name=spec.name if spec else self.controller_name,
            worker_id=spec.public_worker_id if spec else None,
            _slot=spec.worker_id if spec else None,
            host=host,
            device_id=spec.device_ids[0] if spec and spec.level == 2 else None,
            global_device_rank=spec.global_device_ranks[0] if spec and spec.level == 2 else None,
            children=children,
        )

    def runtime_manifest(self, session_id: int) -> dict[str, Any]:
        if int(session_id) == 0:
            raise ValueError("session_id must be non-zero")
        manifest = asdict(self)
        manifest.pop("launcher_args")
        manifest["executor_ranks"] = manifest.pop("executors")
        return {**manifest, "version": 1, "world_size": self.world_size, "session_id": int(session_id)}


def load_runtime_manifest_data(data: dict[str, Any]) -> tuple[MpiDirectTopology, int]:
    if not isinstance(data, dict) or int(data.get("version", 0)) != 1:
        raise ValueError("unsupported MPI direct runtime manifest")
    topology = MpiDirectTopology.from_dict(data)
    declared_world_size = int(data.get("world_size", 0))
    if declared_world_size != topology.world_size:
        raise ValueError("runtime manifest world_size does not match executor table")
    session_id = int(data.get("session_id", 0))
    if session_id == 0:
        raise ValueError("runtime manifest session_id must be non-zero")
    return topology, session_id
