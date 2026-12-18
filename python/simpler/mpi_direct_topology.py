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
import math
from dataclasses import asdict, dataclass, fields, replace
from itertools import count, groupby, islice
from typing import Any

from ._runtime_env import RuntimeEnvFields, unpack_runtime_env
from .remote_l3_limits import MAX_FRAME_BYTES
from .worker_spec import WorkerTopology, _check_name, _mailbox_topology


def supports_direct_mpi(platform: str, runtime: str) -> bool:
    if platform in ("a5", "a5sim"):
        return runtime == "tensormap_and_ringbuffer"
    return platform in ("a2a3", "a2a3sim") and runtime in ("tensormap_and_ringbuffer", "host_build_graph")


def direct_mpi_comm_profile(platform: str) -> str:
    """Only physical A2/A3 placements advertise the A3 Fabric backend."""
    return "a3-fabric-v1" if platform == "a2a3" else "sim"


def supports_mpi_l2_host_none(platform: str, runtime: str) -> bool:
    return platform in ("a2a3", "a2a3sim") and runtime == "host_build_graph"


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
    enable_sdma: bool = False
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
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"executor rank {data.get('rank')} contains unknown fields {sorted(unknown)}")
        runtime_env = unpack_runtime_env(data.get("runtime_env"))
        spec = cls(
            runtime_env=RuntimeEnvFields.from_env(runtime_env) if runtime_env is not None else None,
            collect_across_runs=data.get("collect_across_runs", False),
            enable_sdma=data.get("enable_sdma", False),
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
        if type(spec.enable_sdma) is not bool:
            raise ValueError("executor enable_sdma must be a boolean")
        if type(spec.collect_across_runs) is not bool:
            raise ValueError("executor collect_across_runs must be a boolean")
        if spec.rank <= 0:
            raise ValueError("executor rank must be positive; rank 0 is the controller")
        spec._validate_worker_ids()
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

    def _validate_worker_ids(self) -> None:
        if self.worker_id < 0:
            raise ValueError("executor worker_id must be non-negative")
        if self.subworker_id is not None and (
            self.level != 0 or type(self.subworker_id) is not int or self.subworker_id < 0
        ):
            raise ValueError("subworker_id must be a non-negative integer on a CPU SubWorker")
        if self.logical_id is not None and (
            self.level == 0 or type(self.logical_id) is not int or not 0 <= self.logical_id < 2**31
        ):
            raise ValueError("logical_id must be a non-negative int32 on a compute Worker")

    @property
    def declaration_order(self) -> int:
        """Explicit rank tables without a declaration sequence use the native slot order."""
        return self.worker_id if self.declaration_index is None else self.declaration_index

    @property
    def role(self) -> str:
        return "SUB" if self.level == 0 else f"L{self.level}"

    @property
    def public_worker_id(self) -> int:
        """Use the declared ID in diagnostics and the dense worker_id for transport."""
        declared_id = self.subworker_id if self.level == 0 else self.logical_id
        return self.worker_id if declared_id is None else declared_id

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
    controller_level: int = 4
    controller_platform: str = ""
    controller_runtime: str = "tensormap_and_ringbuffer"
    controller_comm_profile: str = "sim"
    controller_name: str | None = None
    heap_ring_size: int | None = None

    @property
    def effective_health_timeout_s(self) -> float:
        return self.session_timeout_s if self.health_timeout_s is None else self.health_timeout_s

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
            and spec.platform == "a2a3"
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

    def has_subworkers(self, executor: MpiDirectExecutorSpec) -> bool:
        """SubWorker registrations belong to the scheduler that owns the pool."""
        return executor.num_sub_workers > 0 or any(child.level == 0 for child in self.children_of(executor.rank))

    @property
    def uses_direct_l2(self) -> bool:
        return any(spec.level == 2 for spec in self.executors)

    @property
    def uses_native_progress(self) -> bool:
        return self.uses_direct_l2 or any(spec.level == 0 for spec in self.executors)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectTopology:
        if "controller_device_ids" in data or "num_sub_workers" in data:
            raise ValueError("declare all Direct MPI controller children in executor_ranks")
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
            heap_ring_size=None if data.get("heap_ring_size") is None else int(data["heap_ring_size"]),
            controller_host=str(data.get("controller_host", "localhost")),
            controller_level=int(data.get("controller_level", 4)),
            controller_platform=str(data.get("controller_platform", "")),
            controller_runtime=str(data.get("controller_runtime", "tensormap_and_ringbuffer")),
            controller_comm_profile=str(data.get("controller_comm_profile", "sim")),
            executors=executors,
            startup_timeout_s=_positive_finite(data.get("startup_timeout_s", 60.0), "startup_timeout_s"),
            session_timeout_s=_positive_finite(data.get("session_timeout_s", 30.0), "session_timeout_s"),
            heartbeat_interval_s=_positive_finite(data.get("heartbeat_interval_s", 1.0), "heartbeat_interval_s"),
            max_pending_frame_bytes=int(data.get("max_pending_frame_bytes", 64 * 1024 * 1024)),
            launcher_args=tuple(str(arg) for arg in data.get("launcher_args", ())),
            health_timeout_s=(
                None
                if data.get("health_timeout_s") is None
                else _positive_finite(data["health_timeout_s"], "health_timeout_s")
            ),
        )
        topology.validate()
        return topology

    def validate(self) -> None:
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
        if len(set(host_groups)) != len(host_groups):
            raise ValueError("topology hosts must be contiguous in rank order")
        if [spec.rank for spec in self.executors] != list(range(1, self.world_size)):
            raise ValueError("executor ranks must be dense and ordered from 1 to world_size-1")
        self._validate_worker_tree()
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
        if not 3 <= self.controller_level <= 6:
            raise ValueError("direct MPI controller must be L3 through L6")
        if self.controller_level == 3 and not self.controller_platform:
            raise ValueError("an L3 controller requires controller_platform")
        for spec in self.executors:
            _check_name(spec.name)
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
        compute_ids = {child.public_worker_id for child in children[:next_level_count]}
        if len(compute_ids) != next_level_count:
            raise ValueError(f"logical_ids must be unique among compute children of rank {rank}")
        ids = [child.subworker_id for child in children[next_level_count:]]
        if any(i is not None for i in ids) and (None in ids or len(set(ids)) != len(ids)):
            raise ValueError("subworker_id must be unique and present on every SubWorker of the parent")
        if not rank:
            return
        parent = self.executor_for_rank(rank)
        if parent.level >= 4 and not children:
            raise ValueError(f"{parent.role} rank {rank} requires child ranks")
        if children or self.uses_direct_l2:
            if parent.num_sub_workers:
                raise ValueError(f"{parent.role} rank {rank} cannot use num_sub_workers alongside MPI child ranks")
            if parent.device_ids:
                raise ValueError(f"nested Direct MPI {parent.role} must declare all devices as L2 ranks")

    def runtime_manifest(self, session_id: int) -> dict[str, Any]:
        if int(session_id) == 0:
            raise ValueError("session_id must be non-zero")
        manifest = asdict(self)
        manifest.pop("launcher_args")
        manifest["executor_ranks"] = manifest.pop("executors")
        return {**manifest, "version": 1, "world_size": self.world_size, "session_id": int(session_id)}


def worker_topology_from_mpi(topology: MpiDirectTopology, parent_rank: int) -> WorkerTopology:
    """Recover a scheduler's declared subtree independently of host grouping and native slot order."""
    by_parent: dict[int, list[MpiDirectExecutorSpec]] = {}
    for child in topology.executors:
        by_parent.setdefault(child.parent_rank, []).append(child)

    def visit(rank: int) -> WorkerTopology:
        spec = topology.executor_for_rank(rank) if rank else None
        host = topology.deployment_host(rank)
        level = spec.level if spec else topology.controller_level
        ranks = sorted(by_parent.get(rank, ()), key=lambda child: child.declaration_order)
        children = tuple(visit(child.rank) for child in ranks)
        if spec and level == 3 and not children:
            children = _mailbox_topology(host, spec.device_ids, spec.num_sub_workers, spec.global_device_ranks)
        return WorkerTopology(
            kind="sub" if level == 0 else "worker",
            name=spec.name if spec else topology.controller_name,
            level=level or None,
            worker_id=spec.public_worker_id if spec else None,
            host=host,
            device_id=spec.device_ids[0] if spec and level == 2 else None,
            global_device_rank=spec.global_device_ranks[0] if spec and level == 2 else None,
            children=children,
        )

    return visit(parent_rank)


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
