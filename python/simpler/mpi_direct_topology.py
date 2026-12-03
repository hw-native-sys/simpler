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
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import count, groupby, islice
from pathlib import Path
from typing import Any

from .remote_l3_limits import MAX_FRAME_BYTES


def build_l3_mpi_topology(
    controller_host: str,
    local_devices: Sequence[int],
    remote_groups: Sequence[tuple[str, Sequence[int]]],
    *,
    platform: str,
    comm_profile: str,
    runtime: str = "tensormap_and_ringbuffer",
) -> dict[str, Any]:
    """Build a static L3 MPI topology with card order preserved within each host."""
    hosts = {controller_host}
    placement = [(controller_host, device) for device in local_devices]
    for host, devices in remote_groups:
        if host in hosts:
            raise ValueError(f"host {host!r} must be listed once, with local cards on the controller")
        if not devices:
            raise ValueError(f"remote host {host!r} requires at least one device")
        hosts.add(host)
        placement.extend((host, device) for device in devices)

    if not placement:
        raise ValueError("Direct MPI requires at least one L2 device")

    return {
        "controller_level": 3,
        "controller_host": controller_host,
        "controller_platform": platform,
        "controller_runtime": runtime,
        "controller_comm_profile": comm_profile,
        "executor_ranks": [
            {
                "rank": worker_id + 1,
                "parent_rank": 0,
                "worker_id": worker_id,
                "level": 2,
                "host": host,
                "platform": platform,
                "runtime": runtime,
                "comm_profile": comm_profile,
                "device_ids": [device],
                "global_device_ranks": [worker_id],
            }
            for worker_id, (host, device) in enumerate(placement)
        ],
    }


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectExecutorSpec:
        spec = cls(
            enable_sdma=data.get("enable_sdma", False),
            level=int(data.get("level", 3)),
            parent_rank=int(data.get("parent_rank", 0)),
            rank=int(data["rank"]),
            worker_id=int(data["worker_id"]),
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
        if spec.rank <= 0:
            raise ValueError("executor rank must be positive; rank 0 is the controller")
        if spec.worker_id < 0:
            raise ValueError("executor worker_id must be non-negative")
        if spec.level not in (2, 3) or spec.parent_rank < 0:
            raise ValueError("executor must be an L2 or L3 with a non-negative parent rank")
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

    def children_of(self, rank: int) -> tuple[MpiDirectExecutorSpec, ...]:
        return tuple(spec for spec in self.executors if spec.parent_rank == rank)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectTopology:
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

    @classmethod
    def load(cls, path: str) -> MpiDirectTopology:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("MPI direct topology root must be an object")
        return cls.from_dict(data)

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
        if self.controller_level not in (3, 4):
            raise ValueError("direct MPI controller must be L3 or L4")
        if [spec.worker_id for spec in self.executors] != list(range(len(self.executors))):
            raise ValueError("executor worker_ids must be dense and ordered from 0")
        if any(spec.level != self.controller_level - 1 or spec.parent_rank != 0 for spec in self.executors):
            raise ValueError("only executors of a standalone L3 or L4 controller are supported")
        if self.controller_level == 3:
            if not self.controller_platform:
                raise ValueError("an L3 controller requires controller_platform")
            placements = [(spec.host, spec.device_ids[0]) for spec in self.executors]
            if len(set(placements)) != len(placements):
                raise ValueError("a device has multiple L2 owners")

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
