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
from dataclasses import asdict, dataclass, field, replace
from itertools import count, groupby, islice
from pathlib import Path
from typing import Any

from _task_interface import OWNER_INSTANCE_ID_BYTES

from .buffer import mint_owner_instance_id
from .remote_l3_limits import MAX_FRAME_BYTES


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
class MpiRunAdmission:
    """Optional L3 run controls. Omitted values preserve the backend's default admission policy."""

    pipeline_depth: int | None = None
    launch_depth: int | None = None
    pending_run_depth: int | None = None

    def worker_options(self) -> dict[str, int]:
        return {name: value for name, value in asdict(self).items() if value is not None}

    def validate(self, level: int) -> None:
        for name, value in self.worker_options().items():
            lower_bound = 0 if name == "pending_run_depth" else 1
            if level != 3 or type(value) is not int or not lower_bound <= value <= 0xFFFFFFFF:
                raise ValueError(f"{name} requires an L3 and an integer within [{lower_bound}, 4294967295]")


def _validate_unique_ids(values: tuple[int, ...], field: str) -> None:
    if len(set(values)) != len(values) or any(value < 0 for value in values):
        raise ValueError(f"executor {field} must be unique and non-negative")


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
    admission: MpiRunAdmission = MpiRunAdmission()
    collect_across_runs: bool = False
    level: int = 3
    parent_rank: int = 0
    role: str = "NEXT_LEVEL"

    @property
    def route_id(self) -> int:
        return self.worker_id | (1 << 30) if self.role == "SUB" else self.worker_id

    @property
    def report_role(self) -> str:
        return "SUB" if self.role == "SUB" else f"L{self.level}"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectExecutorSpec:
        spec = cls(
            enable_sdma=data.get("enable_sdma", False),
            admission=MpiRunAdmission(**data.get("admission", {})),
            collect_across_runs=data.get("collect_across_runs", False),
            level=int(data.get("level", 3)),
            parent_rank=int(data.get("parent_rank", 0)),
            rank=int(data["rank"]),
            role=data.get("role", "NEXT_LEVEL"),
            worker_id=int(data["worker_id"]),
            host=str(data["host"]),
            platform=str(data["platform"]),
            runtime=str(data.get("runtime", "tensormap_and_ringbuffer")),
            device_ids=tuple(int(item) for item in data.get("device_ids", ())),
            num_sub_workers=int(data.get("num_sub_workers", 0)),
            comm_profile=str(data.get("comm_profile", "sim")),
            global_device_ranks=tuple(int(item) for item in data.get("global_device_ranks", ())),
        )
        spec.admission.validate(spec.level)
        if type(spec.collect_across_runs) is not bool or (spec.level != 3 and spec.collect_across_runs):
            raise ValueError("collect_across_runs is a boolean policy on an L3 executor")
        if type(spec.enable_sdma) is not bool:
            raise ValueError("executor enable_sdma must be a boolean")
        if spec.rank <= 0:
            raise ValueError("executor rank must be positive; rank 0 is the controller")
        if not 0 <= spec.worker_id < (1 << 30):
            raise ValueError("executor worker_id must fit its logical namespace")
        if spec.role not in ("SUB", "NEXT_LEVEL"):
            raise ValueError("executor role must be SUB or NEXT_LEVEL")
        if spec.role == "SUB":
            if spec.device_ids or spec.global_device_ranks or spec.num_sub_workers or spec.parent_rank < 0:
                raise ValueError("a SUB executor owns no device or child")
            if spec.level not in (3, 4) or not spec.host:
                raise ValueError("a SUB executor requires its parent's Worker level and host")
            return spec
        if spec.level not in (2, 3) or spec.parent_rank < 0:
            raise ValueError("executor must be an L2 or L3 with a non-negative parent rank")
        if spec.level == 3 and spec.device_ids:
            raise ValueError("declare each device as an L2 executor rank under its L3 parent")
        if spec.level == 2 and (len(spec.device_ids) != 1 or spec.num_sub_workers):
            raise ValueError("an MPI L2 executor must own one device and no children")
        if not spec.host or not spec.platform or not spec.runtime or not spec.comm_profile:
            raise ValueError("executor host, platform, runtime, and comm_profile must be non-empty")
        if spec.num_sub_workers < 0:
            raise ValueError("executor num_sub_workers must be non-negative")
        _validate_unique_ids(spec.device_ids, "device_ids")
        if spec.global_device_ranks and len(spec.global_device_ranks) != len(spec.device_ids):
            raise ValueError("executor global_device_ranks must match device_ids length")
        _validate_unique_ids(spec.global_device_ranks, "global_device_ranks")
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
    controller_device_id: int | None = None
    controller_num_sub_workers: int = 0
    controller_collect_across_runs: bool = False
    controller_enable_sdma: bool = False
    controller_admission: MpiRunAdmission = MpiRunAdmission()
    controller_platform: str = ""
    controller_runtime: str = "tensormap_and_ringbuffer"
    controller_comm_profile: str = "sim"

    # Installed only from this job's runtime manifest. L2 device CPU owns the
    # first nonce and device core has the second, without an allocator.
    endpoint_owners: tuple[tuple[bytes, bytes], ...] = field(default=(), compare=False, repr=False)

    def deployment_host(self, rank: int) -> str:
        """Resolve launcher-relative loopback to the controller's deployment host."""
        host = self.hosts[rank]
        return self.controller_host if _is_loopback_host(host) else host

    def delegated_rank_path(self, rank: int, initiator: bytes) -> str:
        segments = []
        while self.endpoint_owners and self.endpoint_owners[rank][0] != initiator:
            if rank == 0:
                break
            child = self.executor_for_rank(rank)
            if self.deployment_host(rank) != self.deployment_host(child.parent_rank):
                raise ValueError("delegated region requires colocated ranks at every hop")
            segments.append(f"L{child.level}[{child.worker_id}]")
            rank = child.parent_rank
        if not self.endpoint_owners or self.endpoint_owners[rank][0] != initiator or not segments:
            raise ValueError("delegated region session must belong to an ancestor rank")
        level = self.executor_for_rank(rank).level if rank else self.controller_level
        return "/".join([f"L{level}", *reversed(segments)])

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
        return tuple(
            sorted(
                (spec for spec in self.executors if spec.parent_rank == rank and spec.role == "NEXT_LEVEL"),
                key=lambda s: s.worker_id,
            )
        )

    def subworkers_of(self, rank: int) -> tuple[MpiDirectExecutorSpec, ...]:
        return tuple(
            sorted((s for s in self.executors if s.parent_rank == rank and s.role == "SUB"), key=lambda s: s.worker_id)
        )

    def routes_of(self, rank: int) -> tuple[MpiDirectExecutorSpec, ...]:
        return self.children_of(rank) + self.subworkers_of(rank)

    def chip_inventory(self, parent_rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        chips = [spec for spec in self.children_of(parent_rank) if spec.level == 2]
        return tuple(chip.device_ids[0] for chip in chips), tuple(chip.global_device_ranks[0] for chip in chips)

    @classmethod
    def local(
        cls,
        platform: str,
        runtime: str = "tensormap_and_ringbuffer",
        *,
        device_id: int | None = None,
        device_ids: Sequence[int] | None = None,
        num_sub_workers: int = 0,
        collect_across_runs: bool = False,
        enable_sdma: bool = False,
        pipeline_depth: int | None = None,
        launch_depth: int | None = None,
        pending_run_depth: int | None = None,
    ) -> MpiDirectTopology:
        """Describe a standalone chip or a host root with one MPI child per local chip."""
        if (device_id is None) == (device_ids is None):
            raise ValueError("specify one device_id for an L2 root or device_ids for an L3 root")
        return cls.from_dict(
            {
                "controller_host": "localhost",
                "controller_level": 2 if device_id is not None else 3,
                "controller_platform": platform,
                "controller_runtime": runtime,
                "controller_device_id": device_id,
                "controller_num_sub_workers": num_sub_workers,
                "controller_collect_across_runs": collect_across_runs,
                "controller_enable_sdma": enable_sdma,
                "controller_admission": MpiRunAdmission(
                    pipeline_depth, launch_depth, pending_run_depth
                ).worker_options(),
                "executor_ranks": [
                    {
                        "level": 2,
                        "rank": child_id + 1,
                        "parent_rank": 0,
                        "worker_id": child_id,
                        "host": "localhost",
                        "platform": platform,
                        "runtime": runtime,
                        "device_ids": [chip],
                        "enable_sdma": enable_sdma,
                    }
                    for child_id, chip in enumerate(device_ids or ())
                ],
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MpiDirectTopology:
        if "controller_device_ids" in data:
            raise ValueError("declare controller devices as L2 executor ranks")
        parsed = tuple(MpiDirectExecutorSpec.from_dict(item) for item in data.get("executor_ranks", ()))
        expanded = list(parsed)
        parents = [
            (
                0,
                int(data.get("controller_level", 4)),
                data.get("controller_host", "localhost"),
                int(data.get("controller_num_sub_workers", 0)),
            ),
            *((s.rank, s.level, s.host, s.num_sub_workers) for s in parsed if s.role == "NEXT_LEVEL"),
        ]
        for rank, level, host, count_requested in parents:
            declared = [s for s in parsed if s.role == "SUB" and s.parent_rank == rank]
            if declared and count_requested and len(declared) != count_requested:
                raise ValueError("SUB rank table and requested count disagree")
            if not declared:
                for worker_id in range(count_requested):
                    expanded.append(
                        MpiDirectExecutorSpec(
                            rank=len(expanded) + 1,
                            worker_id=worker_id,
                            parent_rank=rank,
                            level=level,
                            role="SUB",
                            host=host,
                            platform="host",
                            runtime="python",
                            device_ids=(),
                            num_sub_workers=0,
                            global_device_ranks=(),
                            comm_profile="sim",
                        )
                    )
        parsed = tuple(expanded)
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
            controller_collect_across_runs=data.get("controller_collect_across_runs", False),
            controller_enable_sdma=data.get("controller_enable_sdma", False),
            controller_admission=MpiRunAdmission(**data.get("controller_admission", {})),
            controller_host=str(data.get("controller_host", "localhost")),
            controller_level=int(data.get("controller_level", 4)),
            controller_device_id=int(data["controller_device_id"])
            if data.get("controller_device_id") is not None
            else None,
            controller_num_sub_workers=int(data.get("controller_num_sub_workers", 0)),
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
        self.controller_admission.validate(self.controller_level)
        if type(self.controller_enable_sdma) is not bool or (self.controller_level > 3 and self.controller_enable_sdma):
            raise ValueError("controller_enable_sdma requires an L2 or L3 root and a boolean value")
        if type(self.controller_collect_across_runs) is not bool or (
            self.controller_level > 3 and self.controller_collect_across_runs
        ):
            raise ValueError("controller_collect_across_runs requires an L2 or L3 root and a boolean value")
        if self.controller_rank != 0:
            raise ValueError("direct MPI requires controller_rank=0")
        if not self.controller_host:
            raise ValueError("controller_host must be non-empty")
        if len(set(self.hosts)) > 1 and _is_loopback_host(self.controller_host):
            raise ValueError(
                f"controller_host={self.controller_host!r} is a loopback address, but the topology spans multiple "
                "hosts; set controller_host to an address reachable from all MPI hosts"
            )
        host_groups = tuple(host for host, _ranks in groupby(self.hosts))
        if len(set(host_groups)) != len(host_groups) and not any(s.role == "SUB" for s in self.executors):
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
        if self.controller_level not in (2, 3, 4):
            raise ValueError("direct MPI controller must be L2, L3 or L4")
        if self.controller_level in (2, 3) and not self.controller_platform:
            raise ValueError(f"an L{self.controller_level} controller requires controller_platform")
        if self.controller_level == 2:
            if self.controller_device_id is None or self.controller_device_id < 0 or self.executors:
                raise ValueError("an L2 controller requires one controller_device_id and no executor ranks")
        elif self.controller_device_id is not None:
            raise ValueError("only an L2 controller owns a controller_device_id")
        if self.controller_num_sub_workers < 0 or (self.controller_level < 3 and self.controller_num_sub_workers):
            raise ValueError("controller_num_sub_workers requires a non-negative count on an L3 controller")

        placements: set[tuple[str, int]] = set()
        for spec in self.executors:
            parent = self.executor_for_rank(spec.parent_rank) if spec.parent_rank else None
            parent_level = parent.level if parent else self.controller_level
            if spec.role == "SUB":
                if (
                    parent_level != spec.level
                    or self.deployment_host(spec.rank) != self.deployment_host(spec.parent_rank)
                    or (parent and parent.role == "SUB")
                ):
                    raise ValueError("a SUB executor must share its parent level and host")
                continue
            if (parent and parent.role == "SUB") or parent_level != spec.level + 1:
                raise ValueError(f"rank {spec.rank} must have a direct L{spec.level + 1} parent")
            for device in spec.device_ids:
                placement = (spec.host, device)
                if placement in placements:
                    raise ValueError(f"device {device} on {spec.host} has multiple L2 owners")
                placements.add(placement)

        for rank in (
            self.controller_rank,
            *(spec.rank for spec in self.executors if spec.level == 3 and spec.role == "NEXT_LEVEL"),
        ):
            subs = self.subworkers_of(rank)
            if [spec.worker_id for spec in subs] != list(range(len(subs))):
                raise ValueError("SUB worker_ids must be dense within their parent's SUB pool")
            children = self.children_of(rank)
            if [spec.worker_id for spec in children] != list(range(len(children))):
                raise ValueError("executor worker_ids must be dense within their parent's children")

    def runtime_manifest(self, session_id: int) -> dict[str, Any]:
        if int(session_id) == 0:
            raise ValueError("session_id must be non-zero")
        manifest = asdict(self)
        manifest.pop("launcher_args")
        manifest["endpoint_owners"] = [
            [mint_owner_instance_id().hex(), mint_owner_instance_id().hex()] for _ in self.hosts
        ]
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
    rows = data.get("endpoint_owners")
    if not isinstance(rows, list) or len(rows) != topology.world_size:
        raise ValueError("runtime endpoint ownership must cover every rank")
    owners = []
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(n, str) and len(n) == 2 * OWNER_INSTANCE_ID_BYTES for n in row)
        ):
            raise ValueError("invalid MPI endpoint owner nonce")
        owners.append((bytes.fromhex(row[0]), bytes.fromhex(row[1])))
    nonces = {nonce for row in owners for nonce in row}
    if (
        len(nonces) != 2 * len(owners)
        or bytes(OWNER_INSTANCE_ID_BYTES) in nonces
        or any(len(nonce) != OWNER_INSTANCE_ID_BYTES for nonce in nonces)
    ):
        raise ValueError("runtime endpoint nonces must be unique nonzero identities")
    return replace(topology, endpoint_owners=tuple(owners)), session_id
