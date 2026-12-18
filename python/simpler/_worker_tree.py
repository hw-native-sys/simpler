# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve Worker declarations once, before allocating any runtime resources."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from ipaddress import IPv4Address
from itertools import count
from operator import itemgetter
from typing import Any

from . import mpi_direct_worker_launch
from .mpi_direct_topology import direct_mpi_comm_profile, supports_direct_mpi
from .worker_spec import WorkerSpec, WorkerTopology


def _descendants(node: WorkerSpec | WorkerTopology) -> Iterator[WorkerSpec | WorkerTopology]:
    for child in node.children:
        yield child
        yield from _descendants(child)


def _numbered_children(node: WorkerSpec) -> Iterator[tuple[int, WorkerSpec]]:
    # Reserve every explicit ID before assigning any implicit ID, including
    # when a later sibling explicitly claims zero.
    reserved = {(child.kind, child.worker_id) for child in node.children if child.worker_id is not None}
    next_id = {"worker": 0, "sub": 0}
    for child in node.children:
        key = child.worker_id
        if key is None:
            key = next_id[child.kind]
            while (child.kind, key) in reserved:
                key += 1
            next_id[child.kind] = key + 1
        yield key, child


@dataclass(frozen=True)
class WorkerPlan:
    """One scheduler's children in slot order and its public tree in declaration order."""

    spec: WorkerSpec
    topology: WorkerTopology
    settings: dict[str, Any]
    workers: dict[int, WorkerPlan]
    subworkers: dict[int, WorkerTopology]


def validate_root_host(host: str | None) -> None:
    """The application owns the root, even for an MPI deployment."""
    if (
        host is not None
        and not IPv4Address(host).is_loopback
        and mpi_direct_worker_launch._source_address(host) != host
    ):
        raise ValueError(f"root host {host} must be a local address of the application process")


def _resolve_tree(spec: WorkerSpec, config: dict[str, Any]) -> WorkerPlan:
    # Route selection belongs to the root. Loopback below a remote scheduler
    # means the scheduler's own machine, even when the root uses another NIC.
    hosts = dict.fromkeys(node.host for node in _descendants(spec) if node.host is not None)
    root = spec.host
    aliases: dict[str, str] = {}
    if root is None:
        routes = {
            host: mpi_direct_worker_launch._source_address(host) for host in hosts if not IPv4Address(host).is_loopback
        }
        sources = {source for host, source in routes.items() if host != source}
        if None in sources:
            raise ValueError("cannot select a route to every remote host; set the root host explicitly")
        if len(sources) > 1:
            raise ValueError("remote hosts use different local addresses; set the root host explicitly")
        root = next(iter(sources), None) or "127.0.0.1"
        aliases = {host: root for host, source in routes.items() if host == source}
    devices: set[tuple[str, int]] = set()
    device_ranks = count()
    keys = (
        "platform",
        "runtime",
        "startup_timeout_s",
        "session_timeout_s",
        "heap_ring_size",
        "enable_sdma",
        "collect_across_runs",
        "comm_profile",
    )
    settings = {key: config[key] for key in keys if key in config}

    def resolve(host: str | None, parent: str) -> str:
        if host is None or IPv4Address(host).is_loopback:
            return parent
        return aliases.get(host, host)

    def visit(node: WorkerSpec, host: str, worker_id: int | None = None) -> WorkerPlan:
        if node.device_id is not None:
            placement = (host, node.device_id)
            if placement in devices:
                raise ValueError(f"multiple L2 owners for device {node.device_id} on {host}")
            devices.add(placement)
        # A logical ID is scoped to its parent and kind. Traversing compute
        # children in ascending ID order gives chips a host-independent rank.
        numbered = tuple(_numbered_children(node))
        workers: dict[int, WorkerPlan] = {}
        subs: dict[int, WorkerTopology] = {}
        for key, child in sorted(numbered, key=itemgetter(0)):
            plan = visit(child, resolve(child.host, host), key)
            if child.kind == "worker":
                workers[key] = plan
            else:
                subs[key] = plan.topology
        topology = WorkerTopology(
            level=node.level,
            name=node.name,
            kind=node.kind,
            worker_id=worker_id,
            host=host,
            device_id=node.device_id,
            global_device_rank=next(device_ranks) if node.level == 2 else None,
            children=tuple(workers[key].topology if child.kind == "worker" else subs[key] for key, child in numbered),
        )
        return WorkerPlan(node, topology, settings, workers, subs)

    return visit(spec, root)


def mpi_deployment(plan: WorkerPlan, config: dict[str, Any]) -> dict[str, Any]:
    root = plan.topology
    settings = plan.settings
    platform, runtime = settings["platform"], settings["runtime"]
    if not supports_direct_mpi(platform, runtime):
        raise ValueError(f"Direct MPI does not support {platform}/{runtime}")
    profile = direct_mpi_comm_profile(platform)
    if settings["comm_profile"] != profile:
        raise ValueError("Worker.comm_profile does not match the MPI deployment platform")
    groups: dict[str | None, list[int]] = {root.host: []}
    executors: list[dict[str, Any]] = []

    def append(record: dict[str, Any]) -> int:
        executors.append(record)
        index = len(executors)
        groups.setdefault(record["host"], []).append(index)
        return index

    hook = config.pop("startup_hook", None)
    artifacts = config.pop("startup_artifacts", ())
    startup = {}

    def visit(node: WorkerPlan, parent: int) -> None:
        if not node.topology.children:
            raise ValueError("MPI schedulers must declare children or subworkers")
        order_by_node = {child: index for index, child in enumerate(node.topology.children)}
        for slot, (key, child_plan) in enumerate(node.workers.items()):
            child = child_plan.topology
            record = {
                "parent_rank": parent,
                "worker_id": slot,
                "logical_id": key,
                "name": child.name,
                "declaration_index": order_by_node[child],
                "level": child.level,
                "host": child.host,
                "platform": platform,
                "runtime": runtime,
                "comm_profile": profile,
                "collect_across_runs": settings.get("collect_across_runs", False),
                "enable_sdma": settings.get("enable_sdma", False),
            }
            index = append(record)
            if child.device_id is None:
                if hook or artifacts:
                    startup[index] = {
                        "startup_hook": hook.to_manifest() if hook else None,
                        "startup_artifacts": [artifact.to_manifest() for artifact in artifacts],
                    }
                visit(child_plan, index)
            else:
                record.update(device_ids=[child.device_id], global_device_ranks=[child.global_device_rank])
        for slot, (key, sub) in enumerate(node.subworkers.items(), len(node.workers)):
            append(
                dict(
                    parent_rank=parent,
                    worker_id=slot,
                    subworker_id=key,
                    name=sub.name,
                    declaration_index=order_by_node[sub],
                    level=0,
                    host=sub.host,
                    platform=platform,
                    runtime="python",
                )
            )

    visit(plan, 0)
    order = [index for group in groups.values() for index in group]
    ranks = {index: rank for rank, index in enumerate([0, *order])}
    records = []
    for index in order:
        record = executors[index - 1]
        records.append({**record, "rank": ranks[index], "parent_rank": ranks[record["parent_rank"]]})
    return {
        **({"startup_by_rank": {ranks[index]: data for index, data in startup.items()}} if startup else {}),
        "heap_ring_size": settings.get("heap_ring_size"),
        "controller_level": root.level,
        "controller_host": root.host,
        "controller_name": root.name,
        "controller_platform": platform,
        "controller_runtime": runtime,
        "controller_comm_profile": profile,
        "executor_ranks": records,
    }


def plan_worker_tree(
    spec: WorkerSpec, config: dict[str, Any], transport: str, session_timeout_s: float
) -> tuple[WorkerPlan, bool, bool]:
    """Validate the whole tree and translate the root into runtime settings."""
    conflicts = config.keys() & {
        "level",
        "name",
        "kind",
        "worker_id",
        "device_id",
        "device_ids",
        "device_ips",
        "controller_host",
        "l2_transport",
        "num_sub_workers",
        "subworker_ids",
        "subworker_ips",
        "remote_session_timeout_s",
        "deployment",
        "host",
        "children",
        "subworkers",
        "remote_devices",
    }
    if conflicts:
        raise TypeError(f"WorkerSpec already declares the topology; unexpected Worker arguments {sorted(conflicts)}")
    if "global_device_ranks" in config or "global_device_rank" in config:
        raise TypeError(
            "Worker assigns global_device_ranks automatically. Read global_device_rank on each L2 topology node."
        )
    if spec.worker_id is not None:
        raise ValueError("worker_id is scoped to a parent and cannot be set on a root Worker")
    config.setdefault("comm_profile", direct_mpi_comm_profile(config["platform"]))
    startup = bool(config.get("startup_hook") or config.get("startup_artifacts"))
    if startup and not any(node.level is not None and node.level >= 3 for node in _descendants(spec)):
        raise ValueError("startup hooks and artifacts require a non-root Direct MPI scheduler")
    if transport not in ("auto", "mpi", "mailbox"):
        raise ValueError("transport must be 'auto', 'mpi' or 'mailbox'")
    if not math.isfinite(session_timeout_s) or session_timeout_s <= 0:
        raise ValueError("session_timeout_s must be a positive finite number of seconds")
    config["session_timeout_s"] = session_timeout_s
    runtime = config["runtime"]
    plan = _resolve_tree(spec, config)
    root = plan.topology
    remote = any(node.host != root.host for node in _descendants(root))
    if remote and transport == "mailbox":
        raise ValueError("mailbox transport requires all Workers to share one host")
    if root.level == 2:
        if transport != "auto":
            raise ValueError("a standalone L2 has no child transport")
        config["device_id"] = root.device_id
        return plan, False, False
    explicit_mpi = transport == "mpi" or remote or startup or config.get("mpi_python_executable") is not None
    if explicit_mpi:
        if transport == "mailbox":
            raise ValueError("startup hooks, artifacts and mpi_python_executable require MPI transport")
        return plan, True, False
    default_mpi = (
        transport == "auto"
        and root.level == 3
        and bool(root.workers)
        and config["platform"] in ("a2a3", "a2a3sim")
        and supports_direct_mpi(config["platform"], runtime)
    )
    return plan, False, default_mpi
