# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resource-free declarations and placement for a hierarchy of Workers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from ipaddress import IPv4Address
from typing import Literal

from ._worker_tree import resolve_hosts
from .worker_level import WorkerLevel

_Kind = Literal["worker", "sub"]


@dataclass(frozen=True, init=False)
class WorkerSpec:
    """Reusable declaration of one Worker or Python SubWorker.

    Workers at L3 through L6 own an ordered sequence of children one level
    below them. L2 Workers own one device each. Python SubWorkers are leaves
    whose level is implied by their parent.
    """

    level: int | None
    kind: _Kind
    name: str | None
    worker_id: int | None
    host: str | None
    device_id: int | None
    children: tuple[WorkerSpec, ...]

    def __init__(
        self,
        level: int | None = None,
        *,
        kind: _Kind = "worker",
        name: str | None = None,
        worker_id: int | None = None,
        host: str | None = None,
        device_id: int | None = None,
        children: Sequence[WorkerSpec] | None = None,
    ) -> None:
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("name must be a non-empty string")
        if host is not None:
            _check_host(host)
        if worker_id is not None:
            _check_id(worker_id, "worker_id")
        if children is not None and (not isinstance(children, Sequence) or isinstance(children, (str, bytes))):
            raise TypeError("children must be an ordered sequence of WorkerSpec objects")
        nodes = tuple(children) if children is not None else ()
        if kind == "sub":
            if level is not None or device_id is not None or nodes:
                raise ValueError("a SubWorker cannot have level, device_id or children")
        elif kind != "worker":
            raise ValueError("kind must be 'worker' or 'sub'")
        elif not isinstance(level, int) or not WorkerLevel.chip <= level <= WorkerLevel.network3:
            raise ValueError("level must be an integer from 2 to 6")
        elif level == WorkerLevel.chip:
            if nodes:
                raise ValueError("an L2 Worker cannot have children")
            if device_id is None:
                raise ValueError("an L2 Worker requires device_id")
            _check_id(device_id, "device_id")
        else:
            if device_id is not None:
                raise ValueError("device_id belongs on an L2 Worker")
            _check_children(nodes, level)

        object.__setattr__(self, "level", level)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "worker_id", worker_id)
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "device_id", device_id)
        object.__setattr__(self, "children", nodes)

    def resolve(self) -> WorkerTopology:
        """Resolve this root's placement and numbering without starting a Worker."""
        return self._resolve(local_root=False)

    def _resolve(self, *, local_root: bool) -> WorkerTopology:
        if self.level is None:
            raise ValueError("a SubWorker cannot be a root")
        if self.worker_id is not None:
            raise ValueError("a root Worker has no parent to assign a worker_id")
        # An explicit offline root can describe a machine other than this one.
        if self.host is None or local_root:
            root_host, hosts = resolve_hosts(_declared_hosts(self), self.host)
        else:
            root_host, hosts = self.host, {}
        if local_root:
            local_ips = {ip for ip, host in hosts.items() if host == root_host}
            # The loopback fallback for a purely local tree is not a declared interface.
            if self.host is not None or not IPv4Address(root_host).is_loopback:
                local_ips.add(root_host)
            if len(local_ips) > 1:
                raise ValueError(
                    f"Worker tree uses multiple local IP addresses ({', '.join(sorted(local_ips))}). "
                    "Use one IP address per physical host and omit host on same-host children."
                )
        devices: set[tuple[str, int]] = set()

        def visit(spec: WorkerSpec, level: int, parent_host: str, worker_id: int | None) -> WorkerTopology:
            host = parent_host
            if spec.host is not None and not IPv4Address(spec.host).is_loopback:
                host = hosts.get(spec.host, spec.host)
            rank = None
            if spec.device_id is not None:
                if (host, spec.device_id) in devices:
                    raise ValueError(f"multiple L2 owners for device {spec.device_id} on {host}")
                rank = len(devices)
                devices.add((host, spec.device_id))

            # Visit in logical ID order for ranks, then restore declaration order for queries.
            ids = _child_ids(spec.children)
            nodes = {
                i: visit(spec.children[i], level - 1, host, ids[i])
                for i in sorted(range(len(ids)), key=ids.__getitem__)
            }
            return WorkerTopology(
                level=level,
                kind=spec.kind,
                name=spec.name,
                worker_id=worker_id,
                host=host,
                device_id=spec.device_id,
                global_device_rank=rank,
                children=tuple(nodes[i] for i in range(len(ids))),
            )

        return visit(self, self.level, root_host, None)


def _declared_hosts(spec: WorkerSpec) -> Iterator[str]:
    if spec.host is not None:
        yield spec.host
    for child in spec.children:
        yield from _declared_hosts(child)


def _check_host(host: str) -> None:
    if not isinstance(host, str):
        raise ValueError("host must be an IPv4 string")
    try:
        address = IPv4Address(host)
    except ValueError:
        raise ValueError(f"host must be an IPv4 address, got {host!r}") from None
    if host != str(address):
        raise ValueError("host must be a canonical IPv4 address without leading zeros")
    if address.is_unspecified or address.is_multicast or address.is_reserved:
        raise ValueError("host must be a unicast IPv4 address")


def _check_id(value: int, field: str) -> None:
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError(f"{field} must be a non-negative int32")


def _check_children(children: tuple[WorkerSpec, ...], level: int) -> None:
    names = set()
    ids = set()
    for index, child in enumerate(children):
        if not isinstance(child, WorkerSpec):
            raise TypeError(f"children[{index}] must be a WorkerSpec")
        if child.kind == "worker" and child.level != level - 1:
            raise ValueError(f"children[{index}] must have level {level - 1}, got {child.level}")
        if child.name is not None:
            if child.name in names:
                raise ValueError(f"duplicate child name {child.name!r}")
            names.add(child.name)
        if child.worker_id is not None:
            key = child.kind, child.worker_id
            if key in ids:
                raise ValueError(f"duplicate {child.kind} worker_id {child.worker_id}")
            ids.add(key)


def _child_ids(children: tuple[WorkerSpec, ...]) -> list[int]:
    reserved = {(c.kind, c.worker_id) for c in children if c.worker_id is not None}
    next_id = {"worker": 0, "sub": 0}
    ids = []
    for child in children:
        key = child.worker_id
        if key is None:
            key = next_id[child.kind]
            while (child.kind, key) in reserved:
                key += 1
            next_id[child.kind] = key + 1
        ids.append(key)
    return ids


@dataclass(frozen=True, eq=False)
class WorkerTopology:
    """One node in a resolved tree, with its own identity in that tree."""

    level: int
    kind: _Kind
    name: str | None
    worker_id: int | None
    host: str
    device_id: int | None
    global_device_rank: int | None
    children: tuple[WorkerTopology, ...]
    _slot: int | None = field(default=None, repr=False)

    @property
    def workers(self) -> tuple[WorkerTopology, ...]:
        """Direct Workers in declaration order."""
        return tuple(child for child in self.children if child.kind == "worker")

    @property
    def subworkers(self) -> tuple[WorkerTopology, ...]:
        """Direct Python SubWorkers in declaration order."""
        return tuple(child for child in self.children if child.kind == "sub")

    def __getitem__(self, name: str) -> WorkerTopology:
        if not isinstance(name, str):
            raise TypeError("topology lookup requires a child name")
        for child in self.children:
            if child.name == name:
                return child
        raise KeyError(name)

    def _target_id(self, node: WorkerTopology, kind: _Kind) -> int:
        """A node is a valid selector only on its own direct parent."""
        if node.kind != kind or node.worker_id is None or node not in self.children:
            raise ValueError(f"expected a direct {kind} child of this Worker")
        return node.worker_id

    def __str__(self) -> str:
        lines = []

        def visit(node: WorkerTopology, prefix: str, branch: str) -> None:
            label = f"{node.name} " if node.name else ""
            if node.kind == "sub":
                label += "SUB "
            label += f"L{node.level}"
            if node.worker_id is not None:
                label += f" id={node.worker_id}"
            label += f" @ {node.host}"
            if node.device_id is not None:
                label += f" device={node.device_id} rank={node.global_device_rank}"
            lines.append(prefix + branch + label)
            if branch:
                prefix += "|   " if branch.startswith("|") else "    "
            for index, child in enumerate(node.children):
                visit(child, prefix, "`-- " if index == len(node.children) - 1 else "|-- ")

        visit(self, "", "")
        return "\n".join(lines)
