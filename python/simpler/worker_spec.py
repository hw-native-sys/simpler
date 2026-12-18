# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resource-free declarations for a hierarchical Worker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from ipaddress import IPv4Address
from typing import Literal

from .worker_level import WorkerLevel


def _check_name(name: str | None) -> None:
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string or None")


def _check_id(value: int, name: str) -> None:
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError(f"{name} must be a non-negative int32")


@dataclass(frozen=True, init=False)
class WorkerSpec:
    """Immutable declaration of a scheduler, chip or Python SubWorker.

    A scheduler accepts an ordered mix of children one level below it and
    SubWorkers. Names are unique among siblings. Logical IDs are scoped to
    the parent and kind. Unspecified IDs are assigned during resolution.
    """

    level: int | None
    kind: Literal["worker", "sub"]
    name: str | None
    worker_id: int | None
    host: str | None
    device_id: int | None
    children: tuple[WorkerSpec, ...]

    def __init__(
        self,
        level: int | None = None,
        *,
        kind: Literal["worker", "sub"] = "worker",
        name: str | None = None,
        worker_id: int | None = None,
        host: str | None = None,
        device_id: int | None = None,
        children: Sequence[WorkerSpec] | None = None,
    ) -> None:
        _check_name(name)
        if worker_id is not None:
            _check_id(worker_id, "worker_id")
        if host is not None:
            if not isinstance(host, str) or IPv4Address(host).is_unspecified or IPv4Address(host).is_multicast:
                raise ValueError("host must be a unicast IPv4 address or None")
        if children is not None and (not isinstance(children, Sequence) or isinstance(children, (str, bytes))):
            raise TypeError("children must be an ordered sequence of WorkerSpec objects")
        nodes = tuple(children) if children is not None else ()
        if kind == "sub":
            if level is not None or device_id is not None or nodes:
                raise ValueError("a SubWorker cannot have a level, device_id or children")
        elif kind != "worker":
            raise ValueError("kind must be 'worker' or 'sub'")
        elif not isinstance(level, int) or not WorkerLevel.chip <= level <= WorkerLevel.network3:
            raise ValueError("WorkerSpec level must be an integer from 2 to 6")
        elif level == WorkerLevel.chip:
            if nodes:
                raise ValueError("a chip cannot own children")
            if device_id is None:
                raise ValueError("a chip requires device_id")
            _check_id(device_id, "device_id")
        else:
            if device_id is not None:
                raise ValueError("device_id belongs on a level 2 WorkerSpec")
            _check_children(nodes, level)
        object.__setattr__(self, "level", None if level is None else int(level))
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "worker_id", worker_id)
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "device_id", device_id)
        object.__setattr__(self, "children", nodes)


def _mailbox_children(device_ids: Sequence[int], sub_count: int) -> tuple[WorkerSpec, ...]:
    """Explicit rank manifests address SubWorkers after the local chip slots."""
    chips = tuple(WorkerSpec(2, worker_id=i, device_id=device) for i, device in enumerate(device_ids))
    subs = tuple(WorkerSpec(kind="sub", worker_id=len(chips) + i) for i in range(sub_count))
    return chips + subs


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


@dataclass(frozen=True, kw_only=True, eq=False)
class WorkerTopology:
    """Resolved node. Only this parent's own child objects are valid dispatch targets."""

    name: str | None
    kind: str
    level: int | None
    worker_id: int | None
    host: str
    device_id: int | None
    global_device_rank: int | None = None
    children: tuple[WorkerTopology, ...] = ()

    @property
    def workers(self) -> tuple[WorkerTopology, ...]:
        """Direct NEXT_LEVEL children in declaration order."""
        return tuple(node for node in self.children if node.kind == "worker")

    @property
    def subworkers(self) -> tuple[WorkerTopology, ...]:
        """Direct Python children in declaration order."""
        return tuple(node for node in self.children if node.kind == "sub")

    def __getitem__(self, name: str) -> WorkerTopology:
        if not isinstance(name, str):
            raise TypeError("topology lookup requires a child name")
        for child in self.children:
            if child.name == name:
                return child
        raise KeyError(name)

    def _target_id(self, node: WorkerTopology, kind: str) -> int:
        if node.kind != kind or node not in self.children or node.worker_id is None:
            raise ValueError(f"expected a direct {kind} child of this Worker")
        return node.worker_id

    def _slots(self, kind: str) -> dict[int, WorkerTopology]:
        """Map public IDs to children in the runtime's dense slot order."""
        nodes = {c.worker_id: c for c in self.children if c.kind == kind and c.worker_id is not None}
        return dict(sorted(nodes.items()))

    def __str__(self) -> str:
        lines = []

        def visit(node: WorkerTopology, prefix: str, branch: str) -> None:
            label = f"{node.name} " if node.name else ""
            label += "SUB" if node.kind == "sub" else f"L{node.level}"
            if node.worker_id is not None:
                label += f" id={node.worker_id}"
            label += f" @ {node.host}"
            if node.device_id is not None:
                label += f" device={node.device_id}"
            lines.append(prefix + branch + label)
            if branch:
                prefix += "|   " if branch.startswith("|") else "    "
            for index, child in enumerate(node.children):
                visit(child, prefix, "`-- " if index == len(node.children) - 1 else "|-- ")

        visit(self, "", "")
        return "\n".join(lines)


def _mailbox_topology(
    host: str, device_ids: Sequence[int], sub_count: int, global_device_ranks: Sequence[int]
) -> tuple[WorkerTopology, ...]:
    """Project a rank-local chip and SubWorker pool onto its owning host."""
    return tuple(
        WorkerTopology(
            kind=node.kind,
            name=None,
            level=node.level,
            worker_id=node.worker_id,
            host=host,
            device_id=node.device_id,
            global_device_rank=global_device_ranks[index] if node.level == 2 else None,
        )
        for index, node in enumerate(_mailbox_children(device_ids, sub_count))
    )
