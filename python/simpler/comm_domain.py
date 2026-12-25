# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Communication-domain configuration and borrowed Host buffer mappings."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass, fields
from multiprocessing import resource_tracker
from typing import TYPE_CHECKING

from _task_interface import AddressSpace

from ._host_exports import HostSharedMemory, seal_host_mappings  # noqa: F401 -- shared public cleanup helper
from .window_source import WindowSource, _WindowBinding
from .workspace_config import (
    CcuConfig,
    RdmaConfig,
    UrmaConfig,
    WorkspaceEngineConfig,
    normalize_workspace_configs,
)
from .workspace_config import (
    normalize_workspace_engines as normalize_workspace_engines,  # noqa: PLC0414 -- preserve this module's export
)

if TYPE_CHECKING:
    from .task_interface import CommBufferSpec


@dataclass(frozen=True)
class CommDomainRef:
    """Creator identity and generation of an already established domain."""

    owner_instance_id: bytes
    domain_id: int
    generation: int

    def __post_init__(self):
        if not isinstance(self.owner_instance_id, bytes) or len(self.owner_instance_id) != 8:
            raise ValueError("domain creator must be an 8-byte instance identity")
        if not any(self.owner_instance_id) or not 0 <= self.domain_id < 2**64 or not 0 < self.generation < 2**64:
            raise ValueError("invalid communication domain reference")


def _capture_sources(members, sources, memory_source, engines):
    if not isinstance(sources, Mapping):
        raise TypeError("sources must map member IDs to WindowSource objects")
    if set(sources) != set(members):
        raise ValueError("sources must cover exactly the domain members")
    bindings = []
    for member in members:
        source = sources[member]
        if not isinstance(source, WindowSource):
            raise TypeError(f"sources[{member}] must be a WindowSource")
        if source.address_space != memory_source:
            raise ValueError(f"sources[{member}] requires memory_source={source.address_space.name}")
        bindings.append(source._capture(engines))
    if len({binding.nbytes for binding in bindings}) != 1:
        raise ValueError("all sources must have the same nbytes")
    return tuple(bindings)


@dataclass(frozen=True)
class DomainConfig:
    members: tuple
    window_size: int
    buffers: tuple
    retain_after_run: bool
    topology: tuple
    workspace_engines: tuple[str, ...] = ()
    memory_source: AddressSpace = AddressSpace.DEVICE
    workspace_configs: tuple[tuple[str, WorkspaceEngineConfig], ...] = ()
    sources: tuple[_WindowBinding, ...] = ()

    @classmethod
    def capture(
        cls,
        members,
        window_size,
        buffers,
        retain_after_run,
        topology,
        workspace_engines=(),
        memory_source=AddressSpace.DEVICE,
        sources=None,
    ):
        snapshot = tuple(
            (
                str(b.name),
                str(b.dtype),
                operator.index(b.count),
                operator.index(b.nbytes),
                bool(b.load_from_host),
                bool(b.store_to_host),
            )
            for b in buffers
        )
        members = tuple(members)
        if not members or len(members) > 64 or len(set(members)) != len(members):
            raise ValueError("domain members must contain 1 to 64 distinct chips")
        configs = normalize_workspace_configs(workspace_engines)
        names = tuple(name for name, _ in configs)
        bindings = ()
        if sources is not None:
            bindings = _capture_sources(members, sources, memory_source, names)
            if window_size is None:
                window_size = bindings[0].nbytes
            elif operator.index(window_size) != bindings[0].nbytes:
                raise ValueError("window_size must match source nbytes")
        window_size = operator.index(window_size)
        if window_size <= 0:
            raise ValueError("domain window_size must be positive")
        if window_size % 64:
            raise ValueError("domain window_size must be a multiple of 64 bytes")
        if len({b[0] for b in snapshot}) != len(snapshot) or any(not b[0] or b[3] <= 0 for b in snapshot):
            raise ValueError("domain buffers require unique names and positive nbytes")
        for name, _dtype, _count, nbytes, _load_from_host, _store_to_host in snapshot:
            if nbytes % 64:
                raise ValueError(
                    f"domain buffer {name!r}: nbytes={nbytes} must be a multiple of 64 bytes; "
                    "the caller must pad the physical buffer size and include it in window_size"
                )
        if sum(b[3] for b in snapshot) > window_size:
            raise ValueError("domain buffers exceed window_size")
        if memory_source not in (AddressSpace.HOST, AddressSpace.DEVICE):
            raise ValueError("domain memory_source must be AddressSpace.HOST or AddressSpace.DEVICE")
        return cls(
            members,
            window_size,
            snapshot,
            bool(retain_after_run),
            tuple(topology),
            names,
            memory_source,
            configs,
            bindings,
        )

    def urma_config(self) -> UrmaConfig:
        for _, config in self.workspace_configs:
            if isinstance(config, UrmaConfig):
                return config
        return UrmaConfig()

    def ccu_config(self) -> CcuConfig:
        for _, config in self.workspace_configs:
            if isinstance(config, CcuConfig):
                return config
        return CcuConfig()

    def rdma_config(self) -> RdmaConfig:
        for _, config in self.workspace_configs:
            if isinstance(config, RdmaConfig):
                return config
        return RdmaConfig()

    def workspace_mask(self) -> int:
        return sum(1 << ("sdma", "urma", "rdma", "ccu").index(name) for name in self.workspace_engines)

    def specs(self) -> list[CommBufferSpec]:
        from .task_interface import CommBufferSpec  # noqa: PLC0415

        return [CommBufferSpec(*buffer) for buffer in self.buffers]

    def difference(self, other: DomainConfig) -> str:
        for item in fields(self):
            before, after = getattr(self, item.name), getattr(other, item.name)
            if before != after:
                return f"{item.name}: {before!r} != {after!r}"
        return ""


class HostBufferMapping(HostSharedMemory):
    """Borrow an L2-owned POSIX window through the standard SharedMemory API.

    L3 only closes its mapping. Creation and unlink belong to the native L2
    domain, so Python's resource tracker must not claim the backing.
    """

    def __init__(self, name: str, size: int):
        if not name or len(name) > 31 or not all(c.isascii() and (c.isalnum() or c in "_-") for c in name):
            raise ValueError("invalid Host domain shared memory name")
        try:
            super().__init__(name=name, create=False, track=False)
        except TypeError:  # Python < 3.13 has no per-instance tracking switch.
            super().__init__(name=name, create=False)
            resource_tracker.unregister(self._name, "shared_memory")
        if size <= 0 or self.size < size:
            self.close()
            raise ValueError("Host domain shared memory is smaller than the mapped window")

    def unlink(self) -> None:
        raise RuntimeError("Host domain shared memory belongs to L2; use domain.release()")
