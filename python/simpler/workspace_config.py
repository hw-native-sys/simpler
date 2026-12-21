# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Immutable communication workspace engine configuration."""

from __future__ import annotations

import ipaddress
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class SdmaConfig:
    """SDMA resources with the provider's default configuration."""


@dataclass(frozen=True)
class RdmaConfig:
    """Per-domain QP budget and optional device RoCE addresses in member order."""

    qp_num: int = 1
    base_port: int | None = None
    roce_ips: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("qp_num", "base_port"):
            value = getattr(self, name)
            if name == "base_port" and value is None:
                continue
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer, not bool")
            object.__setattr__(self, name, operator.index(value))
        if not 1 <= self.qp_num <= 8:
            raise ValueError("qp_num must be between 1 and 8")
        if self.base_port is not None and not 1 <= self.base_port <= 65535:
            raise ValueError("base_port must be between 1 and 65535")
        if isinstance(self.roce_ips, str):
            raise TypeError("roce_ips must be a sequence of device IP literals")
        addresses = tuple(self.roce_ips)
        if any(not isinstance(address, str) for address in addresses):
            raise TypeError("roce_ips must contain strings")
        for address in addresses:
            try:
                encoded = address.encode("ascii")
            except UnicodeEncodeError as error:
                raise ValueError("roce_ips must contain ASCII device addresses") from error
            if len(encoded) >= 64 or b"\0" in encoded:
                raise ValueError("roce_ips entries must use fewer than 64 ASCII bytes without NUL")
            if "%" in address:
                raise ValueError("roce_ips must not include an IPv6 scope identifier")
        parsed = tuple(ipaddress.ip_address(address) for address in addresses)
        if len({address.version for address in parsed}) > 1:
            raise ValueError("roce_ips must use the same IP family for every rank")
        canonical = tuple(str(address) for address in parsed)
        if len(set(canonical)) != len(canonical):
            raise ValueError("roce_ips must contain distinct device addresses")
        object.__setattr__(self, "roce_ips", canonical)


@dataclass(frozen=True)
class CcuConfig:
    """Per-domain CCU execution mode: ``sched`` (default) or ``ms``."""

    mode: str = "sched"

    def __post_init__(self):
        if not isinstance(self.mode, str):
            raise TypeError("CCU mode must be a string: 'ms' or 'sched'")
        if self.mode not in ("ms", "sched"):
            raise ValueError("CCU mode must be 'ms' or 'sched'")


@dataclass(frozen=True)
class UrmaConfig:
    """PER_PEER queues per AIV; sq_depth requests provider depth (zero selects its default).

    Effective SQ capacity is provider-reported and can differ from the request.
    """

    jetties_per_aiv: int = 1
    sq_depth: int = 0

    def __post_init__(self):
        for name in ("jetties_per_aiv", "sq_depth"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer, not bool")
            object.__setattr__(self, name, operator.index(value))
        if not 1 <= self.jetties_per_aiv <= 8:
            raise ValueError("jetties_per_aiv must be between 1 and 8; the device also limits rows per peer")
        if self.sq_depth != 0 and (self.sq_depth < 1 or self.sq_depth > 65536 or self.sq_depth & (self.sq_depth - 1)):
            raise ValueError("sq_depth must be zero or a power of two at most 65536")


WorkspaceEngineConfig = Union[SdmaConfig, UrmaConfig, RdmaConfig, CcuConfig]
WorkspaceEngines = Union[Sequence[str], Mapping[str, WorkspaceEngineConfig]]
_CONFIG_TYPES = {"sdma": SdmaConfig, "urma": UrmaConfig, "rdma": RdmaConfig, "ccu": CcuConfig}


def normalize_workspace_configs(workspace_engines) -> tuple[tuple[str, WorkspaceEngineConfig], ...]:
    if isinstance(workspace_engines, str) or workspace_engines is None:
        raise TypeError("workspace_engines must be a sequence of engine names or a configuration mapping")
    names = tuple(workspace_engines)
    if any(not isinstance(name, str) or name not in _CONFIG_TYPES for name in names) or len(set(names)) != len(names):
        raise ValueError("workspace_engines requires distinct names from sdma, urma, rdma, ccu")
    if "urma" in names and len(names) > 1:
        raise ValueError("URMA requires a dedicated domain")
    if "rdma" in names and len(names) > 1:
        raise ValueError("RDMA domains do not map peer windows; use separate domains for other engines")
    configs = []
    for name in sorted(names):
        config = workspace_engines[name] if isinstance(workspace_engines, Mapping) else _CONFIG_TYPES[name]()
        if type(config) is not _CONFIG_TYPES[name]:
            raise TypeError(f"workspace_engines[{name!r}] requires {_CONFIG_TYPES[name].__name__}")
        configs.append((name, config))
    return tuple(configs)


def normalize_workspace_engines(workspace_engines) -> tuple[str, ...]:
    return tuple(name for name, _ in normalize_workspace_configs(workspace_engines))
