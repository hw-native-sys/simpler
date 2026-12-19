# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-worker placement for Direct L2 Regions."""

from __future__ import annotations

from dataclasses import dataclass
from ipaddress import ip_address
from re import fullmatch
from typing import Literal

Transport = Literal["auto", "tcp", "urma"]


@dataclass(frozen=True)
class HostLink:
    """Per-peer Host NIC names and local URMA EID indexes."""

    source: str
    target: str
    source_index: int = 0
    target_index: int = 0

    def __post_init__(self):
        for name in (self.source, self.target):
            if not isinstance(name, str) or not fullmatch(r"[A-Za-z0-9_.:-]{1,127}", name):
                raise ValueError("invalid Host NIC name")
        for index in (self.source_index, self.target_index):
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 2**32:
                raise ValueError("invalid Host NIC index")


@dataclass(frozen=True)
class RegionRoute:
    """TCP addresses select the data network independently of the MPI launcher."""

    payload: Transport = "auto"
    counter: Transport = "auto"
    urma: HostLink | None = None
    tcp_source: str | None = None
    tcp_target: str | None = None

    def __post_init__(self):
        if self.urma is not None and not isinstance(self.urma, HostLink):
            raise ValueError("urma requires a HostLink")
        for mode in (self.payload, self.counter):
            if mode not in ("auto", "tcp", "urma"):
                raise ValueError("Region transport must be auto, tcp or urma")
        if (self.tcp_source is None) != (self.tcp_target is None):
            raise ValueError("TCP source and target must be configured together")
        if self.tcp_source is not None and self.tcp_target is not None:
            addresses = (self.tcp_source, self.tcp_target)
            if not all(isinstance(s, str) for s in addresses):
                raise ValueError("TCP endpoints require numeric IP addresses")
            a, b = map(ip_address, addresses)
            if a.version != b.version or any(ip.is_unspecified or ip.is_multicast for ip in (a, b)):
                raise ValueError("TCP endpoints require unicast addresses of the same family")
