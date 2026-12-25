# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware requirements for locally allocated test devices."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from . import a3_fabric

_hardware_properties = ContextVar("hardware_properties", default=None)


@contextmanager
def record_hardware(properties):
    """Attach setup probes and Worker checks to the allocating pytest item."""
    token = _hardware_properties.set(properties)
    try:
        yield
    finally:
        _hardware_properties.reset(token)


def _record_probe(name, devices, values):
    properties = _hardware_properties.get()
    if properties is not None:
        properties.append(("hardware_probe", f"{name}={json.dumps(dict(zip(devices, values)))}"))


@dataclass(frozen=True)
class Requirement:
    platform: str
    reason: str
    probe: Callable[[Sequence[int]], tuple[Sequence[str | int], bool]]


def _fabric(devices):
    families = ["A3" if a3_fabric.supports_a3_fabric(device) else "A2" for device in devices]
    _record_probe("device_family", devices, families)
    return families, "A2" not in families


def _probe_devices(script, label, devices, *args):
    probe = Path(__file__).with_name(script)
    result = subprocess.run(
        [sys.executable, str(probe), *args, *map(str, devices)], capture_output=True, text=True, timeout=30, check=False
    )
    if result.returncode:
        raise RuntimeError(f"{label} probe failed for {devices}: {result.stderr}")
    try:
        # ACL may print diagnostics before the final JSON line.
        values = json.loads(result.stdout.splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"Invalid {label} probe output for {devices}: {result.stdout!r}") from exc
    if not isinstance(values, list) or len(values) != len(devices):
        raise RuntimeError(f"Invalid {label} results for {devices}: {values!r}")
    return values


def _a5_fabric(devices):
    pods = _probe_devices("probe_host_link.py", "A5 SuperPoD", devices, "--superpod")
    if any(type(pod) is not int or not -1 <= pod <= 0xFFFFFFFF for pod in pods):
        raise RuntimeError(f"Invalid A5 SuperPoD IDs for {devices}: {pods!r}")
    _record_probe("superpod_id", devices, pods)
    return pods, len(set(pods)) == 1 and 0 <= pods[0] < 0xFFFFFFFF


def host_sdma_capabilities(devices):
    """Return ordered mapping flags for both transfer selection and rejection checks."""
    values = _probe_devices("probe_host_sdma.py", "Host SDMA", devices)
    if any(type(value) is not int or value not in (0, 1) for value in values):
        raise RuntimeError(f"Invalid Host SDMA capabilities for {devices}: {values!r}")
    _record_probe("host_sdma_mapping", devices, values)
    return values


def _host_sdma_mapping(devices):
    values = host_sdma_capabilities(devices)
    return values, 0 not in values


def _host_links(devices):
    links = _probe_devices("probe_host_link.py", "Host link", devices)
    if any(link not in ("PCIe", "UB", "HCCS") for link in links):
        raise RuntimeError(f"Invalid Host links for {devices}: {links!r}")
    _record_probe("host_link", devices, links)
    return links


def _host_urma_read(devices):
    links = _host_links(devices)
    return links, "PCIe" not in links


# Exact coverage exceptions. Runtime diagnostics belong in the test output.
REQUIREMENTS = {
    "a3_fabric": Requirement("a2a3", "Direct MPI device domains require A3 Fabric on all allocated devices", _fabric),
    "a5_fabric": Requirement("a5", "Direct MPI device domains require a shared valid A5 SuperPoD", _a5_fabric),
    "fabric_export": Requirement(
        "a2a3", "L4 Device domains require Fabric V2 handle export (ACL_ERROR_RT_FEATURE_NOT_SUPPORT)", _fabric
    ),
    "host_sdma_mapping": Requirement("a2a3", "Host SDMA unsupported on the allocated devices", _host_sdma_mapping),
    "host_urma_read": Requirement(
        "a5", "Cross-rank URMA reads of Host memory hit an ACK timeout with a PCIe Host-Device link", _host_urma_read
    ),
}


def unsupported_reason(requirement, platform, devices):
    """Probe every device before deciding whether an exact skip applies."""
    spec = REQUIREMENTS[requirement]
    target = spec.platform
    if platform == target + "sim":
        return None
    if platform != target or not devices or len(set(devices)) != len(devices):
        raise ValueError(f"{requirement} requires distinct allocated {target} devices, got {platform} {devices}")
    facts, supported = spec.probe(devices)
    print(f"{requirement}: {dict(zip(devices, facts))}", flush=True)
    return None if supported else spec.reason


def fabric_transport(platform, devices, requested=None):
    """Keep explicit mailbox and simulation device-free. Never downgrade explicit MPI."""
    if platform != "a2a3" or requested == "mailbox":
        return requested
    reason = unsupported_reason("a3_fabric", platform, devices)
    if reason is None:
        return requested
    if requested == "mpi":
        raise RuntimeError(reason)
    print(f"Selecting mailbox: {reason}", flush=True)
    return "mailbox"


def verify_l2_transport(worker, transport, device_count, *, platform=None):
    """Validate the initialized chip endpoints before reporting a backend."""
    mpi_ids = worker._mpi_direct_worker_ids
    if (
        platform is not None
        and transport in (None, "auto")
        and (platform not in ("a2a3", "a2a3sim") or sys.platform != "linux")
    ):
        transport = "mailbox"
    expected = [] if transport == "mailbox" else list(range(device_count))
    if mpi_ids != expected:
        raise RuntimeError(f"Expected Direct MPI L2 worker IDs {expected}, got {mpi_ids}")
    actual = "direct_mpi" if mpi_ids else "mailbox"
    properties = _hardware_properties.get()
    if properties is not None:
        properties.append(("l2_transport", actual))
    print(f"l2_transport={actual}", flush=True)
    return actual
