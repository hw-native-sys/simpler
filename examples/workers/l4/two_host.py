# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct MPI placement shared by the two-host L4 examples."""

from __future__ import annotations

import argparse

from simpler.worker import Worker


def parse_args(description, default_devices: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--local-host", required=True, help="IPv4 address of the application and first L3")
    parser.add_argument("--remote-host", required=True, help="IPv4 address of the second L3")
    parser.add_argument("--local-devices", default=default_devices, help="comma-separated device IDs on the first host")
    parser.add_argument(
        "--remote-devices", default=default_devices, help="comma-separated device IDs on the second host"
    )
    parser.add_argument("--python", dest="python_executable", help="Python or wrapper path on both hosts")
    parser.add_argument("--platform", default="a2a3")
    parser.add_argument("--runtime", default="tensormap_and_ringbuffer")
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--session-timeout", type=float, default=120.0)
    return parser.parse_args()


def make_worker(
    *,
    platform: str,
    runtime: str,
    local_host: str,
    remote_host: str,
    local_devices: str,
    remote_devices: str,
    python_executable: str | None = None,
    startup_timeout: float = 180.0,
    session_timeout: float = 120.0,
    devices_per_host: int | None = None,
) -> tuple[Worker, list[tuple[int, int]]]:
    """Return the L4 Worker and its (L3 worker ID, chip slot) domain members."""
    children = []
    members = []
    for node, (host, devices) in enumerate(((local_host, local_devices), (remote_host, remote_devices))):
        ids = [int(device) for device in devices.split(",")]
        if devices_per_host is not None and len(ids) != devices_per_host:
            raise ValueError(f"L3 worker {node} requires {devices_per_host} devices")
        children.append({"host": host, "device_ids": ids, "runtime": runtime})
        members.extend((node, slot) for slot in range(len(ids)))
    worker = Worker(
        level=4,
        platform=platform,
        deployment={"controller_host": local_host, "children": children},
        mpi_python_executable=python_executable,
        startup_timeout_s=startup_timeout,
        remote_session_timeout_s=session_timeout,
    )
    return worker, members
