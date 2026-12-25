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

from simpler import Worker, WorkerSpec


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


def make_worker(  # noqa: PLR0913 -- shared two-host CLI options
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
    comm_profile: str | None = None,
    health_timeout: float | None = None,
) -> tuple[Worker, list[tuple[int, int]]]:
    """Return the L4 Worker and its (L3 worker ID, L2 worker ID) domain members."""
    children = []
    for node, (host, devices) in enumerate(((local_host, local_devices), (remote_host, remote_devices))):
        ids = [int(device) for device in devices.split(",") if device.strip()]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"L3 worker {node} requires a non-empty list of distinct devices")
        if devices_per_host is not None and len(ids) != devices_per_host:
            raise ValueError(f"L3 worker {node} requires {devices_per_host} devices")
        children.append(WorkerSpec(3, host=host, children=[WorkerSpec(2, device_id=device) for device in ids]))
    options = {} if health_timeout is None else {"health_timeout_s": health_timeout}
    worker = Worker(
        WorkerSpec(4, host=local_host, children=children),
        platform=platform,
        runtime=runtime,
        comm_profile=comm_profile,
        transport="mpi",
        mpi_python_executable=python_executable,
        startup_timeout_s=startup_timeout,
        session_timeout_s=session_timeout,
        **options,
    )
    members = [(stage.worker_id, chip.worker_id) for stage in worker.topology.workers for chip in stage.workers]
    return worker, members
