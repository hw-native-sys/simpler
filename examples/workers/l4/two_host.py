# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct MPI placement shared by the two-host L4 examples."""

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
) -> Worker:
    def node(name, host, devices):
        chips = [WorkerSpec(2, device_id=int(device)) for device in devices.split(",")]
        if devices_per_host is not None and len(chips) != devices_per_host:
            raise ValueError(f"{name} requires {devices_per_host} devices")
        return WorkerSpec(3, name=name, host=host, children=chips)

    tree = WorkerSpec(
        4,
        host=local_host,
        children=[node("local", local_host, local_devices), node("remote", remote_host, remote_devices)],
    )
    return Worker(
        tree,
        platform=platform,
        runtime=runtime,
        transport="mpi",
        mpi_python_executable=python_executable,
        startup_timeout_s=startup_timeout,
        session_timeout_s=session_timeout,
    )
