#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch L4, its L3 children and one MPI rank for each assigned L2 device."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from simpler.mpi_direct_cleanup import MpiDirectCleanupReport
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology


def _parse_devices(value: str, *, label: str) -> tuple[int, ...]:
    device_ids = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not device_ids or any(device_id < 0 for device_id in device_ids):
        raise ValueError(f"{label} device list must contain non-negative ids")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError(f"{label} device list must not contain duplicates")
    return device_ids


def _check_cleanup_reports(topology: MpiDirectTopology, reports: dict[int, MpiDirectCleanupReport]) -> None:
    expected = [
        (0, None, f"L{topology.controller_level}"),
        *((spec.rank, spec.worker_id, spec.report_role) for spec in topology.executors),
    ]
    if set(reports) != {rank for rank, _worker_id, _role in expected}:
        raise AssertionError(f"incomplete cleanup report ranks: {sorted(reports)}")
    reference = reports[0]
    if not reference.job_id or reference.session_id <= 0:
        raise AssertionError("invalid cleanup job/session identity")
    for rank, worker_id, role in expected:
        report = reports[rank]
        if (report.rank, report.worker_id, report.role, report.job_id, report.session_id) != (
            rank,
            worker_id,
            role,
            reference.job_id,
            reference.session_id,
        ):
            raise AssertionError(f"rank {rank} cleanup identity mismatch: {report}")
        if report.sequence != 2:
            raise AssertionError(f"rank {rank} incomplete cleanup report: sequence={report.sequence}")
        expected_command = "not_observed" if rank == 0 else "observed"
        if report.command != expected_command:
            raise AssertionError(f"rank {rank} shutdown command mismatch: {report.command}")
        if report.cleanup != "succeeded" or report.failures:
            raise AssertionError(f"rank {rank} cleanup did not succeed: {report}")


def run_tree(  # noqa: PLR0913 -- shared CLI options for the scene-test launcher
    controller_target: str,
    *,
    l3_startup_hook: str | None = None,
    parameters: dict | None = None,
    image_directory: str | None = None,
    local_host: str,
    remote_host: str | None = None,
    python_executable: str,
    local_devices: str,
    remote_devices: str | None = None,
    platform: str = "a2a3",
    runtime: str = "tensormap_and_ringbuffer",
    comm_profile: str = "a3-fabric-v1",
    startup_timeout: float = 180.0,
    session_timeout: float = 120.0,
    mpirun_path: str = "mpirun",
    launcher_family: str = "auto",
    health_timeout: float | None = None,
) -> int:
    local_ids = _parse_devices(local_devices, label="local")
    placements = [(local_host, local_ids)]
    if remote_host is not None:
        if remote_devices is None:
            raise ValueError("the remote L3 needs a device assignment")
        placements.append((remote_host, _parse_devices(remote_devices, label="remote")))
    topology = {
        "controller_rank": 0,
        "controller_host": local_host,
        "startup_timeout_s": float(startup_timeout),
        "session_timeout_s": float(session_timeout),
        "heartbeat_interval_s": 1.0,
        "max_pending_frame_bytes": 64 * 1024 * 1024,
        "launcher_args": ["-wdir", "/tmp"] if local_host != remote_host and remote_host is not None else [],
        "executor_ranks": [],
    }
    executors = topology["executor_ranks"]

    for worker_id, (host, devices) in enumerate(placements):
        parent_rank = len(executors) + 1
        executors.append(
            {
                "rank": parent_rank,
                "level": 3,
                "parent_rank": 0,
                "worker_id": worker_id,
                "host": host,
                "platform": platform,
                "runtime": runtime,
                "comm_profile": comm_profile,
            }
        )
        for child_id, device_id in enumerate(devices):
            executors.append(
                {
                    "rank": len(executors) + 1,
                    "level": 2,
                    "parent_rank": parent_rank,
                    "worker_id": child_id,
                    "host": host,
                    "platform": platform,
                    "runtime": runtime,
                    "comm_profile": comm_profile,
                    "device_ids": [device_id],
                }
            )
    if health_timeout is not None:
        topology["health_timeout_s"] = float(health_timeout)
    with tempfile.TemporaryDirectory(prefix="simpler-mpi-direct-") as directory:
        topology_path = Path(directory) / "topology.json"
        topology_path.write_text(json.dumps(topology), encoding="utf-8")
        reports: dict[int, MpiDirectCleanupReport] = {}
        if image_directory is not None:
            parameters = {**(parameters or {}), "image_directory": str(Path(image_directory).resolve())}
        startup = {0: {"parameters": parameters}} if parameters is not None else {}
        if l3_startup_hook:
            for child in MpiDirectTopology.from_dict(topology).children_of(0):
                startup[child.rank] = {"startup_hook": {"import_path": l3_startup_hook, "parameters": {}}}
        result = run_supervisor(
            str(topology_path),
            controller_target,
            startup_by_rank=startup,
            mpirun_path=mpirun_path,
            launcher_family=launcher_family,
            python_executable=python_executable,
            cleanup_reports=reports,
        )
        if result == 0:
            _check_cleanup_reports(MpiDirectTopology.from_dict(topology), reports)
            print(f"{controller_target.split('.')[-2]} cleanup reports passed")
        return result


def parse_tree_args(description, default_devices="0,1") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--local-host", required=True, help="L4/rank-0 machine address")
    parser.add_argument("--remote-host", required=True, help="peer L3 machine address")
    parser.add_argument("--python", dest="python_executable", required=True)
    parser.add_argument("--local-devices", default=default_devices)
    parser.add_argument("--remote-devices", default=default_devices)
    parser.add_argument("--image-directory", help="Directory populated by examples.workers.l4.prepare_images")
    parser.add_argument("--platform", default="a2a3")
    parser.add_argument("--runtime", default="tensormap_and_ringbuffer")
    parser.add_argument("--comm-profile", default="a3-fabric-v1")
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--session-timeout", type=float, default=120.0)
    parser.add_argument(
        "--health-timeout", type=float, default=None, help="Missing-heartbeat timeout; defaults to --session-timeout"
    )
    parser.add_argument("--mpirun-path", default="mpirun")
    parser.add_argument("--launcher-family", choices=("auto", "openmpi", "mpich"), default="auto")
    return parser.parse_args()
