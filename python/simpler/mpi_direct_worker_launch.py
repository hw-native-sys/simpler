# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Own the Direct MPI job started by a root Worker."""

from __future__ import annotations

import atexit
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from ipaddress import IPv4Address
from typing import Any, TypeVar

from ._runtime_env import RuntimeEnvFields
from .mpi_direct_cleanup import (
    SUPERVISOR_EXIT_GRACE_S,
    MpiDirectCleanupReport,
    _RankCleanupReporter,
    _RankFailureDrain,
    cleanup_failure,
)
from .mpi_direct_protocol import _gate_recv, _gate_send
from .mpi_direct_runtime import (
    _cluster_id,
    _import_mpi,
    _init_mpi,
    _L3SchedulerProgress,
    _make_hub,
    _native_progress_type,
)
from .mpi_direct_topology import (
    MpiDirectTopology,
    _normalize_device_ips,
    build_l3_mpi_topology,
    direct_mpi_comm_profile,
    supports_direct_mpi,
)

_T = TypeVar("_T")
_mpi: Any = None
_thread_multiple = False
_mpi_lock = threading.Lock()
_mpi_rendezvous_lock = threading.Lock()
_active_sessions: set[int] = set()
_restart_required = False
_retained_progress: list[_L3SchedulerProgress] = []


def _source_address(peer: str) -> str | None:
    """Ask the kernel for the route's source address without sending a packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect((peer, 9))
        except OSError:
            return None
        return str(probe.getsockname()[0])


def _resolve_placement(
    device_ids: Sequence[int],
    device_ips: Sequence[str | None] | None,
    controller_host: str | None,
    subworkers: Sequence[tuple[int, str | None]],
) -> tuple[str, list[tuple[str, int]], tuple[tuple[int, str], ...]]:
    devices = tuple(device_ids)
    if any(type(device) is not int or not 0 <= device < 2**31 for device in devices):
        raise ValueError("device_ids must contain non-negative int32 values")
    controller = str(IPv4Address(controller_host)) if controller_host is not None else None
    addresses = _normalize_device_ips(device_ips, len(devices))
    routes = {
        ip: _source_address(ip)
        for ip in dict.fromkeys(addresses + tuple(ip for _, ip in subworkers))
        if ip is not None and ip != controller and not IPv4Address(ip).is_loopback
    }
    peers = {ip: source for ip, source in routes.items() if ip != source}
    if controller is None:
        sources = set(peers.values())
        if None in sources:
            raise ValueError("cannot select a route to every remote host; set controller_host explicitly")
        if len(sources) > 1:
            raise ValueError("remote hosts use different local addresses; set controller_host explicitly")
        controller = next(iter(sources), None) or "127.0.0.1"

    def host(ip: str | None) -> str:
        return ip if ip is not None and ip in peers else controller

    placement = [(host(ip), device) for device, ip in zip(devices, addresses)]
    return controller, placement, tuple((sub_id, host(ip)) for sub_id, ip in subworkers)


def _timed_mpi_call(operation: str, deadline: float, call: Callable[[], _T]) -> _T:
    result: list[_T] = []
    failures: list[BaseException] = []

    def run() -> None:
        try:
            result.append(call())
        except BaseException as exc:  # noqa: BLE001 -- transfer the original exception to the caller
            failures.append(exc)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"{operation} exceeded the Worker deadline")
    thread = threading.Thread(target=run, name="simpler-mpi-rendezvous", daemon=True)
    thread.start()
    thread.join(remaining)
    if thread.is_alive():
        raise TimeoutError(
            f"{operation} exceeded the Worker deadline; restart the application before starting MPI again"
        )
    if failures:
        raise failures[0]
    return result[0]


def _finalize_mpi() -> None:
    with _mpi_lock:
        if _mpi is not None and not _restart_required and not _active_sessions:
            _mpi.Finalize()


def _init_singleton_mpi(mpi, platform: str) -> None:
    global _mpi, _thread_multiple  # noqa: PLW0603 -- a process has one MPI singleton lifetime
    if _mpi is None:
        _init_mpi(mpi, 0, 1, platform=platform, concurrent=True)
        _thread_multiple = mpi.Query_thread() >= mpi.THREAD_MULTIPLE
        _mpi = mpi
        atexit.register(_finalize_mpi)


def _check_mpi_launch():
    if sys.platform != "linux":
        raise RuntimeError("automatic MPI launch requires Linux with MPICH")
    if _restart_required:
        raise RuntimeError("restart the application before starting another MPI Worker")
    if _mpi is None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("initialize the first MPI Worker on the application main thread")
        mpi = _import_mpi()
        if mpi.get_vendor()[0] != "MPICH":
            raise RuntimeError("automatic MPI launch from Worker.init() requires MPICH")
        if _native_progress_type().library_version().strip() != mpi.Get_library_version().strip():
            raise RuntimeError("Simpler and mpi4py must use the same MPI library for Direct MPI")
        return mpi
    if not _thread_multiple:
        if _active_sessions:
            raise RuntimeError("concurrent MPI Workers require MPICH with MPI_THREAD_MULTIPLE support")
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("initializing an MPI Worker off the main thread requires MPI_THREAD_MULTIPLE")
    return _mpi


class _WorkerMpiLaunch:
    def __init__(
        self,
        config: dict[str, Any],
        controller_host: str | None,
        device_ips: Sequence[str | None] | None = None,
        *,
        subworkers: Sequence[tuple[int, str | None]] = (),
        python_executable: str | None = None,
        l4_deployment: dict[str, Any] | None = None,
    ) -> None:
        if python_executable is not None and (
            not isinstance(python_executable, str) or not os.path.isabs(python_executable)
        ):
            raise ValueError("mpi_python_executable must be an absolute path on every MPI host")
        self._python_executable = python_executable
        deployment = (
            self._build_l3_deployment(config, controller_host, device_ips, subworkers)
            if l4_deployment is None
            else dict(l4_deployment)
        )
        if "startup_timeout_s" in config:
            deployment["startup_timeout_s"] = config["startup_timeout_s"]
        if "remote_session_timeout_s" in config:
            deployment["session_timeout_s"] = config["remote_session_timeout_s"]
        self.topology = MpiDirectTopology.from_dict(deployment)
        self._deployment = deployment
        self.session_id = secrets.randbits(64) or 1
        self.hub = _make_hub(self.topology, 0, self.session_id)
        self.cluster_id = _cluster_id(self.session_id)
        self._proc: subprocess.Popen | None = None
        self._control: socket.socket | None = None
        self._reporter: _RankCleanupReporter | None = None
        self._failure: _RankFailureDrain | None = None
        self._progress: _L3SchedulerProgress | None = None
        self._intercomm: Any = None
        self._world: Any = None
        self._owns_mpi = False
        self._admission_started = False
        self._failure_timeout_s = self.topology.session_timeout_s
        self._closed = False

    @staticmethod
    def _build_l3_deployment(
        config: dict[str, Any],
        controller_host: str | None,
        device_ips: Sequence[str | None] | None,
        subworkers: Sequence[tuple[int, str | None]],
    ) -> dict[str, Any]:
        host, placement, resolved_subworkers = _resolve_placement(
            config.get("device_ids", ()), device_ips, controller_host, subworkers
        )
        platform = config.get("platform", "a2a3")
        runtime = config.get("runtime", "tensormap_and_ringbuffer")
        if not supports_direct_mpi(platform, runtime):
            raise ValueError(
                "automatic MPI launch requires A2/A3 with a tensor-map or host-built graph runtime "
                "or A5 with tensormap_and_ringbuffer"
            )
        profile = direct_mpi_comm_profile(platform)
        if config.get("comm_profile", profile) != profile:
            raise ValueError("Worker.comm_profile does not match the MPI deployment platform")
        deployment = build_l3_mpi_topology(
            host,
            placement,
            platform=platform,
            runtime=runtime,
            comm_profile=profile,
            global_device_ranks=tuple(config.get("global_device_ranks", ())),
            num_sub_workers=0 if subworkers else config.get("num_sub_workers", 0),
            subworkers=resolved_subworkers,
        )
        if config.get("collect_across_runs", False):
            for executor in deployment["executor_ranks"]:
                executor["collect_across_runs"] = True
        config.update(platform=platform, runtime=runtime, comm_profile=profile, device_ids=(), global_device_ranks=())
        return deployment

    def set_runtime_env(self, runtime_env) -> MpiDirectTopology:
        capacities = RuntimeEnvFields.from_env(runtime_env) if runtime_env is not None else None
        executors = tuple(
            replace(spec, runtime_env=capacities) if spec.device_ids else spec for spec in self.topology.executors
        )
        self.topology = replace(self.topology, executors=executors)
        self._deployment["executor_ranks"] = [spec.to_dict() for spec in executors]
        return self.topology

    def check_startup_capabilities(self) -> None:
        with _mpi_lock:
            _check_mpi_launch()

    def failed(self) -> bool:
        return (self._failure is not None and self._failure.requested.is_set()) or (
            self._proc is not None and self._proc.poll() is not None
        )

    def _spawn(self) -> socket.socket:
        control, child = socket.socketpair()
        self._control = control
        with child, tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json") as deployment:
            json.dump(self._deployment, deployment)
            deployment.flush()
            # The descriptor pins the topology until the supervisor finishes opening it.
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "simpler.mpi_direct_supervisor",
                    "--external-controller",
                    str(child.fileno()),
                    f"/proc/self/fd/{deployment.fileno()}",
                    str(self.session_id),
                    self._python_executable or "",
                ],
                pass_fds=(child.fileno(), deployment.fileno()),
                start_new_session=True,
            )
        return control

    def start(self, deadline: float) -> _L3SchedulerProgress:
        global _restart_required  # noqa: PLW0603 -- a timed-out native rendezvous can outlive this Worker
        with _mpi_lock:
            mpi = _check_mpi_launch()
            _init_singleton_mpi(mpi, self.topology.controller_platform)
            _active_sessions.add(self.session_id)
            self._owns_mpi = True
        control = self._spawn()
        identity = _gate_recv(control, deadline)
        if identity.get("state") != "prepared":
            raise RuntimeError(f"MPI Worker launch failed: {identity.get('error', 'unexpected supervisor response')}")
        job_id, token, port = identity["job_id"], identity["token"], identity["cleanup_port"]
        if not isinstance(job_id, str) or not isinstance(token, str) or not isinstance(port, int):
            raise RuntimeError("invalid MPI Worker supervisor identity")
        self._failure_timeout_s = identity["failure_timeout_s"]
        self._reporter = _RankCleanupReporter(
            self.topology.controller_host,
            port,
            token,
            MpiDirectCleanupReport(job_id, self.session_id, 0, None, f"L{self.topology.controller_level}"),
        )

        def join():
            with _mpi_rendezvous_lock:
                rendezvous = mpi.COMM_SELF.Dup()
            try:
                rendezvous.Set_errhandler(mpi.ERRORS_RETURN)
                name = mpi.Open_port()
                try:
                    _gate_send(control, {"mpi_port": name})
                    intercomm = rendezvous.Accept(name, root=0)
                    return intercomm, intercomm.Merge(high=False)
                finally:
                    mpi.Close_port(name)
            finally:
                rendezvous.Free()

        try:
            control.settimeout(max(0.001, deadline - time.monotonic()))
            self._intercomm, self._world = _timed_mpi_call("MPI dynamic join", deadline, join)
            self._world.Set_errhandler(mpi.ERRORS_RETURN)
            if self._world.Get_rank() != 0 or self._world.Get_size() != self.topology.world_size:
                raise RuntimeError("joined MPI controller rank does not match the topology")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("MPI join finished after the Worker startup deadline")
            self._failure = _RankFailureDrain(self._reporter)
            if self.topology.controller_level == 4:
                hub = self.hub
                self._failure.start(transport_error=lambda: hub.terminal_error, watch_deadline=deadline)
            else:
                self._failure.start()
            control.settimeout(remaining)
            self._admission_started = True
            _gate_send(control, {"state": "joined"})
            self._progress = _L3SchedulerProgress(
                mpi, self._world, self.hub, self.topology, failure=self._failure, external_controller=True
            )
            return self._progress
        except BaseException:
            with _mpi_lock:
                _restart_required = True
            raise

    def _disconnect(self) -> None:
        self._world.Free()
        self._intercomm.Disconnect()

    def _finish_job(self, proc: subprocess.Popen, deadline: float) -> None:
        progress = self._progress
        if progress is not None:
            if not self.hub.all_routes_shutdown or progress.draining_failure or self.hub.terminal_error:
                raise RuntimeError("MPI Worker shutdown could not confirm every child route")
            progress.stop(max(0.001, deadline - time.monotonic()))
            _timed_mpi_call("MPI disconnect", deadline, self._disconnect)
        if self._reporter is not None:
            failures = ["MPI Worker startup did not complete"] if progress is None else []
            self._reporter.finish(failures)
        if progress is not None and proc.wait(timeout=max(0.001, deadline - time.monotonic())) != 0:
            raise RuntimeError(f"MPI Worker supervisor exited with status {proc.returncode}")

    @property
    def supervisor_exited(self) -> bool:
        """Whether the owned job has crossed the local Host keepalive barrier."""
        return self._proc is not None and self._proc.poll() is not None

    def close(self, *, startup_abort: bool) -> None:
        global _restart_required  # noqa: PLW0603 -- prevent reusing a process with outstanding MPI operations
        if self._closed:
            if not startup_abort and self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("MPI Worker supervisor is still draining; retry close after it exits")
            return
        self._closed = True
        proc, control, progress, reporter = self._proc, self._control, self._progress, self._reporter
        if proc is None or control is None:
            if control is not None:
                control.close()
            self._release_mpi_session()
            return
        deadline = time.monotonic() + self.topology.session_timeout_s
        error: BaseException | None = None
        try:
            self._finish_job(proc, deadline)
        except BaseException as exc:  # noqa: BLE001 -- release the supervisor and preserve the first cleanup error
            error = exc
            if progress is not None:
                with _mpi_lock:
                    _restart_required = True
                    _retained_progress.append(progress)
            if reporter is not None:
                reporter.finish([cleanup_failure("MPI Worker close", exc)])
        finally:
            control.close()
            if self._failure is not None:
                self._failure.close()
            if self._admission_started and proc.poll() is None:
                # Keep the job allocation until the supervisor can collect device cleanup reports.
                if self.topology.has_a2a3_devices:
                    # Disconnect can itself trigger the drain.
                    deadline = time.monotonic() + self._failure_timeout_s + SUPERVISOR_EXIT_GRACE_S
                try:
                    proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    if error is None:
                        error = exc
            if proc.poll() is None:
                threading.Thread(target=proc.wait, name="simpler-mpi-supervisor-reap", daemon=True).start()
            self._release_mpi_session()
        if error is not None and not startup_abort:
            raise error

    def _release_mpi_session(self) -> None:
        if self._owns_mpi:
            with _mpi_lock:
                _active_sessions.discard(self.session_id)
                self._owns_mpi = False
