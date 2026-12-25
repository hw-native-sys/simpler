# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rank-role runtime for direct MPI control between parent and child Workers."""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import importlib
import json
import math
import os
import runpy
import socket
import struct
import sys
import threading
import time
import traceback
from collections import deque
from ipaddress import IPv4Address
from pathlib import Path
from stat import S_ISDIR
from typing import TYPE_CHECKING, Any, Callable, TypedDict, cast

from ._parent_cancel import SessionCancellation
from ._runtime_env import unpack_runtime_env
from ._worker_tree import WorkerPlan, local_worker_ips, validate_local_ips
from .buffer_export import _ExternalExportsActive
from .comm_provider import ProviderRegionDrainUnconfirmed
from .mpi_direct_bootstrap import receive_startup
from .mpi_direct_cleanup import (
    SUPERVISOR_EXIT_GRACE_S,
    MpiDirectCleanupReport,
    _RankCleanupReporter,
    _RankFailureDrain,
    cleanup_failure,
)
from .mpi_direct_protocol import (
    MPI_DIRECT_STARTUP_TOKEN_ENV,
    MpiDirectTag,
    _assert_native_wire_constants,
    _gate_recv,
    _gate_send,
)
from .mpi_direct_topology import (
    MpiDirectExecutorSpec,
    MpiDirectTopology,
    load_runtime_manifest_data,
    supports_direct_mpi,
)
from .remote_l3_limits import FRAME_HEADER_BYTES, MAX_FRAME_BYTES, mpi_staging_limit

COMMAND_REQUEST_TAG = int(MpiDirectTag.COMMAND_REQUEST)
COMMAND_REPLY_TAG = int(MpiDirectTag.COMMAND_REPLY)
HEALTH_TAG = int(MpiDirectTag.HEALTH)
LIFECYCLE_TAG = int(MpiDirectTag.LIFECYCLE)
_MPI_GATE_RETRY_INTERVAL_S = 0.01
_RUNTIME_FAILURE = "MPI job is closing after a remote L2 command failure"
_SYS_CLASS = Path("/sys/class")

if TYPE_CHECKING:
    from .remote_l3_protocol import Frame, FrameHeader


class _UnconfirmedExecutorDrain(RuntimeError):
    pass


class _MpiDirectCleanupError(RuntimeError):
    pass


class _CommandLoopOptions(TypedDict, total=False):
    cancellation: SessionCancellation | None
    forward_mapped_host: bool
    task_scope: Callable[[Any], contextlib.AbstractContextManager[Any]]
    poll_staging: bool
    defer_early_launch: Callable[[int], bool]
    cleanup_errors: list[BaseException]
    task_completed: Callable[[], None] | None
    run_task: Callable[..., None]
    before_fatal_close: Callable[[BaseException], None]


def _launcher_rank() -> int:
    names = (
        "OMPI_COMM_WORLD_RANK",
        "PMI_RANK",
        "PMIX_RANK",
        "MV2_COMM_WORLD_RANK",
    )
    values = {name: int(os.environ[name]) for name in names if name in os.environ}
    if not values:
        if "SLURM_PROCID" in os.environ:
            return int(os.environ["SLURM_PROCID"])
        raise RuntimeError(f"MPI launcher did not provide a pre-init rank in any of {(*names, 'SLURM_PROCID')}")
    if len(set(values.values())) != 1:
        raise RuntimeError(f"MPI launcher rank variables disagree: {values}")
    return next(iter(values.values()))


def _validate_rank_host(topology: MpiDirectTopology, rank: int) -> None:
    # Addresses on this machine can belong to different branches of the tree.
    hosts = topology.hosts
    local = local_worker_ips(set(hosts))
    validate_local_ips(local)
    host = hosts[rank]
    if host in local:
        return
    try:
        IPv4Address(host)
    except ValueError:
        # Direct MPI also accepts hostnames resolved by the launcher.
        return
    raise ValueError(f"MPI rank {rank} host {host} is not assigned to this machine")


def _open_fds() -> tuple[tuple[int, tuple[int, int, int]], ...]:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        fd_dir = Path("/dev/fd")
    if not fd_dir.is_dir():
        raise RuntimeError("direct MPI executor requires /proc/self/fd or /dev/fd for launcher FD isolation")
    result = []
    for path in fd_dir.iterdir():
        if not path.name.isdigit() or int(path.name) < 3:
            continue
        fd = int(path.name)
        try:
            stat = os.fstat(fd)
        except OSError:
            continue
        result.append((fd, (stat.st_dev, stat.st_ino, stat.st_mode)))
    return tuple(sorted(result))


def _import_mpi():
    try:
        import mpi4py  # noqa: PLC0415

        mpi4py.rc.initialize = False
        mpi4py.rc.finalize = False
        mpi4py.rc.thread_level = "serialized"
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("direct MPI runtime requires the optional mpi4py dependency") from exc
    return MPI


def _a5_ucx_net_devices() -> str | None:
    # UCX 1.18 accepts an explicit device list, but no exclusion pattern.
    # Including every IPoURMA address can overflow mpi4py's MPICH port name.
    try:
        # Net devices link to directories. Class attributes such as bonding_masters are regular files.
        interfaces = [entry for entry in (_SYS_CLASS / "net").iterdir() if S_ISDIR(entry.stat().st_mode)]
        if not any(interface.name.startswith("ipourma") for interface in interfaces):
            return None
        devices = [
            interface.name
            for interface in interfaces
            if not interface.name.startswith("ipourma") and (interface / "operstate").read_text().strip() != "down"
        ]
        # The RDMA class is optional, but each enumerated adapter must expose its ports.
        try:
            adapters = list((_SYS_CLASS / "infiniband").iterdir())
        except FileNotFoundError:
            adapters = []
        for adapter in adapters:
            devices.extend(f"{adapter.name}:{port.name}" for port in (adapter / "ports").iterdir())
    except OSError:
        return None
    # UCX 1.18 tracks up to 64 comma-separated entries and treats "all" as a wildcard.
    if not 0 < len(devices) <= 64 or any("," in name or name == "all" for name in devices):
        return None
    return ",".join(sorted(devices))


@contextlib.contextmanager
def _mpi_network_devices(platform: str):
    devices = None
    if platform in ("a5", "a5sim") and "UCX_NET_DEVICES" not in os.environ:
        devices = _a5_ucx_net_devices()
    if devices is None:
        yield
        return
    # Each rank must discover its own host's devices. Do not export this
    # temporary list to the supervisor or to other workers.
    os.environ["UCX_NET_DEVICES"] = devices
    try:
        yield
    finally:
        os.environ.pop("UCX_NET_DEVICES", None)


def _init_mpi(MPI, expected_rank: int, expected_world_size: int, *, platform: str, concurrent: bool = False):
    if MPI.Is_initialized():
        raise RuntimeError("MPI was initialized before simpler.mpi_direct_runtime called MPI.Init_thread")
    required = MPI.THREAD_MULTIPLE if concurrent else MPI.THREAD_SERIALIZED
    with _mpi_network_devices(platform):
        provided = MPI.Init_thread(required=required)
    if provided < MPI.THREAD_SERIALIZED:
        raise RuntimeError(f"MPI_THREAD_SERIALIZED is required, but MPI provided thread level {provided}")
    world = MPI.COMM_WORLD
    world.Set_errhandler(MPI.ERRORS_RETURN)
    if int(world.Get_rank()) != expected_rank:
        raise RuntimeError("pre-init launcher rank does not match MPI_COMM_WORLD rank")
    if int(world.Get_size()) != expected_world_size:
        raise RuntimeError("MPI_COMM_WORLD size does not match the static topology")
    return world


def _pre_mpi_gate(
    host: str,
    port: int,
    token: str,
    rank: int,
    timeout_s: float,
    error: BaseException | None = None,
    *,
    deadline: float | None = None,
    cleanup: Callable[[], bool] | None = None,
    join: Callable[[str], None] | None = None,
) -> float | None:
    deadline = time.monotonic() + float(timeout_s) if deadline is None else deadline
    last_error: BaseException | None = None
    join_started = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MPI startup gate connection timed out") from last_error
        try:
            with socket.create_connection((host, int(port)), timeout=min(remaining, 1.0)) as sock:
                sock.settimeout(max(1.0, remaining))
                ready_at = time.monotonic()
                _gate_send(
                    sock,
                    {
                        "token": token,
                        "rank": int(rank),
                        "state": "failed" if error is not None else "ready",
                        "error": "" if error is None else f"{type(error).__name__}: {error}"[:4096],
                    },
                )
                response = _gate_recv(sock, deadline)
                if response.get("token") != token:
                    raise RuntimeError("MPI startup gate token mismatch")
                expected = "go_mpi"
                if response.get("state") == "go_mpi" and join is not None:
                    join_started = True
                    mpi_port = response.get("mpi_port")
                    if not isinstance(mpi_port, str) or not mpi_port:
                        raise RuntimeError("external MPI startup gate did not supply a join port")
                    join(mpi_port)
                    response = _gate_recv(sock, deadline)
                    if response.get("token") != token:
                        raise RuntimeError("MPI startup gate token mismatch")
                    expected = "initialize_l2"
                state = response.get("state")
                if state == "failed" and isinstance(cleanup_timeout := response.get("cleanup_timeout_s"), (int, float)):
                    cleanup_deadline = time.monotonic() + cleanup_timeout
                    try:
                        if cleanup is None or cleanup():
                            with contextlib.suppress(OSError):
                                sock.settimeout(max(0.001, cleanup_deadline - time.monotonic()))
                                _gate_send(sock, {"token": token, "state": "cleaned"})
                    finally:
                        # An early nonzero rank exit can make the launcher kill peers still cleaning up.
                        with contextlib.suppress(OSError):
                            _gate_recv(sock, cleanup_deadline)
                if state != expected:
                    raise RuntimeError(str(response.get("error") or "MPI startup gate rejected rank"))
                if join_started:
                    budget = response.get("startup_budget_s")
                    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0 <= budget < math.inf:
                        raise ValueError("invalid MPI Worker startup budget")
                    return ready_at + budget
                return None
        except (OSError, TimeoutError, ConnectionError) as exc:
            if join_started:
                raise
            last_error = exc
            retry_remaining = deadline - time.monotonic()
            if retry_remaining > 0:
                time.sleep(min(_MPI_GATE_RETRY_INTERVAL_S, retry_remaining))
            continue


def _receive_frame(MPI, world, source: int, tag: int | None = None):
    status = MPI.Status()
    message = world.improbe(source=source, tag=MPI.ANY_TAG if tag is None else tag, status=status)
    if message is None:
        return None
    count = int(status.Get_count(MPI.BYTE))
    if count < FRAME_HEADER_BYTES or count > MAX_FRAME_BYTES:
        raise RuntimeError(f"MPI frame length {count} is outside the SLR3 bounds")
    frame = bytearray(count)
    message.Recv([frame, MPI.BYTE])
    return status, bytes(frame)


class _ControllerProgress:
    def __init__(
        self, MPI, world, hub, health_timeout_s: float = 30.0, *, failure: _RankFailureDrain | None = None
    ) -> None:
        self._MPI = MPI
        self._world = world
        self._hub = hub
        self._health_timeout_s = health_timeout_s
        self._failure = failure
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="simpler-mpi-direct-progress", daemon=True)
        self._error: BaseException | None = None
        # An interrupted send's storage remains owned until the supervisor reaps the rank.
        self._in_flight: list[tuple[Any, int, bytes]] = []

    @property
    def draining_failure(self) -> bool:
        return self._failure is not None and self._failure.requested.is_set()

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float) -> None:
        self._stop.set()
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            if self.draining_failure:
                raise RuntimeError("MPI progress did not stop during coordinated failure")
            self._hub.fail("MPI progress thread did not drain before shutdown deadline")
            # The progress thread may still own MPI_THREAD_SERIALIZED calls.
            # Rank exit delegates cleanup to the launcher without another MPI call.
            os._exit(1)
        if self._error is not None:
            raise RuntimeError("MPI progress failed") from self._error

    def _run(self) -> None:
        in_flight = self._in_flight
        shutdown_pending: dict[int, bytes] = {}
        try:
            while not self.draining_failure:
                remaining: list[tuple[Any, int, bytes]] = []
                for request, ticket, frame in in_flight:
                    if request.Test():
                        self._hub.complete_outbound(ticket)
                    else:
                        remaining.append((request, ticket, frame))
                in_flight[:] = remaining

                outbound = self._hub.poll_outbound(0.0)
                if outbound is not None:
                    ticket, target_rank, tag, frame = outbound
                    frame = bytes(frame)
                    if int(tag.value) == LIFECYCLE_TAG:
                        shutdown_pending[int(target_rank)] = frame
                    request = self._world.Isend(
                        [frame, self._MPI.BYTE],
                        dest=int(target_rank),
                        tag=int(tag.value),
                    )
                    in_flight.append((request, int(ticket), frame))

                received = _receive_frame(self._MPI, self._world, self._MPI.ANY_SOURCE)
                if received is not None:
                    status, frame = received
                    source, tag = int(status.Get_source()), int(status.Get_tag())
                    if tag == LIFECYCLE_TAG and shutdown_pending.get(source) == frame:
                        # The exact shutdown echo is the last message from this rank,
                        # after its serialized heartbeat sender has stopped.
                        del shutdown_pending[source]
                    else:
                        self._hub.deliver(source, tag, frame)
                self._hub.check_health(self._health_timeout_s)
                if (
                    self._stop.is_set()
                    and not in_flight
                    and not shutdown_pending
                    and self._hub.pending_frame_bytes == 0
                ):
                    return
        except BaseException as exc:  # noqa: BLE001
            if self.draining_failure:
                return
            self._error = exc
            with contextlib.suppress(BaseException):
                self._hub.fail(f"MPI progress failure: {type(exc).__name__}: {exc}")
            try:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                self._world.Abort(1)
            finally:
                os._exit(1)


def _native_progress_type():
    import _task_interface as native  # noqa: PLC0415

    progress_type = getattr(native, "_MpiDirectProgress", None)
    if progress_type is None:
        raise RuntimeError("Direct MPI requires a Simpler binding built with MPI development libraries")
    return progress_type


class _SchedulerProgress:
    def __init__(
        self,
        MPI,
        world,
        hub,
        topology: MpiDirectTopology,
        *,
        failure: _RankFailureDrain | None = None,
        external_controller: bool = False,
        owner_rank: int = 0,
    ) -> None:
        progress_type = _native_progress_type()
        if progress_type.library_version().strip() != MPI.Get_library_version().strip():
            raise RuntimeError("Simpler and mpi4py must use the same MPI library for Direct MPI")
        self._native = progress_type(
            hub, world.py2f(), len(topology.children_of(owner_rank)), topology.effective_health_timeout_s
        )
        if owner_rank:
            self._native.bind_parent(topology.executor_for_rank(owner_rank).parent_rank)
        if external_controller:
            self._native.disable_job_abort()
        self._hub = hub
        self.external_controller = external_controller
        self.failure = failure
        if failure is not None:
            native_progress = self._native
            failure.notify_progress_on_failure(lambda: native_progress.fail(_RUNTIME_FAILURE))

    def attach(self, worker, timeout_s: float) -> None:
        self._native.bootstrap(timeout_s)
        worker.set_mpi_direct_progress(self._native)

    def send_to_parent(self, tag: int, frame: bytes, timeout_s: float) -> None:
        self._native.send_to_parent(tag, frame, timeout_s)

    def receive_from_parent(self, timeout_s: float, *, health: bool = False) -> tuple[int, bytes] | None:
        return self._native.receive_from_parent(timeout_s, health)

    @property
    def draining_failure(self) -> bool:
        return self.failure is not None and self.failure.requested.is_set()

    def abort_if_owned(self, timeout_s: float) -> None:
        if self._native.request_scheduler_abort():
            threading.Event().wait(timeout_s)
            os._exit(1)

    def stop(self, timeout_s: float) -> None:
        if not self.draining_failure:
            self._native.drain(timeout_s)


def _supports_l2_staging(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec) -> bool:
    return (
        spec.level == 2
        and (topology.executor_for_rank(spec.parent_rank).level if spec.parent_rank else topology.controller_level) == 3
        and spec.platform in ("a2a3", "a2a3sim")
        and supports_direct_mpi(spec.platform, spec.runtime)
    )


def _supports_l3_staging(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec) -> bool:
    if spec.level != 3 or topology.controller_level != 4:
        return False
    chips = [child for child in topology.children_of(spec.rank) if child.level == 2]
    return bool(chips) and all(_supports_l2_staging(topology, child) for child in chips)


def _make_hub(topology: MpiDirectTopology, rank: int, session_id: int):
    from _task_interface import _MpiDirectTransportHub  # noqa: PLC0415

    hub = _MpiDirectTransportHub(topology.max_pending_frame_bytes)
    children = topology.children_of(rank)
    chips = sum(_supports_l2_staging(topology, spec) for spec in children)
    schedulers = sum(_supports_l3_staging(topology, spec) for spec in children)
    scheduler_limit = min(2, mpi_staging_limit(schedulers, topology.max_pending_frame_bytes)) if schedulers else 0
    # Co-located L3s share Host memory, but not their hubs' receipt queues.
    limit = 0
    if chips:
        local_routes = sum(
            _supports_l2_staging(topology, child)
            and topology.deployment_host(child.parent_rank) == topology.deployment_host(rank)
            for child in topology.executors
        )
        limit = mpi_staging_limit(chips, topology.max_pending_frame_bytes, host_routes=local_routes)
    for spec in children:
        if limit and _supports_l2_staging(topology, spec):
            hub.register_route(spec.worker_id, spec.rank, session_id, spec.comm_profile, limit)
        elif scheduler_limit and _supports_l3_staging(topology, spec):
            hub.register_route(spec.worker_id, spec.rank, session_id, spec.comm_profile, scheduler_limit)
        else:
            hub.register_route(spec.worker_id, spec.rank, session_id, spec.comm_profile)
    return hub


def _cluster_id(session_id: int, owner_rank: int = 0) -> str:
    job = f"mpi-direct-{session_id:016x}"
    return f"{job}-{owner_rank}" if owner_rank else job


def _rank_settings(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec | None) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "startup_timeout_s": topology.startup_timeout_s,
        "remote_session_timeout_s": topology.session_timeout_s,
        "collect_across_runs": spec.collect_across_runs if spec else topology.collect_across_runs,
    }
    if (spec.level if spec else topology.controller_level) in (2, 3):
        settings["disable_pgo"] = topology.controller_disable_pgo
    if spec or topology.controller_platform:
        settings.update(
            platform=spec.platform if spec else topology.controller_platform,
            runtime=spec.runtime if spec else topology.controller_runtime,
            comm_profile=spec.comm_profile if spec else topology.controller_comm_profile,
        )
    if spec is None or spec.level >= 3:
        if topology.heap_ring_size is not None:
            settings["heap_ring_size"] = topology.heap_ring_size
        if topology.py_control_timeout_s is not None:
            settings["py_control_timeout_s"] = topology.py_control_timeout_s
    return settings


def _attach_worker_plan(worker, topology: MpiDirectTopology, rank: int = 0) -> None:
    settings = worker._config.copy()  # noqa: SLF001
    settings["session_timeout_s"] = settings.pop("remote_session_timeout_s", topology.session_timeout_s)
    worker._set_worker_plan(WorkerPlan.from_topology(topology.worker_topology(rank), settings))  # noqa: SLF001


class MpiDirectControllerContext:
    def __init__(
        self,
        MPI,
        world,
        topology: MpiDirectTopology,
        session_id: int,
        reporter: _RankCleanupReporter | None = None,
        startup_record: dict | None = None,
        *,
        prepared_worker=None,
        progress: _SchedulerProgress | None = None,
        failure: _RankFailureDrain | None = None,
    ) -> None:
        self._startup_record = startup_record or {}
        self.startup_parameters = self._startup_record.get("parameters", {})
        self.startup_registry = {}
        self.topology = topology
        self.session_id = int(session_id)
        self.cluster_id = _cluster_id(self.session_id)
        self._hub = progress._hub if progress is not None else _make_hub(topology, 0, self.session_id)
        self._progress: _SchedulerProgress | _ControllerProgress
        self._failure = failure
        if progress is None:
            self._progress = _ControllerProgress(
                MPI, world, self._hub, topology.effective_health_timeout_s, failure=failure
            )
            if failure is not None:
                failure.notify_progress_on_failure(lambda: self._hub.fail(_RUNTIME_FAILURE))
            self._progress.start()
        else:
            self._progress = progress
        self._workers: list[Any] = [] if prepared_worker is None else [prepared_worker]
        self._closed = False
        self._cleanup_reporter = reporter

    def attach(self, worker) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("MPI direct controller context is closed")
        if worker.level != 4 or self.topology.controller_level != 4:
            raise TypeError("MPI direct controller requires a matching L4 Worker")
        if self._workers:
            raise RuntimeError("MPI direct controller context supports exactly one attached Worker")
        worker._global_cluster_id = self.cluster_id  # noqa: SLF001 -- context owns the direct-MPI topology
        progress = self._progress if isinstance(self._progress, _SchedulerProgress) else None
        failure = self._failure
        worker_ids = worker._configure_mpi_direct(  # noqa: SLF001
            self.topology,
            self.session_id,
            self._hub,
            start_progress=(lambda: progress) if progress is not None else None,
            job_failed=failure.requested.is_set if failure is not None else None,
        )
        self._workers.append(worker)
        return worker_ids

    def create_worker(self, **config):
        """Return the prepared L3 or attach an L4 Worker for the application."""
        if self.topology.controller_level == 3:
            if config:
                raise ValueError("an MPI L3 uses its launch topology for device configuration")
            return self._workers[0]
        from .worker import Worker  # noqa: PLC0415

        worker = Worker(level=4, **config)
        self.attach(worker)
        from .remote_l3_session import _install_manifest_inner_registry  # noqa: PLC0415

        manifest = {
            **self._startup_record,
            "platform": str(config.get("platform", "")),
            "runtime": str(config.get("runtime", "")),
        }
        self.startup_registry = _install_manifest_inner_registry(manifest, worker)
        return worker

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cleanup_reporter is not None:
            self._cleanup_reporter.begin(command="not_observed")
        close_errors: list[BaseException] = []
        transport_failed = False
        for worker in reversed(self._workers):
            try:
                worker.close()
            except _ExternalExportsActive:
                self._closed = False
                raise
            except BaseException as exc:  # noqa: BLE001
                close_errors.append(exc)
        if not self._progress.draining_failure and not self._hub.all_routes_shutdown:
            transport_failed = True
            error = RuntimeError("MPI executors were not sent lifecycle shutdown")
            close_errors.append(error)
            self._hub.fail(str(error))
        try:
            self._progress.stop(self.topology.session_timeout_s)
        except BaseException as exc:  # noqa: BLE001
            transport_failed = True
            close_errors.append(exc)
        finally:
            try:
                self._hub.close()
            except BaseException as exc:  # noqa: BLE001
                transport_failed = True
                close_errors.append(exc)
            if self._cleanup_reporter is not None:
                self._cleanup_reporter.finish(
                    [cleanup_failure(f"L{self.topology.controller_level} close", exc) for exc in close_errors]
                )
        if close_errors:
            error_type = RuntimeError if transport_failed else _MpiDirectCleanupError
            raise error_type(
                f"L{self.topology.controller_level} close encountered {len(close_errors)} failure(s)"
            ) from close_errors[0]


class _ExecutorChannel:
    def __init__(
        self,
        MPI,
        world,
        spec: MpiDirectExecutorSpec,
        session_id: int,
        heartbeat_interval_s: float,
        reporter: _RankCleanupReporter | None = None,
        cancellation: SessionCancellation | None = None,
        *,
        failure: _RankFailureDrain | None = None,
        parent_progress: _SchedulerProgress | None = None,
        session_timeout_s: float = 30.0,
    ) -> None:
        self._MPI = MPI
        self._world = world
        self._spec = spec
        self._session_id = int(session_id)
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._mpi_mu = threading.Lock()
        self._health_stop = threading.Event()
        self._health_activity = threading.Condition()
        self._task_active = False
        self._health_thread: threading.Thread | None = None
        self._health_error: BaseException | None = None
        self._health_sequence = 0
        self.cancellation = cancellation
        self._cleanup_reporter = reporter
        self.shutdown_observed = False
        self._shutdown_frame: bytes | None = None
        self._failure = failure
        self._task_sequence = 0
        self._queued_staging: deque[bytes] = deque()
        self._parent_progress = parent_progress
        self._session_timeout_s = session_timeout_s

    def _send(self, data: bytes, tag: int) -> None:
        if self._parent_progress is not None:
            self._parent_progress.send_to_parent(tag, data, self._session_timeout_s)
            return
        with self._mpi_mu:
            request = self._world.Isend([data, self._MPI.BYTE], dest=self._spec.parent_rank, tag=tag)
            request.Wait()

    def _start_health(self) -> None:
        if self._health_thread is not None:
            return
        self._health_thread = threading.Thread(target=self._health_loop, name="simpler-mpi-direct-health", daemon=True)
        self._health_thread.start()

    def _health_loop(self) -> None:
        from .remote_l3_protocol import FrameHeader, FrameType, decode_frame, encode_frame  # noqa: PLC0415

        try:
            next_heartbeat = time.monotonic() + self._heartbeat_interval_s
            while True:
                with self._health_activity:
                    remaining = max(0.0, next_heartbeat - time.monotonic())
                    # While the command thread is in a TASK it cannot receive
                    # cancellation. Poll that lane independently of heartbeat TX.
                    if self._task_active:
                        remaining = min(remaining, 0.005)
                    if not self._health_stop.is_set():
                        self._health_activity.wait(remaining)
                    if self._health_stop.is_set():
                        return
                if time.monotonic() >= next_heartbeat:
                    self._health_sequence += 1
                    frame = encode_frame(
                        FrameHeader(FrameType.HEALTH, self._session_id, self._spec.worker_id, self._health_sequence),
                        b"",
                    )
                    self._send(frame, HEALTH_TAG)
                    next_heartbeat = time.monotonic() + self._heartbeat_interval_s
                if self.cancellation is None:
                    continue
                while not self._health_stop.is_set():
                    if self._parent_progress is not None:
                        received = self._parent_progress.receive_from_parent(0.0, health=True)
                    else:
                        with self._mpi_mu:
                            received = _receive_frame(self._MPI, self._world, self._spec.parent_rank, HEALTH_TAG)
                    if received is None:
                        break
                    self.cancellation.accept_frame(decode_frame(received[1]), self._session_id, self._spec.worker_id)
        except BaseException as exc:  # noqa: BLE001
            if (
                self._parent_progress is not None
                and self._parent_progress.draining_failure
                and isinstance(exc, RuntimeError)
                and str(exc) == _RUNTIME_FAILURE
            ):
                # Native progress woke the heartbeat receiver as requested
                # by the supervisor. Local resource cleanup still runs.
                return
            self._health_error = exc

    def send_frame(self, header: FrameHeader, payload: bytes) -> None:
        from .remote_l3_protocol import FrameType, encode_frame  # noqa: PLC0415

        if header.session_id != self._session_id or header.worker_id != self._spec.worker_id:
            raise RuntimeError("executor outbound SLR3 frame identity mismatch")
        if header.frame_type in (
            FrameType.COMPLETION,
            FrameType.CONTROL_REPLY,
            FrameType.TASK_STAGE_ACK,
            FrameType.TASK_PROGRESS,
        ):
            tag = COMMAND_REPLY_TAG
        elif header.frame_type == FrameType.HELLO:
            tag = LIFECYCLE_TAG
        elif header.frame_type == FrameType.HEALTH:
            tag = HEALTH_TAG
        else:
            raise RuntimeError(f"executor cannot send SLR3 frame type {header.frame_type.name}")
        self._send(encode_frame(header, payload), tag)
        if header.frame_type == FrameType.HELLO:
            self._start_health()
        elif header.frame_type == FrameType.COMPLETION:
            with self._health_activity:
                self._task_active = False

    def _decode_request(self, tag, frame):
        from .remote_l3_protocol import FrameType, decode_frame  # noqa: PLC0415

        decoded = decode_frame(frame)
        expected_tag = LIFECYCLE_TAG if decoded.header.frame_type == FrameType.SHUTDOWN else COMMAND_REQUEST_TAG
        if tag != expected_tag:
            raise RuntimeError("controller MPI tag does not match SLR3 request type")
        if decoded.header.session_id != self._session_id or decoded.header.worker_id != self._spec.worker_id:
            raise RuntimeError("controller SLR3 frame identity mismatch")
        if decoded.header.frame_type == FrameType.PEER_CANCEL and (
            not decoded.header.sequence or decoded.header.flags or decoded.payload
        ):
            raise RuntimeError("invalid MPI peer cancellation")
        return decoded

    def poll_parent_stage(self) -> Frame | None:
        """Only the nested scheduler owns MPI receives while a child run is active."""
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        assert self._parent_progress is not None
        received = self._parent_progress.receive_from_parent(0.0)
        return self._decode_request(*received) if received is not None else None

    def _poll_command(self) -> bytes | None:
        with self._mpi_mu:
            received = _receive_frame(self._MPI, self._world, self._spec.parent_rank, COMMAND_REQUEST_TAG)
        if received is None:
            return None
        status, raw = received
        self._decode_request(int(status.Get_tag()), raw)
        return raw

    def defer_early_launch(self, token: int) -> bool:
        """Leave cancellation and ordered activation on the request FIFO."""
        from .remote_l3_protocol import FrameType, decode_frame  # noqa: PLC0415

        if self._failure is not None and self._failure.requested.is_set():
            return True
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        queued = iter(tuple(self._queued_staging))
        while True:
            raw = next(queued, None)
            if raw is None:
                raw = self._poll_command()
                if raw is None:
                    return False
                self._queued_staging.append(raw)
            frame = decode_frame(raw)
            if frame.header.frame_type == FrameType.TASK_CANCEL and frame.header.sequence == token:
                if frame.payload or frame.header.flags:
                    raise RuntimeError("invalid MPI staging cancellation")
                return True
            if frame.header.frame_type == FrameType.TASK_ACTIVATE:
                if frame.header.flags or not frame.header.sequence or frame.payload != struct.pack("<Q", token):
                    raise RuntimeError("invalid MPI activation during launch handoff")
                # The ordered handler checks PEER_CANCEL using the new sequence before activation.
                return True
            if frame.header.frame_type == FrameType.CONTROL:
                # A control can occupy the ordered lane before ACTIVATE.
                return True
            if frame.header.frame_type == FrameType.TASK:
                raise RuntimeError("MPI task bypassed its staged predecessor")

    def _peer_cancel_requested(self, sequence: int, stage_command=None, *, before_submit: bool = False) -> bool:
        from .remote_l3_protocol import FrameType, decode_frame  # noqa: PLC0415

        if self._failure is not None and self._failure.requested.is_set():
            return True
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        saved: deque[bytes] = deque()
        try:
            while True:
                raw = self._queued_staging.popleft() if self._queued_staging else self._poll_command()
                if raw is None:
                    return False
                decoded = decode_frame(raw)
                if decoded.header.frame_type == FrameType.PEER_CANCEL and decoded.header.sequence <= sequence:
                    if decoded.header.sequence == sequence:
                        return True
                    continue
                if stage_command is None or decoded.header.frame_type not in (
                    FrameType.TASK_STAGE,
                    FrameType.TASK_CANCEL,
                    FrameType.TASK_LAUNCH,
                    FrameType.TASK_PREPARE,
                    FrameType.TASK_IMPORT_FD,
                ):
                    raise RuntimeError("unexpected MPI command while an L2 task is running")
                if before_submit:
                    saved.append(raw)
                    continue
                stage_command(decoded)
                return False
        finally:
            self._queued_staging.extendleft(reversed(saved))

    def _fail_l2_progress(self, run, native, request_cancel, cause):
        from .remote_l3_session import _confirmed_run_failure, _L2EndpointFailure  # noqa: PLC0415

        # A cancellation request alone cannot prove last use. Never acknowledge
        # the outstanding command on a broken progress path, even after drain.
        try:
            request_cancel()
            run.wait(timeout=self._session_timeout_s)
        except BaseException as drain_error:
            if not _confirmed_run_failure(run, native, drain_error):
                raise _L2EndpointFailure(f"{cause}: L2 drain unconfirmed") from drain_error
        raise _L2EndpointFailure(str(cause)) from cause

    @staticmethod
    def _submit_front(worker, target, args, config, cancel_requested):
        from .remote_l3_session import _L2EndpointFailure  # noqa: PLC0415

        try:
            return worker._submit_cancellable_l2(target, args, config, cancel_requested=cancel_requested)  # noqa: SLF001
        except BaseException as exc:
            if worker._source_context_failed is True:  # noqa: SLF001
                raise _L2EndpointFailure("L2 submission rollback unconfirmed") from exc
            raise

    def run_l2_task(
        self,
        worker,
        target,
        args,
        config,
        sequence: int,
        *,
        stage_command=None,
        staged_run=None,
        activate=None,
        report_progress=None,
    ) -> None:
        from .remote_l3_session import _confirmed_run_failure, _L2EndpointFailure  # noqa: PLC0415

        try:
            cancellation_received = self._peer_cancel_requested(sequence, stage_command, before_submit=True)
        except Exception as exc:
            raise _L2EndpointFailure(str(exc)) from exc
        run, request_cancel = staged_run or self._submit_front(worker, target, args, config, cancellation_received)
        native = worker._chip_run_for(run._run_id)  # noqa: SLF001
        try:
            if cancellation_received and staged_run is not None:
                request_cancel()
            if activate is not None:
                activate()
            while not cancellation_received:
                try:
                    run.wait(timeout=0.0002 if stage_command is not None else 0.005)
                    return
                except TimeoutError:
                    if run._terminal is True:  # noqa: SLF001
                        raise
                try:
                    if report_progress is not None:
                        report_progress(sequence, native)
                    cancellation_received = self._peer_cancel_requested(sequence, stage_command)
                except BaseException as exc:
                    self._fail_l2_progress(run, native, request_cancel, exc)
                if cancellation_received:
                    request_cancel()
            run.wait()
        except _L2EndpointFailure:
            raise
        except BaseException as exc:
            if not _confirmed_run_failure(run, native, exc):
                raise _L2EndpointFailure("L2 run retirement unconfirmed") from exc
            # Job failure also signals the native cancellation flag. A retired
            # run cannot make a failed command channel safe to acknowledge.
            if self._failure is not None and self._failure.requested.is_set():
                raise _L2EndpointFailure(_RUNTIME_FAILURE) from exc
            if self._health_error is not None:
                raise _L2EndpointFailure("executor heartbeat failed") from self._health_error
            raise

    def receive_frame(self) -> Frame:
        from .remote_l3_protocol import FrameType, decode_frame  # noqa: PLC0415

        while True:
            if self._failure is not None and self._failure.requested.is_set():
                raise RuntimeError(_RUNTIME_FAILURE)
            if self._health_error is not None:
                raise RuntimeError("executor heartbeat failed") from self._health_error
            if self._queued_staging:
                tag, frame = COMMAND_REQUEST_TAG, self._queued_staging.popleft()
            elif self._parent_progress is not None:
                parent_frame = self._parent_progress.receive_from_parent(self._heartbeat_interval_s)
                if parent_frame is None:
                    continue
                tag, frame = parent_frame
            else:
                with self._mpi_mu:
                    received = _receive_frame(self._MPI, self._world, self._spec.parent_rank)
                if received is None:
                    continue
                status, frame = received
                tag = int(status.Get_tag())
            if tag == HEALTH_TAG and self.cancellation is not None:
                self.cancellation.accept_frame(decode_frame(frame), self._session_id, self._spec.worker_id)
                continue
            decoded = self._decode_request(tag, frame)
            if decoded.header.frame_type == FrameType.PEER_CANCEL:
                if decoded.header.sequence > self._task_sequence:
                    raise RuntimeError("MPI peer cancellation did not name an admitted task")
                # The device may have completed before the cancellation arrived.
                continue
            if decoded.header.frame_type in (FrameType.TASK, FrameType.TASK_ACTIVATE):
                self._task_sequence = decoded.header.sequence
                if self.cancellation is not None:
                    with self._health_activity:
                        self._task_active = True
                        self._health_activity.notify()
            if decoded.header.frame_type == FrameType.SHUTDOWN:
                self.shutdown_observed = True
                self._shutdown_frame = frame
                if self._cleanup_reporter is not None:
                    self._cleanup_reporter.begin(command="observed")
            return decoded

    def close(self) -> None:
        with self._health_activity:
            self._health_stop.set()
            self._health_activity.notify()
        if self._parent_progress is not None:
            # Worker.close() has handed MPI ownership back to this thread.
            self._parent_progress.stop(self._session_timeout_s)
        if self._health_thread is not None:
            self._health_thread.join(self._heartbeat_interval_s + 1.0)
            if self._health_thread.is_alive():
                raise RuntimeError("executor heartbeat thread did not stop")
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        if self._shutdown_frame is not None:
            self._send(self._shutdown_frame, LIFECYCLE_TAG)
            if self._parent_progress is not None:
                self._parent_progress.stop(self._session_timeout_s)
            self._shutdown_frame = None


def _load_controller(target: str) -> Callable[[MpiDirectControllerContext], Any]:
    path = Path(target)
    if path.is_file():
        namespace = runpy.run_path(str(path.resolve()), run_name="simpler_mpi_direct_controller")
        callback = namespace.get("main")
    else:
        if ":" not in target:
            raise ValueError("controller must be a Python file or module:callable")
        module_name, qualname = target.split(":", 1)
        callback = importlib.import_module(module_name)
        for part in qualname.split("."):
            callback = getattr(callback, part)
    if not callable(callback):
        raise TypeError("controller target must resolve to a callable main(context)")
    return callback


def _run_controller(
    MPI,
    world,
    topology: MpiDirectTopology,
    session_id: int,
    target: str,
    reporter: _RankCleanupReporter | None = None,
    startup_record: dict | None = None,
    *,
    prepared_worker=None,
    progress: _SchedulerProgress | None = None,
    failure: _RankFailureDrain | None = None,
) -> None:
    context = MpiDirectControllerContext(
        MPI,
        world,
        topology,
        session_id,
        reporter,
        startup_record,
        prepared_worker=prepared_worker,
        progress=progress,
        failure=failure,
    )
    try:
        _load_controller(target)(context)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        with contextlib.suppress(BaseException):
            context.close()
        raise
    else:
        context.close()


def _execute_subworker_task(function, args) -> bytes:
    from ._registration_scope import check_callback_result  # noqa: PLC0415
    from .buffer import AddressSpace, ImportedBuffer, MappedArg, MappedArgs  # noqa: PLC0415
    from .remote_l3_protocol import (  # noqa: PLC0415
        HOST_INLINE_WRITEBACK,
        MAX_INLINE_PAYLOAD_BYTES,
        RemoteAddressSpace,
        decode_host_inline_l3_args,
    )
    from .remote_l3_session import _tensor_extent_bytes  # noqa: PLC0415

    if args.callable_refs:
        raise ValueError("MPI SubWorker arguments cannot carry callable references")
    if args.domain_contexts:
        raise ValueError("MPI SubWorker requires Host arguments")
    if len(args.tensors) != len(args.remote_desc):
        raise ValueError("MPI SubWorker descriptor count does not match tensor count")
    if len(args.inline_payload) > MAX_INLINE_PAYLOAD_BYTES:
        raise ValueError("MPI SubWorker Host tensor staging exceeds the inline byte limit")
    arena = ctypes.create_string_buffer(args.inline_payload, len(args.inline_payload))
    base = ctypes.addressof(arena)
    arena_view = memoryview(arena)
    views = []
    writebacks = []
    writeback_size = 0
    for tensor, sidecar in zip(args.tensors, args.remote_desc):  # noqa: B905 -- count validated above
        desc = sidecar.desc
        if (
            not sidecar.present
            or desc is None
            or desc.address_space != RemoteAddressSpace.HOST_INLINE
            or tensor.buffer.address_space != AddressSpace.HOST
            or decode_host_inline_l3_args(desc.flags, tensor.buffer.address_space) is None
        ):
            raise ValueError("MPI SubWorker requires inline Host tensor arguments")
        extent = _tensor_extent_bytes(tensor)
        if tensor.buffer.nbytes != desc.nbytes or tensor.byte_offset + extent > desc.nbytes:
            raise ValueError("MPI SubWorker tensor view exceeds its staged backing")
        start = desc.inline_payload_offset
        backing = ImportedBuffer(
            tensor.buffer.identity,
            base + start,
            desc.nbytes,
            descriptor=tensor.buffer,
            staged_view=arena_view[start : start + desc.nbytes],
        )
        views.append(MappedArg(backing, tensor.byte_offset, tensor.shapes, tensor.strides, tensor.dtype))
        if desc.flags & HOST_INLINE_WRITEBACK:
            writeback_size += extent
            if writeback_size > MAX_INLINE_PAYLOAD_BYTES:
                raise ValueError("MPI SubWorker Host tensor writeback exceeds the inline byte limit")
            writebacks.append((backing.base + tensor.byte_offset, extent))

    check_callback_result(function(MappedArgs(views, args.scalars)), "SubWorker callback")
    return b"".join(ctypes.string_at(address, size) for address, size in writebacks)


def _run_subworker_executor(  # noqa: PLR0912, PLR0915 -- tasks, control, and shutdown share one rank loop
    MPI, world, topology, session_id, spec, reporter, failure
) -> int:
    from .remote_l3_protocol import (  # noqa: PLC0415
        ControlName,
        FrameHeader,
        FrameType,
        HelloPayload,
        ReadyState,
        decode_control,
        decode_task_payload,
        encode_completion,
        encode_hello,
    )
    from .remote_l3_session import _control_reply, _format_remote_error  # noqa: PLC0415
    from .worker import (  # noqa: PLC0415
        _CTRL_IMPORT_RELEASE,
        CALLABLE_HASH_DIGEST_BYTES,
        _apply_py_callable_control,
    )

    conn = _ExecutorChannel(MPI, world, spec, session_id, topology.heartbeat_interval_s, reporter, failure=failure)
    registry: dict[int, Any] = {}
    identities: dict[bytes, int] = {}
    references: dict[bytes, int] = {}
    manifest = {"session_id": session_id, "worker_id": spec.worker_id}
    label = f"MPI SubWorker worker_id={spec.public_worker_id} rank={spec.rank} host={spec.host}"
    failures = []
    try:
        hello = HelloPayload(session_id, spec.worker_id, spec.comm_profile, 0, ReadyState.READY)
        conn.send_frame(FrameHeader(FrameType.HELLO, session_id, spec.worker_id, 0), encode_hello(hello))
        while True:
            frame = conn.receive_frame()
            header = frame.header
            if header.frame_type == FrameType.SHUTDOWN:
                break
            if header.frame_type == FrameType.CONTROL:
                control = decode_control(frame.payload)
                error = ""
                try:
                    if control.control_name != ControlName.MPI_SUB_CONTROL or control.control_version != 1:
                        raise ValueError("CPU SubWorker requires a version 1 MPI_SUB_CONTROL command")
                    data = control.command_bytes
                    command, digest = struct.unpack_from(f"<Q{CALLABLE_HASH_DIGEST_BYTES}s", data)
                    if command != _CTRL_IMPORT_RELEASE:
                        _apply_py_callable_control(
                            registry,
                            identities,
                            references,
                            command,
                            digest,
                            data[8 + CALLABLE_HASH_DIGEST_BYTES :],
                            context="MPI SubWorker",
                        )
                except Exception as exc:  # noqa: BLE001
                    error = _format_remote_error(f"{label} control sequence={header.sequence}", exc)
                _control_reply(
                    conn,
                    manifest,
                    header.sequence,
                    control.control_name,
                    control.control_version,
                    int(bool(error)),
                    error,
                )
                continue
            error = ""
            host_writeback = b""
            try:
                if header.frame_type != FrameType.TASK:
                    raise ValueError("CPU SubWorker expected a task")
                task = decode_task_payload(frame.payload)
                function = registry[identities[task.callable_digest]]
                host_writeback = _execute_subworker_task(function, task.args)
            except Exception as exc:  # noqa: BLE001
                error = _format_remote_error(f"{label} sequence={header.sequence}", exc)
            conn.send_frame(
                FrameHeader(FrameType.COMPLETION, session_id, spec.worker_id, header.sequence),
                encode_completion(header.sequence, int(bool(error)), error, host_writeback),
            )
    finally:
        try:
            conn.close()
        except Exception as exc:  # noqa: BLE001
            failures.append(cleanup_failure("MPI SubWorker channel close", exc))
            raise
        finally:
            if reporter is not None:
                reporter.finish(failures)
    return 0


def _run_executor(  # noqa: PLR0912 -- command, device, and transport outcomes are independent
    MPI,
    world,
    topology: MpiDirectTopology,
    session_id: int,
    spec,
    worker,
    reporter: _RankCleanupReporter | None = None,
    *,
    startup_state=None,
    failure: _RankFailureDrain | None = None,
    parent_progress: _SchedulerProgress | None = None,
) -> int:
    from .remote_l3_session import _run_command_loop  # noqa: PLC0415

    cancellation = SessionCancellation() if spec.level >= 3 else None
    channel = _ExecutorChannel(
        MPI,
        world,
        spec,
        session_id,
        topology.heartbeat_interval_s,
        reporter,
        cancellation,
        failure=failure,
        parent_progress=parent_progress,
        session_timeout_s=topology.session_timeout_s,
    )
    siblings = tuple(child for child in topology.children_of(spec.parent_rank) if child.level != 0)
    manifest = {
        **spec.to_dict(),
        "remote_worker_level": spec.level,
        "session_id": session_id,
        "cluster_id": _cluster_id(session_id, spec.parent_rank),
        "node_rank": siblings.index(spec),
        "node_count": len(siblings),
        "global_device_ranks": tuple(rank for _, _, rank in topology.device_members(spec)),
        "nested_mpi_chip": spec.level == 2 and spec.parent_rank != topology.controller_rank,
        "local_mpi_chip": spec.level == 2
        and topology.deployment_host(spec.rank) == topology.deployment_host(spec.parent_rank),
        "mpi_nested_python_subworkers": any(child.level == 0 for child in topology.children_of(spec.rank)),
        "mpi_worker_path": topology.worker_path(spec.rank),
        "mpi_local_stage": topology.deployment_host(spec.rank) == topology.deployment_host(spec.parent_rank),
        "mpi_local_host_map": topology.supports_host_map(spec),
    }
    dispatch_registry, inner_handles, hook_state = startup_state or ({}, {}, None)
    cleanup_errors: list[BaseException] = []
    fatal_error: BaseException | None = None

    def request_failure(exc: BaseException) -> None:
        # A scheduler transport error can reach a nested scheduler's heartbeat
        # reader first. External jobs still need to notify the supervisor.
        health_error = channel._health_error
        external_nested = parent_progress is not None and parent_progress.external_controller
        if (
            failure is not None
            and (spec.level == 2 or parent_progress is not None)
            and not failure.requested.is_set()
            and isinstance(exc, Exception)
            and not isinstance(exc, MPI.Exception)
            and (health_error is None or external_nested)
        ):
            failure.request(health_error if health_error is not None else exc)

    try:
        if spec.level == 3:
            worker._retired_forwarded_exports = {}
        kwargs: _CommandLoopOptions = {"cleanup_errors": cleanup_errors, "cancellation": cancellation}
        if parent_progress is not None:
            kwargs["forward_mapped_host"] = True
            task_scope = getattr(hook_state, "task_scope", None)
            if task_scope is not None:
                if not callable(task_scope):
                    raise TypeError("startup hook task_scope must be callable")
                kwargs["task_scope"] = cast("Callable[[Any], contextlib.AbstractContextManager[Any]]", task_scope)
        if hook_state is not None:
            kwargs["task_completed"] = getattr(hook_state, "task_completed", None)
        if parent_progress is not None and _supports_l3_staging(topology, spec):
            # Startup hooks own invocation state through delivery. A hook
            # shared by two parent requests cannot overlap its invocations.
            assert worker._orch is not None  # noqa: SLF001
            depth = worker._orch._o._admissible_depth  # noqa: SLF001
            siblings_on_host = sum(rank.host == spec.host for rank in siblings)
            budget = mpi_staging_limit(siblings_on_host, topology.max_pending_frame_bytes, executor=True)
            manifest["staging_grant"] = min(2, depth, budget) if hook_state is None else 1
            kwargs["poll_staging"] = True
        if spec.level == 2 and supports_direct_mpi(spec.platform, spec.runtime):
            if spec.platform == "a2a3" and failure is not None:
                # Device recovery can outlast the controller's command deadline.
                kwargs["before_fatal_close"] = request_failure
            if _supports_l2_staging(topology, spec):
                manifest["staging_grant"] = worker._mpi_staging_grant  # noqa: SLF001
                kwargs["poll_staging"] = True
                kwargs["defer_early_launch"] = channel.defer_early_launch
            kwargs["run_task"] = channel.run_l2_task
        _run_command_loop(channel, manifest, worker, inner_handles, dispatch_registry, **kwargs)
    except BaseException as exc:  # noqa: BLE001
        fatal_error = exc
        request_failure(exc)
    failures = [cleanup_failure("command-loop buffer release", exc) for exc in cleanup_errors]
    if fatal_error is None:
        fatal_error = next((exc for exc in cleanup_errors if not isinstance(exc, Exception)), None)
    if isinstance(fatal_error, _UnconfirmedExecutorDrain):
        failures.append(cleanup_failure(f"L{spec.level} Worker.close", fatal_error))
    elif any(isinstance(exc, ProviderRegionDrainUnconfirmed) for exc in cleanup_errors):
        # Resetting the device here could reclaim provider memory whose Host mappings
        # are still live. Let the supervisor handle the failed rank after its report.
        fatal_error = fatal_error or _UnconfirmedExecutorDrain("provider Region device cleanup is unconfirmed")
    else:
        try:
            _close_executor_resources(worker, hook_state)
        except BaseException as exc:  # noqa: BLE001
            failures.append(cleanup_failure(f"L{spec.level} Worker.close", exc))
            if isinstance(exc, _UnconfirmedExecutorDrain) or (fatal_error is None and not isinstance(exc, Exception)):
                fatal_error = exc
    try:
        channel.close()
    except BaseException as exc:  # noqa: BLE001
        failures.append(cleanup_failure("MPI channel close", exc))
        fatal_error = fatal_error or exc
    if reporter is not None:
        reporter.finish(failures)
    if isinstance(fatal_error, _UnconfirmedExecutorDrain) and (failure is None or not failure.requested.is_set()):
        print(str(fatal_error), file=sys.stderr, flush=True)
        os._exit(124)
    if fatal_error is not None:
        raise fatal_error
    return 1 if failures else 0


def _close_executor_resources(worker, hook_state, *, prefork=False):
    error = None
    try:
        if prefork:
            worker._cleanup_partial_init()  # noqa: SLF001 -- the init owner is inside the startup gate
        else:
            worker.close()
    except BaseException as exc:
        error = exc
    if hook_state is not None:
        try:
            drained = (
                callable(getattr(worker, "_has_live_resources", None))
                and not worker._has_live_resources()
                and not getattr(worker, "_accepted_run_handles", ())
                and not getattr(worker, "_abandoned_run_handles", ())
                and not getattr(worker, "_active_ops", 0)
            )
        except BaseException:
            drained = False
        if not drained:
            raise _UnconfirmedExecutorDrain("worker teardown is unconfirmed; retaining hook state") from error
        hook_state.close()
    if error is not None:
        raise error


def _init_executor(worker, spec: MpiDirectExecutorSpec, deadline) -> None:
    worker.init(runtime_env=unpack_runtime_env(spec.runtime_env), _startup_deadline=deadline)


def _prepare_executor(worker, spec, record, deadline, state=None):
    from .remote_l3_protocol import CallableKind  # noqa: PLC0415
    from .remote_l3_session import (  # noqa: PLC0415
        _install_manifest_dispatcher_registry,
        _install_manifest_inner_registry,
    )
    from .startup_preparation import (  # noqa: PLC0415
        NodeStartupContext,
        _install_node_artifacts,
        _invoke_node_hook,
        _validate_node_hook_completion,
    )

    state = state if state is not None else [None]
    roots = _install_node_artifacts(record.get("startup_artifacts", []))
    manifest = {**record, **spec.to_dict(), "remote_worker_level": spec.level}
    inner = _install_manifest_inner_registry(manifest, worker)
    dispatch = _install_manifest_dispatcher_registry(manifest)
    hook = _invoke_node_hook(
        record.get("startup_hook"),
        NodeStartupContext(
            rank=spec.public_worker_id,
            artifact_roots=roots,
            inner_worker=worker,
            chip_handles={
                digest.hex(): handle for (kind, digest), handle in inner.items() if kind == CallableKind.CHIP_CALLABLE
            },
            parameters={},
        ),
    )
    state[0] = hook
    _validate_node_hook_completion(hook)
    if deadline is not None:
        _init_executor(worker, spec, deadline)
    return dispatch, inner, hook


def _receive_rank_startup(host, port, token, rank, deadline):
    with socket.create_connection((host, port), timeout=max(0.001, deadline - time.monotonic())) as sock:
        _gate_send(sock, {"token": token, "rank": rank, "state": "bootstrap"})
        response = _gate_recv(sock, deadline)
        if response.get("token") != token:
            raise RuntimeError("MPI bootstrap authentication failed")
        if response.get("state") != "bootstrap":
            raise RuntimeError(str(response.get("error") or "MPI bootstrap rejected rank"))
        timeout_s = response["timeout_s"]
        if not isinstance(timeout_s, (int, float, str)):
            raise ValueError("MPI bootstrap timeout must be numeric")
        deadline = min(deadline, time.monotonic() + float(timeout_s))
        return receive_startup(sock, deadline), deadline


def _create_rank_worker(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec | None):
    from .worker import Worker  # noqa: PLC0415

    config = _rank_settings(topology, spec)
    if spec is None or spec.level >= 3:
        config["fork_child_close_fds"] = _open_fds()
        if spec is not None:
            config.update(
                device_ids=spec.device_ids,
                num_sub_workers=spec.num_sub_workers,
                global_device_ranks=spec.global_device_ranks,
            )
    else:
        config["device_id"] = spec.device_ids[0]
    worker = Worker(level=spec.level if spec else topology.controller_level, **config)
    _attach_worker_plan(worker, topology, spec.rank if spec else 0)
    if spec is not None:
        worker._topology_worker_id = spec.public_worker_id  # noqa: SLF001
        if _supports_l2_staging(topology, spec):
            local_ranks = sum(child.level == 2 and child.host == spec.host for child in topology.executors)
            worker._mpi_staging_grant = mpi_staging_limit(  # noqa: SLF001
                local_ranks, topology.max_pending_frame_bytes, executor=True
            )
    return worker


def run_runtime(  # noqa: PLR0912, PLR0915 -- rank startup and cleanup share the prefork resource owner
    manifest_json: str,
    controller: str,
    *,
    startup_host: str,
    startup_port: int,
) -> int:
    try:
        data = json.loads(base64.urlsafe_b64decode(manifest_json.encode("ascii")))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid inline MPI direct runtime manifest") from exc
    topology, session_id = load_runtime_manifest_data(data)
    startup_token = os.environ.get(MPI_DIRECT_STARTUP_TOKEN_ENV)
    if not (startup_host and startup_port and startup_token):
        raise ValueError(f"startup gate requires host, port, and {MPI_DIRECT_STARTUP_TOKEN_ENV} environment variable")
    external_controller = data.get("external_controller") is True
    if external_controller and not topology.uses_native_progress:
        raise ValueError("external MPI controllers require a native Direct MPI topology")
    rank_offset = int(external_controller)
    rank = _launcher_rank() + rank_offset
    if rank < rank_offset or rank >= topology.world_size:
        raise ValueError("launcher rank is outside the topology world")
    deadline = time.monotonic() + topology.startup_timeout_s
    worker = None
    startup_record = {}
    startup_state = None
    hook_state = [None]
    startup_error: BaseException | None = None
    spec = topology.executor_for_rank(rank) if rank else None
    l3_controller = spec is None and topology.controller_level == 3
    nested_scheduler = spec is not None and spec.level >= 3 and bool(topology.children_of(rank))
    cpu_subworker = spec is not None and spec.level == 0
    MPI = world = progress = intercomm = None
    gate_started = cleanup_started = False
    report_settings = data.get("cleanup_report")
    reporter = (
        _RankCleanupReporter(
            startup_host,
            int(report_settings["port"]),
            startup_token,
            MpiDirectCleanupReport(
                str(report_settings["job_id"]),
                session_id,
                rank,
                None if spec is None else spec.public_worker_id,
                f"L{topology.controller_level}" if spec is None else spec.role,
            ),
        )
        if report_settings is not None
        else None
    )
    failure = None
    if reporter is not None and report_settings is not None and report_settings.get("coordinate_failure"):
        failure = _RankFailureDrain(reporter)

    startup_reporter = reporter if topology.uses_native_progress else None

    def cleanup_startup() -> bool:
        if worker is None:
            return True
        _close_executor_resources(worker, hook_state[0])
        return not topology.uses_native_progress or not worker._has_live_resources()  # noqa: SLF001

    def report_startup_cleanup(action: Callable[[], bool]) -> bool:
        nonlocal cleanup_started
        cleanup_started = True
        failures = []
        try:
            if not action():
                failures.append("startup rollback retained live Worker resources")
        except BaseException as exc:
            failures.append(cleanup_failure("startup rollback", exc))
            if isinstance(exc, _UnconfirmedExecutorDrain):
                raise
            traceback.print_exc(file=sys.stderr)
        finally:
            if startup_reporter is not None:
                startup_reporter.finish(failures)
        return not failures

    def join_executor(mpi_port: str) -> None:
        nonlocal MPI, world, intercomm
        MPI = _import_mpi()
        executor_world = _init_mpi(
            MPI, rank - rank_offset, topology.world_size - rank_offset, platform=topology.controller_platform
        )
        intercomm = executor_world.Connect(mpi_port, root=0)
        world = intercomm.Merge(high=True)
        world.Set_errhandler(MPI.ERRORS_RETURN)
        if world.Get_rank() != rank or world.Get_size() != topology.world_size:
            raise RuntimeError("joined MPI executor rank does not match the topology")

    def gate(error=None, *, cleanup=cleanup_startup):
        nonlocal gate_started, deadline
        gate_started = True
        gate_options = {"join": join_executor} if external_controller else {}
        root_deadline = _pre_mpi_gate(
            startup_host,
            startup_port,
            startup_token,
            rank,
            topology.startup_timeout_s,
            error,
            deadline=deadline + topology.session_timeout_s,
            cleanup=lambda: report_startup_cleanup(cleanup),
            **gate_options,
        )
        if root_deadline is not None:
            deadline = min(deadline, root_deadline)

    def configure_direct_worker(candidate):
        hub = _make_hub(topology, rank, session_id)

        def cleanup_prefork() -> bool:
            _close_executor_resources(candidate, hook_state[0], prefork=True)
            return not candidate._has_live_resources()  # noqa: SLF001

        def start_progress():
            nonlocal MPI, world, progress
            if not gate_started:
                gate(cleanup=cleanup_prefork)
            if world is None:
                MPI = _import_mpi()
                world = _init_mpi(MPI, rank, topology.world_size, platform=topology.controller_platform)
                if failure is not None:
                    failure.start()
            progress = _SchedulerProgress(
                MPI, world, hub, topology, failure=failure, external_controller=external_controller, owner_rank=rank
            )
            return progress

        candidate._global_cluster_id = _cluster_id(session_id, rank)  # noqa: SLF001
        candidate._configure_mpi_direct(  # noqa: SLF001
            topology,
            session_id,
            hub,
            parent_rank=rank,
            start_progress=start_progress,
            job_failed=failure.requested.is_set if failure is not None else None,
        )

    try:
        if data.get("bootstrap"):
            startup_record, deadline = _receive_rank_startup(startup_host, startup_port, startup_token, rank, deadline)
        _validate_rank_host(topology, rank)
        _assert_native_wire_constants()
        if l3_controller or nested_scheduler or (rank == 0 and topology.uses_native_progress):
            _native_progress_type()
        if rank == 0:
            from .startup_preparation import _install_node_artifacts  # noqa: PLC0415

            _install_node_artifacts(startup_record.get("startup_artifacts", []))
            if l3_controller:
                from .remote_l3_session import _install_manifest_inner_registry  # noqa: PLC0415

                worker = _create_rank_worker(topology, None)
                configure_direct_worker(worker)
                _install_manifest_inner_registry(
                    {
                        **startup_record,
                        "platform": topology.controller_platform,
                        "runtime": topology.controller_runtime,
                    },
                    worker,
                )
                worker.init(_startup_deadline=deadline)
        elif not cpu_subworker:
            assert spec is not None
            worker = _create_rank_worker(topology, spec)
            if nested_scheduler:
                configure_direct_worker(worker)
            if data.get("bootstrap"):
                # Application-owned jobs admit device initialization only after the MPI join.
                startup_state = _prepare_executor(
                    worker, spec, startup_record, None if external_controller else deadline, hook_state
                )
            elif not external_controller:
                _init_executor(worker, spec, deadline)
    except BaseException as exc:
        startup_error = exc

    try:
        if not gate_started:
            gate(startup_error)
        if startup_error is not None and MPI is None:
            raise startup_error
    except _UnconfirmedExecutorDrain:
        os._exit(124)
    except BaseException as gate_error:
        if not cleanup_started:
            try:
                report_startup_cleanup(cleanup_startup)
            except _UnconfirmedExecutorDrain:
                os._exit(124)
        if startup_error is not None and startup_error is not gate_error:
            raise startup_error from gate_error
        raise

    if MPI is None:
        MPI = _import_mpi()
    try:
        if startup_error is not None:
            report_startup_cleanup(cleanup_startup)
            raise startup_error
        if world is None:
            world = _init_mpi(MPI, rank, topology.world_size, platform=topology.controller_platform)
            if failure is not None:
                failure.start()
        if external_controller and failure is not None:
            failure.start()
        if external_controller and not cpu_subworker:
            assert worker is not None and spec is not None
            try:
                if failure is not None and failure.requested.is_set():
                    raise RuntimeError(_RUNTIME_FAILURE)
                _init_executor(worker, spec, deadline)
            except BaseException as exc:
                if failure is not None:
                    failure.request(exc)
                report_startup_cleanup(cleanup_startup)
                raise
        if rank == 0:
            if progress is None and topology.uses_native_progress:
                hub = _make_hub(topology, rank, session_id)
                progress = _SchedulerProgress(MPI, world, hub, topology, failure=failure)
            _run_controller(
                MPI,
                world,
                topology,
                session_id,
                controller,
                reporter,
                startup_record,
                prepared_worker=worker,
                progress=progress,
                failure=failure,
            )
        else:
            assert spec is not None
            if cpu_subworker:
                return _run_subworker_executor(MPI, world, topology, session_id, spec, reporter, failure)
            assert worker is not None
            return _run_executor(
                MPI,
                world,
                topology,
                session_id,
                spec,
                worker,
                reporter,
                startup_state=startup_state,
                failure=failure,
                parent_progress=progress,
            )
        return 0
    except _MpiDirectCleanupError:
        return 1
    except BaseException:
        print(
            f"[mpi-direct rank={rank} host={socket.gethostname()}] fatal error after MPI initialization",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        if failure is not None and failure.requested.is_set():
            return 1
        if external_controller:
            os._exit(1)
        if progress is not None:
            progress.abort_if_owned(topology.session_timeout_s)
        with contextlib.suppress(BaseException):
            (world if world is not None else MPI.COMM_WORLD).Abort(1)
        raise
    finally:
        if failure is not None:
            if failure.requested.is_set():
                # Keep the rank alive until the supervisor receives all close results or its budget expires.
                threading.Event().wait(report_settings["failure_timeout_s"] + SUPERVISOR_EXIT_GRACE_S)
                os._exit(1)
            failure.close()
        if intercomm is not None:
            assert world is not None
            world.Free()
            intercomm.Disconnect()
        if MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--startup-host", required=True)
    parser.add_argument("--startup-port", type=int, required=True)
    return run_runtime(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
