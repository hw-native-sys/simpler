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
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from stat import S_ISDIR
from typing import TYPE_CHECKING, Any, Callable, TypedDict

from ._parent_cancel import SessionCancellation
from ._runtime_env import unpack_runtime_env
from ._worker_tree import WorkerPlan, local_worker_ips, validate_local_ips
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
from .startup_artifacts import _install_node_artifacts

COMMAND_REQUEST_TAG = int(MpiDirectTag.COMMAND_REQUEST)
COMMAND_REPLY_TAG = int(MpiDirectTag.COMMAND_REPLY)
HEALTH_TAG = int(MpiDirectTag.HEALTH)
LIFECYCLE_TAG = int(MpiDirectTag.LIFECYCLE)
_MPI_GATE_RETRY_INTERVAL_S = 0.01
_RUNTIME_FAILURE = "MPI job is closing after a rank failure"
_SYS_CLASS = Path("/sys/class")

if TYPE_CHECKING:
    from .remote_l3_protocol import Frame, FrameHeader


class _CommandLoopOptions(TypedDict, total=False):
    cancellation: SessionCancellation | None
    forward_mapped_host: bool
    poll_staging: bool
    defer_early_launch: Callable[[int], bool]
    cleanup_errors: list[BaseException]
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
    if host not in local:
        raise ValueError(f"MPI rank {rank} host {host} is not assigned to this machine")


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
    join: Callable[[str], None],
) -> float:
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
                if response.get("state") == "go_mpi":
                    join_started = True
                    mpi_port = response.get("mpi_port")
                    if not isinstance(mpi_port, str) or not mpi_port:
                        raise RuntimeError("MPI startup gate did not supply a join port")
                    join(mpi_port)
                    response = _gate_recv(sock, deadline)
                    if response.get("token") != token:
                        raise RuntimeError("MPI startup gate token mismatch")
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
                if not join_started or state != "initialize_l2":
                    raise RuntimeError(str(response.get("error") or "MPI startup gate rejected rank"))
                budget = response.get("startup_budget_s")
                if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0 <= budget < math.inf:
                    raise ValueError("invalid MPI Worker startup budget")
                return ready_at + budget
        except (OSError, TimeoutError, ConnectionError) as exc:
            if join_started:
                raise
            last_error = exc
            retry_remaining = deadline - time.monotonic()
            if retry_remaining > 0:
                time.sleep(min(_MPI_GATE_RETRY_INTERVAL_S, retry_remaining))
            continue


def _wait_subworker_transfer(request, frame, failure: _RankFailureDrain) -> None:
    while not request.Test():
        if failure.requested.is_set():
            failure.interrupted_transfer = (request, frame)
            raise RuntimeError(_RUNTIME_FAILURE)


class _SubworkerFrames:
    """The serialized command loop borrows one wire buffer. Heartbeats use independent storage."""

    def __init__(self, failure: _RankFailureDrain | None) -> None:
        self.failure = failure
        self._storage = bytearray()

    def reserve(self, size: int) -> memoryview:
        if size > len(self._storage):
            self._storage = bytearray(size)
        return memoryview(self._storage)[:size]


def _receive_frame(MPI, world, source: int, tag: int | None = None, frames: _SubworkerFrames | None = None):
    failure = frames.failure if frames is not None else None
    if failure is not None and failure.requested.is_set():
        raise RuntimeError(_RUNTIME_FAILURE)
    status = MPI.Status()
    message = world.improbe(source=source, tag=MPI.ANY_TAG if tag is None else tag, status=status)
    if message is None:
        return None
    count = int(status.Get_count(MPI.BYTE))
    if count < FRAME_HEADER_BYTES or count > MAX_FRAME_BYTES:
        raise RuntimeError(f"MPI frame length {count} is outside the SLR3 bounds")
    frame = frames.reserve(count) if frames is not None else bytearray(count)
    if failure is None:
        message.Recv([frame, MPI.BYTE])
    else:
        _wait_subworker_transfer(message.Irecv([frame, MPI.BYTE]), frame, failure)
    return status, frame.toreadonly() if isinstance(frame, memoryview) else bytes(frame)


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

    def stop(self, timeout_s: float) -> None:
        if not self.draining_failure:
            self._native.drain(timeout_s)


def _supports_l2_staging(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec) -> bool:
    return (
        spec.level == 2
        and (topology.executor_for_rank(spec.parent_rank).level if spec.parent_rank else topology.controller_level) == 3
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


def _rank_settings(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "platform": spec.platform,
        "runtime": spec.runtime,
        "comm_profile": spec.comm_profile,
        "collect_across_runs": spec.collect_across_runs,
        "startup_timeout_s": topology.startup_timeout_s,
        "session_timeout_s": topology.session_timeout_s,
        "disable_pgo": topology.controller_disable_pgo,
    }
    if spec.level == 2:
        settings["device_id"] = spec.device_ids[0]
    else:
        if topology.heap_ring_size is not None:
            settings["heap_ring_size"] = topology.heap_ring_size
        if topology.py_control_timeout_s is not None:
            settings["py_control_timeout_s"] = topology.py_control_timeout_s
    return settings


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
        self._subworker_frames = _SubworkerFrames(failure) if spec.level == 0 else None
        self._task_sequence = 0
        self._queued_staging: deque[bytes] = deque()
        self._parent_progress = parent_progress
        self._session_timeout_s = session_timeout_s

    def send_stage_read(self, sequence: int, name, chunk: memoryview) -> None:
        from .remote_l3_protocol import FrameHeader, FrameType, stage_read_reply_prefix  # noqa: PLC0415

        assert self._subworker_frames is not None
        header = FrameHeader(FrameType.CONTROL_REPLY, self._session_id, self._spec.worker_id, sequence)
        prefix = stage_read_reply_prefix(header, name, len(chunk))
        frame = self._subworker_frames.reserve(len(prefix) + len(chunk))
        frame[: len(prefix)] = prefix
        frame[len(prefix) :] = chunk
        self._send(frame, COMMAND_REPLY_TAG)

    def _send(self, data: bytes | memoryview, tag: int) -> None:
        if self._parent_progress is not None:
            self._parent_progress.send_to_parent(tag, bytes(data), self._session_timeout_s)
            return
        with self._mpi_mu:
            failure = self._subworker_frames.failure if self._subworker_frames is not None else None
            if failure is not None and failure.requested.is_set():
                raise RuntimeError(_RUNTIME_FAILURE)
            request = self._world.Isend([data, self._MPI.BYTE], dest=self._spec.parent_rank, tag=tag)
            if failure is None:
                request.Wait()
            else:
                _wait_subworker_transfer(request, data, failure)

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
                (
                    (self._parent_progress is not None and self._parent_progress.draining_failure)
                    or (self._failure is not None and self._failure.requested.is_set())
                )
                and isinstance(exc, RuntimeError)
                and str(exc) == _RUNTIME_FAILURE
            ):
                # The supervisor requested local resource cleanup.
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
        return bytes(raw)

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

    def _check_retirement(self, run, native, ccu, exc):
        from .remote_l3_session import _confirmed_run_failure, _L2EndpointFailure  # noqa: PLC0415

        # A partially started mission must keep a healthy command route
        # for the coordinated stop, even if local retirement is uncertain.
        if not (ccu is not None and ccu.started) and not _confirmed_run_failure(run, native, exc):
            raise _L2EndpointFailure("L2 run retirement unconfirmed") from exc
        self._check_retirement_channel(exc)

    def _check_retirement_channel(self, exc):
        from .remote_l3_session import _L2EndpointFailure  # noqa: PLC0415

        # Job failure also signals the native cancellation flag. A retired
        # run cannot make a failed command channel safe to acknowledge.
        if self._failure is not None and self._failure.requested.is_set():
            raise _L2EndpointFailure(_RUNTIME_FAILURE) from exc
        if self._health_error is not None:
            raise _L2EndpointFailure("executor heartbeat failed") from self._health_error

    def _prepare_ccu_front(self, sequence, stage_command, run, native, cancelled):
        from .remote_l3_session import (  # noqa: PLC0415
            RunPreparationRefused,
            _ChipRunCancelledBeforeLaunch,
            _L2EndpointFailure,
        )

        try:
            if not cancelled and native.preparation_disposition.name != "NATIVE_PREPARED":
                try:
                    native._prepare_front()  # noqa: SLF001
                except RunPreparationRefused:
                    # The lane rolled back the reservation. Publish that
                    # result on the Python handle before returning credit.
                    run.wait()
                    raise
                try:
                    cancelled = self._peer_cancel_requested(sequence, stage_command, before_submit=True)
                except Exception as exc:
                    raise _L2EndpointFailure("CCU preparation channel failed") from exc
            if not cancelled and native.preparation_disposition.name == "NATIVE_PREPARED":
                return
            native.abandon()
            run.wait()
            if cancelled:
                raise _ChipRunCancelledBeforeLaunch("peer failed before CCU activation")
            raise RuntimeError("CCU requires native preparation before activation")
        except _L2EndpointFailure:
            raise
        except BaseException as exc:
            self._check_retirement_channel(exc)
            if not run.finalized:
                # A native rollback failure still needs the live channel for
                # coordinated shutdown. No local discard is safe yet.
                raise RuntimeError(f"CCU preparation retirement unconfirmed: {exc}") from exc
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
        ccu=None,
    ) -> None:
        from .remote_l3_session import _CcuLaneFenced, _L2EndpointFailure  # noqa: PLC0415

        try:
            cancellation_received = self._peer_cancel_requested(sequence, stage_command, before_submit=True)
        except Exception as exc:
            raise _L2EndpointFailure(str(exc)) from exc
        run, request_cancel = staged_run or self._submit_front(worker, target, args, config, cancellation_received)
        native = worker._chip_run_for(run._run_id)  # noqa: SLF001
        if ccu is not None:
            self._prepare_ccu_front(sequence, stage_command, run, native, cancellation_received)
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
                except _CcuLaneFenced as exc:
                    exc.front = (run, request_cancel)
                    request_cancel()
                    raise
                except BaseException as exc:
                    self._fail_l2_progress(run, native, request_cancel, exc)
                if cancellation_received:
                    request_cancel()
            run.wait()
        except _CcuLaneFenced as exc:
            self._check_retirement_channel(exc)
            raise
        except _L2EndpointFailure:
            raise
        except BaseException as exc:
            self._check_retirement(run, native, ccu, exc)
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
                    received = _receive_frame(
                        self._MPI, self._world, self._spec.parent_rank, None, self._subworker_frames
                    )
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


def _bind_subworker_stage(stage, tensors):
    from .remote_l3_protocol import HOST_FD, HOST_STAGED, MAX_STAGE_BYTES  # noqa: PLC0415
    from .task_interface import _required_remote_access_for_tag  # noqa: PLC0415

    if stage.used or (stage.single_inout and len(tensors) != 1):
        raise ValueError("MPI SubWorker expected one staged TASK")
    stage.used = True
    mappings = {}
    writeback = 0
    for i, (tensor, desc, tag, extent) in enumerate(tensors):
        if desc.flags & HOST_FD:
            continue
        if not desc.flags & HOST_STAGED or desc.generation != stage.token or desc.nbytes != extent:
            raise ValueError("invalid MPI SubWorker stage descriptor")
        bits = _required_remote_access_for_tag(tag)
        if bits & 2:
            writeback += desc.nbytes
            if writeback > MAX_STAGE_BYTES:
                raise ValueError("MPI SubWorker stage exceeds the writeback limit")
        origin = desc.inline_payload_offset
        end = tensor.byte_offset + desc.nbytes
        if end > tensor.buffer.nbytes or origin + tensor.buffer.nbytes > MAX_STAGE_BYTES:
            raise ValueError("MPI SubWorker stage exceeds its backing")
        key = tensor.buffer.identity
        ref, start, views = mappings.setdefault(key, (tensor.buffer, origin, []))
        if ref != tensor.buffer or origin != start:
            raise ValueError("inconsistent MPI SubWorker backing")
        views.append((i, origin + tensor.byte_offset, end, bits))

    return _subworker_images(stage, mappings)


def _subworker_images(stage, mappings):
    from .remote_l3_session import _PrivateHostImage  # noqa: PLC0415

    # The sidecars carry the same compact arena offsets as inline tasks. Connected
    # prefixes share an image, but each mapping retains its own grant and origin.
    regions = []
    covered = 0
    for ref, origin, views in sorted(mappings.values(), key=lambda entry: entry[1]):
        if origin > covered or max(view[2] for view in views) != ref.nbytes:
            raise ValueError("invalid MPI SubWorker stage layout")
        if origin == covered:
            regions.append([])
        regions[-1].append((ref, origin, views))
        covered = max(covered, origin + ref.nbytes)

    images = {}
    if len(regions) != len(stage.views):
        raise ValueError("MPI SubWorker stage does not match TASK")
    for region in regions:
        start = region[0][1]
        end = max(origin + ref.nbytes for ref, origin, _ in region)
        members = [v for _, _, views in region for v in views]
        first = min(v[0] for v in members)
        begin = min(v[1] for v in members)
        direction = 0
        for _, _, _, bits in members:
            direction |= bits
        try:
            view = stage.require_region(first, end - begin, direction)
        except ValueError as exc:
            raise ValueError("invalid or incomplete MPI SubWorker stage") from exc
        if begin > start:
            # The wire omits the leading gap. Restore it lazily for window-relative offsets.
            image = _PrivateHostImage(end - start)
            if direction & 1:
                cursor = 0
                for lo, hi in view.gaps or ():
                    ctypes.memmove(image.base + begin - start + cursor, view.backing.base + cursor, lo - cursor)
                    cursor = hi
                ctypes.memmove(image.base + begin - start + cursor, view.backing.base + cursor, view.size - cursor)
            view.backing = image
            view.offset = begin - start
        for ref, origin, _ in region:
            images[ref.identity] = (view.backing, origin - start)
    return images


def _subworker_tensors(args):
    from .buffer import AddressSpace  # noqa: PLC0415
    from .remote_l3_protocol import (  # noqa: PLC0415
        MAX_INLINE_PAYLOAD_BYTES,
        RemoteAddressSpace,
        decode_tensor_argument,
    )
    from .remote_l3_session import _tensor_extent_bytes  # noqa: PLC0415
    from .task_interface import TensorTransfer  # noqa: PLC0415

    if args.callable_refs:
        raise ValueError("MPI SubWorker arguments cannot carry callable references")
    if args.ccu_bindings:
        raise ValueError("MPI SubWorker arguments cannot carry CCU bindings")
    if len(args.tensors) != len(args.remote_desc):
        raise ValueError("MPI SubWorker descriptor count does not match tensor count")
    if len(args.inline_payload) > MAX_INLINE_PAYLOAD_BYTES:
        raise ValueError("MPI SubWorker Host tensor staging exceeds the inline byte limit")
    for tensor, sidecar in zip(args.tensors, args.remote_desc):  # noqa: B905 -- count validated above
        desc = sidecar.desc
        descriptor = tensor.buffer
        if (
            not sidecar.present
            or desc is None
            or desc.address_space != RemoteAddressSpace.HOST_INLINE
            or descriptor.address_space != AddressSpace.HOST
        ):
            raise ValueError("MPI SubWorker requires inline Host tensor arguments")
        tag, transfer = decode_tensor_argument(desc, descriptor)
        if transfer not in (TensorTransfer.NONE, TensorTransfer.H2D):
            raise ValueError("invalid MPI SubWorker Host transfer")
        yield tensor, desc, tag, _tensor_extent_bytes(tensor)


def _subworker_fd_view(stage, tensor, desc, extent):
    from .remote_l3_protocol import HOST_STAGED  # noqa: PLC0415
    from .remote_l3_session import _SubHostStage  # noqa: PLC0415

    if not isinstance(stage, _SubHostStage) or not stage.fd.local:
        raise ValueError("MPI SubWorker requires inline Host data without a local FD link")
    end = tensor.byte_offset + extent
    if (
        desc.flags & HOST_STAGED
        or desc.inline_payload_offset
        or desc.inline_payload_len
        or desc.nbytes != extent
        or end > tensor.buffer.nbytes
    ):
        raise ValueError("invalid MPI SubWorker Host FD view")
    buffer = stage.fd.resolve(tensor.buffer)
    # MappedArg applies byte_offset at export. Keep the original geometry and
    # pin the mapping through any escaped memoryview without exposing its tail.
    with buffer._pin_host_mapping() as view:  # noqa: SLF001 -- direction checked against the owner grant
        return buffer.base, view[:end]


def _execute_subworker_task(function, args, stage=None, domains=None) -> bytes:
    from ._registration_scope import check_callback_result  # noqa: PLC0415
    from .buffer import ImportedBuffer, MappedArg, MappedArgs  # noqa: PLC0415
    from .remote_l3_protocol import (  # noqa: PLC0415
        HOST_FD,
        HOST_INLINE_WRITEBACK,
        HOST_STAGED,
        MAX_INLINE_PAYLOAD_BYTES,
    )

    tensors = list(_subworker_tensors(args))
    staged = stage is not None and bool(stage.views)
    if staged and args.inline_payload:
        raise ValueError("MPI SubWorker expected one staged TASK")
    images = _bind_subworker_stage(stage, tensors) if staged else {}
    arena = ctypes.create_string_buffer(args.inline_payload, len(args.inline_payload))
    base = ctypes.addressof(arena)
    arena_view = memoryview(arena)
    views = []
    writebacks = []
    writeback_size = 0
    for tensor, desc, tag, extent in tensors:
        descriptor = tensor.buffer
        byte_offset = tensor.byte_offset
        if desc.flags & HOST_FD:
            address, view = _subworker_fd_view(stage, tensor, desc, extent)
        elif staged:
            image, delta = images[descriptor.identity]
            address = image.base + delta
            view = image.storage[delta : delta + descriptor.nbytes]
        else:
            start = desc.inline_payload_offset
            if (
                desc.flags & HOST_STAGED
                or desc.inline_payload_len != desc.nbytes
                or not 0 <= start <= len(args.inline_payload) - desc.nbytes
            ):
                raise ValueError("MPI SubWorker requires inline Host tensor arguments")
            if descriptor.nbytes != desc.nbytes or byte_offset + extent > desc.nbytes:
                raise ValueError("MPI SubWorker tensor view exceeds its staged backing")
            address = base + start
            view = arena_view[start : start + desc.nbytes]
            if desc.flags & HOST_INLINE_WRITEBACK:
                writeback_size += extent
                if writeback_size > MAX_INLINE_PAYLOAD_BYTES:
                    raise ValueError("MPI SubWorker Host tensor writeback exceeds the inline byte limit")
                writebacks.append((address + byte_offset, extent))
        backing = ImportedBuffer(
            descriptor.identity, address, descriptor.nbytes, descriptor=descriptor, staged_view=view
        )
        views.append(MappedArg(backing, byte_offset, tensor.shapes, tensor.strides, tensor.dtype, tag))

    mapped = MappedArgs(views, args.scalars)
    if args.domain_contexts:
        if domains is None:
            raise ValueError("MPI SubWorker requires a domain table")
        with domains.bind(mapped, args.domain_contexts):
            check_callback_result(function(mapped), "SubWorker callback")
    else:
        check_callback_result(function(mapped), "SubWorker callback")
    if staged and stage is not None:
        stage.complete = True
    return b"".join(ctypes.string_at(address, size) for address, size in writebacks)


def _run_subworker_executor(MPI, world, topology, session_id, spec, reporter, failure) -> int:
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
    from .remote_l3_session import (  # noqa: PLC0415
        _STAGE_COMMANDS,
        _control_reply,
        _control_result_reply,
        _format_remote_error,
        _SubHostStage,
    )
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
    from .subworker_windows import SubWorkerDomains  # noqa: PLC0415

    domains = SubWorkerDomains()
    stage = _SubHostStage(local=topology.deployment_host(spec.rank) == topology.deployment_host(spec.parent_rank))

    def process_next() -> bool:
        # A command owns its frame, decoded chunk and reply only until the synchronous send completes.
        frame = conn.receive_frame()
        header = frame.header
        if header.frame_type == FrameType.SHUTDOWN:
            return False
        if header.frame_type == FrameType.CONTROL:
            control = decode_control(frame.payload)
            prior_token = stage.token
            try:
                if control.control_name in _STAGE_COMMANDS and control.control_version == 1:
                    result = stage.control(control.control_name, control.command_bytes)
                elif control.control_name == ControlName.SUB_DOMAIN and control.control_version == 1:
                    domains.control(control.command_bytes)
                    result = b""
                elif control.control_name == ControlName.MPI_SUB_CONTROL and control.control_version == 1:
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
                    result = b""
                else:
                    raise ValueError("CPU SubWorker requires a version 1 MPI_SUB_CONTROL command")
            except Exception as exc:  # noqa: BLE001
                code = stage.open_error(control.control_name, prior_token)
                _control_reply(
                    conn,
                    manifest,
                    header.sequence,
                    control.control_name,
                    control.control_version,
                    code,
                    _format_remote_error(f"{label} control sequence={header.sequence}", exc),
                )
            else:
                if isinstance(result, memoryview):
                    with result:
                        conn.send_stage_read(header.sequence, control.control_name, result)
                else:
                    _control_result_reply(conn, manifest, header.sequence, control.control_name, 1, result)
            return True
        error = ""
        host_writeback = b""
        try:
            if header.frame_type != FrameType.TASK:
                raise ValueError("CPU SubWorker expected a task")
            task = decode_task_payload(bytes(frame.payload))
            function = registry[identities[task.callable_digest]]
            host_writeback = _execute_subworker_task(function, task.args, stage, domains)
        except Exception as exc:  # noqa: BLE001
            error = _format_remote_error(f"{label} sequence={header.sequence}", exc)
        conn.send_frame(
            FrameHeader(FrameType.COMPLETION, session_id, spec.worker_id, header.sequence),
            encode_completion(header.sequence, int(bool(error)), error, host_writeback),
        )
        return True

    failures = []
    try:
        hello = HelloPayload(session_id, spec.worker_id, spec.comm_profile, 0, ReadyState.READY)
        conn.send_frame(FrameHeader(FrameType.HELLO, session_id, spec.worker_id, 0), encode_hello(hello))
        while process_next():
            pass
    finally:
        try:
            domains.close()
        except BaseException as exc:
            failures.append(cleanup_failure("MPI SubWorker domain release", exc))
            if not isinstance(exc, Exception):
                raise
        finally:
            try:
                stage.shutdown()
            except Exception as exc:  # noqa: BLE001
                failures.append(cleanup_failure("MPI SubWorker Host release", exc))
                raise
            finally:
                try:
                    conn.close()
                except Exception as exc:  # noqa: BLE001
                    failures.append(cleanup_failure("MPI SubWorker channel close", exc))
                    raise
                finally:
                    if reporter is not None:
                        reporter.finish(failures)
    return 1 if failures else 0


def _run_executor(  # noqa: PLR0912 -- command, device, and transport outcomes are independent
    MPI,
    world,
    topology: MpiDirectTopology,
    session_id: int,
    spec,
    worker,
    reporter: _RankCleanupReporter | None = None,
    *,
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
        "mpi_worker_path": topology.worker_path(spec.rank),
        "mpi_local_stage": topology.deployment_host(spec.rank) == topology.deployment_host(spec.parent_rank),
        "mpi_local_host_map": topology.supports_host_map(spec),
    }
    cleanup_errors: list[BaseException] = []
    fatal_error: BaseException | None = None

    def request_failure(exc: BaseException) -> None:
        # A scheduler transport error can reach a nested scheduler's heartbeat
        # reader first. The supervisor still needs the failure notification.
        health_error = channel._health_error
        if (
            failure is not None
            and (spec.level == 2 or parent_progress is not None)
            and not failure.requested.is_set()
            and isinstance(exc, Exception)
            and not isinstance(exc, MPI.Exception)
            and (health_error is None or parent_progress is not None)
        ):
            failure.request(health_error if health_error is not None else exc)

    try:
        if spec.level == 3:
            worker._retired_forwarded_exports = {}
        kwargs: _CommandLoopOptions = {"cleanup_errors": cleanup_errors, "cancellation": cancellation}
        if parent_progress is not None:
            kwargs["forward_mapped_host"] = True
        if parent_progress is not None and _supports_l3_staging(topology, spec):
            assert worker._orch is not None  # noqa: SLF001
            depth = worker._orch._o._admissible_depth  # noqa: SLF001
            siblings_on_host = sum(rank.host == spec.host for rank in siblings)
            budget = mpi_staging_limit(siblings_on_host, topology.max_pending_frame_bytes, executor=True)
            manifest["staging_grant"] = min(2, depth, budget)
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
        _run_command_loop(channel, manifest, worker, **kwargs)
    except BaseException as exc:  # noqa: BLE001
        fatal_error = exc
        request_failure(exc)
    failures = [cleanup_failure("command-loop buffer release", exc) for exc in cleanup_errors]
    if fatal_error is None:
        fatal_error = next((exc for exc in cleanup_errors if not isinstance(exc, Exception)), None)
    region_error = next((exc for exc in cleanup_errors if isinstance(exc, ProviderRegionDrainUnconfirmed)), None)
    if region_error is not None:
        # Resetting the device here could reclaim provider memory whose Host mappings
        # are still live. Let the supervisor handle the failed rank after its report.
        fatal_error = fatal_error or region_error
    else:
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            failures.append(cleanup_failure(f"L{spec.level} Worker.close", exc))
            if fatal_error is None and not isinstance(exc, Exception):
                fatal_error = exc
    try:
        channel.close()
    except BaseException as exc:  # noqa: BLE001
        failures.append(cleanup_failure("MPI channel close", exc))
        fatal_error = fatal_error or exc
    if reporter is not None:
        reporter.finish(failures)
    if isinstance(fatal_error, ProviderRegionDrainUnconfirmed) and (failure is None or not failure.requested.is_set()):
        print(str(fatal_error), file=sys.stderr, flush=True)
        os._exit(124)
    if fatal_error is not None:
        raise fatal_error
    return 1 if failures else 0


def _init_executor(worker, spec: MpiDirectExecutorSpec, deadline) -> None:
    worker.init(runtime_env=unpack_runtime_env(spec.runtime_env), _startup_deadline=deadline)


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


def _create_rank_worker(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec):
    from .worker import Worker  # noqa: PLC0415

    plan = WorkerPlan.from_topology(topology.worker_topology(spec.rank), _rank_settings(topology, spec))
    worker = Worker._from_mpi_rank(plan)  # noqa: SLF001
    if _supports_l2_staging(topology, spec):
        local_ranks = sum(child.level == 2 and child.host == spec.host for child in topology.executors)
        worker._mpi_staging_grant = mpi_staging_limit(  # noqa: SLF001
            local_ranks, topology.max_pending_frame_bytes, executor=True
        )
    return worker


def run_runtime(  # noqa: PLR0912, PLR0915 -- rank admission and cleanup share the same resources
    manifest_json: str,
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
    # The application joins as rank zero after MPICH starts the executors.
    rank = _launcher_rank() + 1
    spec = topology.executor_for_rank(rank)
    deadline = time.monotonic() + topology.startup_timeout_s
    worker = None
    startup_error: BaseException | None = None
    MPI = world = progress = intercomm = None
    cleanup_started = False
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
                spec.public_worker_id,
                spec.role,
            ),
        )
        if report_settings is not None
        else None
    )
    failure = _RankFailureDrain(reporter) if reporter is not None else None

    def report_startup_cleanup() -> bool:
        nonlocal cleanup_started
        cleanup_started = True
        failures = []
        try:
            if worker is not None:
                worker.close()
                if worker._has_live_resources():  # noqa: SLF001
                    failures.append("startup rollback retained live Worker resources")
        except BaseException as exc:
            failures.append(cleanup_failure("startup rollback", exc))
            traceback.print_exc(file=sys.stderr)
        finally:
            if reporter is not None:
                reporter.finish(failures)
        return not failures

    def join_executor(mpi_port: str) -> None:
        nonlocal MPI, world, intercomm
        MPI = _import_mpi()
        executor_world = _init_mpi(MPI, rank - 1, topology.world_size - 1, platform=topology.controller_platform)
        intercomm = executor_world.Connect(mpi_port, root=0)
        world = intercomm.Merge(high=True)
        world.Set_errhandler(MPI.ERRORS_RETURN)
        if world.Get_rank() != rank or world.Get_size() != topology.world_size:
            raise RuntimeError("joined MPI executor rank does not match the topology")

    def configure_direct_worker(candidate):
        hub = _make_hub(topology, rank, session_id)

        def start_progress():
            nonlocal progress
            progress = _SchedulerProgress(MPI, world, hub, topology, failure=failure, owner_rank=rank)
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
        _validate_rank_host(topology, rank)
        _assert_native_wire_constants()
        if spec.level >= 3:
            _native_progress_type()
        if spec.level != 0:
            worker = _create_rank_worker(topology, spec)
            if spec.level >= 3:
                configure_direct_worker(worker)
                if data.get("bootstrap"):
                    record, deadline = _receive_rank_startup(startup_host, startup_port, startup_token, rank, deadline)
                    _install_node_artifacts(record["startup_artifacts"])
    except BaseException as exc:
        startup_error = exc

    try:
        root_deadline = _pre_mpi_gate(
            startup_host,
            startup_port,
            startup_token,
            rank,
            topology.startup_timeout_s,
            startup_error,
            deadline=deadline + topology.session_timeout_s,
            cleanup=report_startup_cleanup,
            join=join_executor,
        )
        deadline = min(deadline, root_deadline)
        if startup_error is not None:
            raise startup_error
    except BaseException as gate_error:
        if not cleanup_started:
            report_startup_cleanup()
        if startup_error is not None and startup_error is not gate_error:
            raise startup_error from gate_error
        raise

    try:
        try:
            if failure is not None:
                failure.start()
                if failure.requested.is_set():
                    raise RuntimeError(_RUNTIME_FAILURE)
            if spec.level != 0:
                assert worker is not None
                _init_executor(worker, spec, deadline)
        except BaseException as exc:
            try:
                if failure is not None:
                    failure.request(exc, operation=f"{spec.role} startup")
            finally:
                report_startup_cleanup()
            raise
        if spec.level == 0:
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
            failure=failure,
            parent_progress=progress,
        )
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
        os._exit(1)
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
        if MPI is not None and MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--startup-host", required=True)
    parser.add_argument("--startup-port", type=int, required=True)
    return run_runtime(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
