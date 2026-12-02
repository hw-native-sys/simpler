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
import importlib
import json
import os
import queue
import runpy
import socket
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Callable, TypedDict

from .mpi_direct_bootstrap import receive_startup
from .mpi_direct_cleanup import MpiDirectCleanupReport, _RankCleanupReporter, cleanup_failure
from .mpi_direct_protocol import (
    MPI_DIRECT_STARTUP_TOKEN_ENV,
    MpiDirectTag,
    _assert_native_wire_constants,
    _gate_recv,
    _gate_send,
)
from .mpi_direct_topology import MpiDirectExecutorSpec, MpiDirectTopology, load_runtime_manifest_data
from .remote_l3_limits import FRAME_HEADER_BYTES, MAX_FRAME_BYTES
from .remote_l3_protocol import Frame, FrameHeader, FrameType, decode_frame, decode_frame_header, encode_frame

COMMAND_REQUEST_TAG = int(MpiDirectTag.COMMAND_REQUEST)
COMMAND_REPLY_TAG = int(MpiDirectTag.COMMAND_REPLY)
HEALTH_TAG = int(MpiDirectTag.HEALTH)
LIFECYCLE_TAG = int(MpiDirectTag.LIFECYCLE)
_MPI_GATE_RETRY_INTERVAL_S = 0.01


class _UnconfirmedExecutorDrain(RuntimeError):
    pass


class _MpiDirectCleanupError(RuntimeError):
    pass


class _CommandLoopOptions(TypedDict, total=False):
    cleanup_errors: list[BaseException]
    task_completed: Callable[[], None] | None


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


def _import_mpi():
    try:
        import mpi4py  # noqa: PLC0415

        mpi4py.rc.initialize = False
        mpi4py.rc.finalize = False
        mpi4py.rc.thread_level = "serialized"
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("direct MPI runtime requires mpi4py and a matching MPI installation") from exc
    return MPI


def _init_mpi(MPI, expected_rank: int, expected_world_size: int):
    if MPI.Is_initialized():
        raise RuntimeError("MPI was initialized before simpler.mpi_direct_runtime called MPI.Init_thread")
    provided = MPI.Init_thread(required=MPI.THREAD_SERIALIZED)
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
) -> None:
    deadline = time.monotonic() + float(timeout_s) if deadline is None else deadline
    last_error: BaseException | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MPI startup gate connection timed out") from last_error
        try:
            with socket.create_connection((host, int(port)), timeout=min(remaining, 1.0)) as sock:
                sock.settimeout(max(1.0, remaining))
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
                if state != "go_mpi":
                    raise RuntimeError(str(response.get("error") or "MPI startup gate rejected rank"))
                return
        except (OSError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            retry_remaining = deadline - time.monotonic()
            if retry_remaining > 0:
                time.sleep(min(_MPI_GATE_RETRY_INTERVAL_S, retry_remaining))
            continue


def _receive_frame(MPI, world, source: int):
    status = MPI.Status()
    message = world.improbe(source=source, tag=MPI.ANY_TAG, status=status)
    if message is None:
        return None
    count = int(status.Get_count(MPI.BYTE))
    if count < FRAME_HEADER_BYTES or count > MAX_FRAME_BYTES:
        raise RuntimeError(f"MPI frame length {count} is outside the SLR3 bounds")
    frame = bytearray(count)
    message.Recv([frame, MPI.BYTE])
    return status, bytes(frame)


class _ControllerProgress:
    def __init__(self, MPI, world, hub, health_timeout_s: float = 30.0, *, parent_rank: int | None = None) -> None:
        self._MPI = MPI
        self._world = world
        self._hub = hub
        self._health_timeout_s = health_timeout_s
        self._idle_wait_s = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="simpler-mpi-direct-progress", daemon=True)
        self._error: BaseException | None = None
        self.parent_rank = parent_rank
        self.parent_requests: queue.SimpleQueue[tuple[Any, bytes]] = queue.SimpleQueue()
        self._parent_replies: queue.SimpleQueue[tuple[int, bytes, threading.Event]] = queue.SimpleQueue()

    def reply_to_parent(self, tag: int, frame: bytes, timeout_s: float) -> None:
        complete = threading.Event()
        self._parent_replies.put((tag, frame, complete))
        if not complete.wait(timeout_s):
            raise TimeoutError("MPI reply to parent did not complete")

    def enable_root_idle_wait(self, topology: MpiDirectTopology) -> None:
        # Only the root has no unsolicited parent dispatch. Local producers wake the hub on enqueue.
        if self.parent_rank is not None:
            raise ValueError("MPI root idle wait requires a rank without a parent")
        health_slack = topology.effective_health_timeout_s - topology.heartbeat_interval_s
        self._idle_wait_s = min(0.005, health_slack / 4, topology.session_timeout_s / 4, topology.startup_timeout_s / 4)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float) -> None:
        self._stop.set()
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            self._hub.fail("MPI progress thread did not drain before shutdown deadline")
            # The progress thread may still own MPI_THREAD_SERIALIZED calls.
            # Rank exit delegates cleanup to the launcher without another MPI call.
            os._exit(1)
        if self._error is not None:
            raise RuntimeError("MPI progress failed") from self._error

    def _post_parent_reply(self, in_flight) -> None:
        if self.parent_rank is None:
            return
        try:
            tag, frame, complete = self._parent_replies.get_nowait()
        except queue.Empty:
            return
        request = self._world.Isend([frame, self._MPI.BYTE], dest=self.parent_rank, tag=tag)
        in_flight.append((request, complete, frame))

    def _deliver_frame(self, status, frame, shutdown_pending, awaiting_reply) -> None:
        source, tag = int(status.Get_source()), int(status.Get_tag())
        if source == self.parent_rank:
            self.parent_requests.put((status, frame))
        elif tag == LIFECYCLE_TAG and shutdown_pending.get(source) == frame:
            # The exact shutdown echo is the last message from this rank,
            # after its serialized heartbeat sender has stopped.
            del shutdown_pending[source]
        else:
            self._hub.deliver(source, tag, frame)
            if self._idle_wait_s and tag == COMMAND_REPLY_TAG:
                header = decode_frame_header(frame)
                if header.frame_type in (FrameType.COMPLETION, FrameType.CONTROL_REPLY):
                    awaiting_reply.discard((source, header.sequence))

    def _run(self) -> None:
        in_flight: list[tuple[Any, int | threading.Event, bytes]] = []
        shutdown_pending: dict[int, bytes] = {}
        awaiting_reply: set[tuple[int, int]] = set()
        inbox_empty = False
        try:
            while True:
                remaining: list[tuple[Any, int | threading.Event, bytes]] = []
                for request, ticket, frame in in_flight:
                    if request.Test():
                        if isinstance(ticket, int):
                            self._hub.complete_outbound(ticket)
                        else:
                            ticket.set()
                    else:
                        remaining.append((request, ticket, frame))
                in_flight = remaining

                self._post_parent_reply(in_flight)

                # Replies and shutdown echoes arrive over MPI and cannot signal the local condition.
                # The bounded wait serves unsolicited health/HELLO traffic only. Enqueue wakes it directly.
                idle = inbox_empty and not (in_flight or awaiting_reply or shutdown_pending or self._stop.is_set())
                outbound = self._hub.poll_outbound(self._idle_wait_s if idle else 0.0)
                if outbound is not None:
                    ticket, target_rank, tag, frame = outbound
                    frame = bytes(frame)
                    if int(tag.value) == LIFECYCLE_TAG:
                        shutdown_pending[int(target_rank)] = frame
                    elif self._idle_wait_s and int(tag.value) == COMMAND_REQUEST_TAG:
                        awaiting_reply.add((int(target_rank), decode_frame_header(frame).sequence))
                    request = self._world.Isend(
                        [frame, self._MPI.BYTE],
                        dest=int(target_rank),
                        tag=int(tag.value),
                    )
                    in_flight.append((request, int(ticket), frame))

                received = _receive_frame(self._MPI, self._world, self._MPI.ANY_SOURCE)
                inbox_empty = received is None
                if received is not None:
                    self._deliver_frame(*received, shutdown_pending, awaiting_reply)
                self._hub.check_health(self._health_timeout_s)
                if (
                    self._stop.is_set()
                    and not in_flight
                    and not shutdown_pending
                    and self._hub.pending_frame_bytes == 0
                    and self._parent_replies.empty()
                ):
                    return
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            with contextlib.suppress(BaseException):
                self._hub.fail(f"MPI progress failure: {type(exc).__name__}: {exc}")
            try:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                self._world.Abort(1)
            finally:
                os._exit(1)


def _make_hub(topology: MpiDirectTopology, rank: int, session_id: int):
    from _task_interface import _MpiDirectTransportHub  # noqa: PLC0415

    hub = _MpiDirectTransportHub(topology.max_pending_frame_bytes)
    for spec in topology.routes_of(rank):
        hub.register_route(spec.route_id, spec.rank, session_id, spec.comm_profile)
    return hub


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
        progress: _ControllerProgress | None = None,
    ) -> None:
        self._startup_record = startup_record or {}
        self.startup_parameters = self._startup_record.get("parameters", {})
        self.startup_registry = {}
        self.topology = topology
        self.session_id = int(session_id)
        self.cluster_id = f"mpi-direct-{self.session_id:016x}"
        self._hub = progress._hub if progress is not None else _make_hub(topology, 0, session_id)
        self._progress = progress or _ControllerProgress(MPI, world, self._hub, topology.effective_health_timeout_s)
        self._workers: list[Any] = [] if prepared_worker is None else [prepared_worker]
        self._closed = False
        self._cleanup_reporter = reporter
        if progress is None:
            self._progress.enable_root_idle_wait(topology)
            self._progress.start()

    def attach(self, worker) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("MPI direct controller context is closed")
        if worker.level < 4:
            raise TypeError("MPI direct controller requires Worker(level>=4)")
        if self._workers:
            raise RuntimeError("MPI direct controller context supports exactly one attached L4 Worker")
        worker._global_cluster_id = self.cluster_id  # noqa: SLF001 -- context owns the direct-MPI topology
        worker_ids = worker._configure_mpi_direct(self.topology, self.session_id, self._hub)  # noqa: SLF001
        self._workers.append(worker)
        return worker_ids

    def create_worker(self, **config):
        """Return the prepared L3 or attach an L4 Worker for the application."""
        if self.topology.controller_level <= 3:
            if config:
                raise ValueError("a prepared MPI root uses its launch topology for device configuration")
            return self._workers[0]
        from .worker import Worker  # noqa: PLC0415

        worker = Worker(
            level=4,
            _mpi_rank_owner=self.topology.endpoint_owners[0][0] if self.topology.endpoint_owners else None,
            **config,
        )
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
                prior = getattr(worker, "_close_completion", None)
                if prior is not None and prior.done is True:
                    # The application already observed this close. Verify ownership
                    # retirement without publishing the same workload error twice.
                    error = worker._close_framework()
                    if error is not None and error is not prior.error:
                        raise error
                else:
                    worker.close()
            except BaseException as exc:  # noqa: BLE001
                close_errors.append(exc)
        if not self._hub.all_routes_shutdown:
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
                    [cleanup_failure(f"L{self.topology.controller_level} close", exc) for exc in close_errors],
                    **(
                        {"chip_teardown": self._workers[0]._rank_teardown}
                        if self.topology.controller_level == 2 and self._workers
                        else {}
                    ),
                )
        if close_errors:
            error_type = RuntimeError if transport_failed else _MpiDirectCleanupError
            raise error_type(
                f"L{self.topology.controller_level} close encountered {len(close_errors)} failure(s)"
            ) from close_errors[0]


class _ExecutorFrameChannel:
    def __init__(
        self,
        MPI,
        world,
        spec: MpiDirectExecutorSpec,
        session_id: int,
        heartbeat_interval_s: float,
        reporter: _RankCleanupReporter | None = None,
        *,
        progress: _ControllerProgress | None = None,
        timeout_s: float = 30.0,
        max_pending_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        self._MPI = MPI
        self._world = world
        self._spec = spec
        self._session_id = int(session_id)
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._mpi_mu = threading.Lock()
        self._last_new_sequence = 0
        self._deferred_frames: deque[Frame] = deque()
        self._deferred_bytes = 0
        self._max_pending_frame_bytes = max_pending_frame_bytes
        self._observation_failure: Exception | None = None
        self._health_stop = threading.Event()
        self._health_thread: threading.Thread | None = None
        self._health_error: BaseException | None = None
        self._health_sequence = 0
        self._cleanup_reporter = reporter
        self.shutdown_observed = False
        self._shutdown_frame: bytes | None = None
        self._progress = progress
        self._timeout_s = timeout_s

    def _send(self, data: bytes, tag: int) -> None:
        if self._progress is not None:
            self._progress.reply_to_parent(tag, data, self._timeout_s)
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
        try:
            while not self._health_stop.wait(self._heartbeat_interval_s):
                self._health_sequence += 1
                frame = encode_frame(
                    FrameHeader(
                        FrameType.HEALTH,
                        self._session_id,
                        self._spec.route_id,
                        self._health_sequence,
                    ),
                    b"",
                )
                self._send(frame, HEALTH_TAG)
        except BaseException as exc:  # noqa: BLE001
            self._health_error = exc

    def send_frame(self, header: FrameHeader, payload: bytes = b"") -> None:
        if header.session_id != self._session_id or header.worker_id != self._spec.route_id:
            raise RuntimeError("executor outbound SLR3 frame identity mismatch")
        if header.frame_type in (FrameType.COMPLETION, FrameType.CONTROL_REPLY, FrameType.TASK_PROGRESS):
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

    def _poll_parent_frame(self, *, wait: bool) -> Frame | None:
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        if self._progress is not None:
            try:
                requests = self._progress.parent_requests
                received = requests.get(timeout=self._heartbeat_interval_s) if wait else requests.get_nowait()
            except queue.Empty:
                return None
        else:
            if not self._mpi_mu.acquire(blocking=wait):
                return None
            try:
                received = _receive_frame(self._MPI, self._world, self._spec.parent_rank)
            finally:
                self._mpi_mu.release()
        if received is None:
            return None
        status, frame = received
        tag = int(status.Get_tag())
        decoded = decode_frame(frame)
        expected_tag = LIFECYCLE_TAG if decoded.header.frame_type == FrameType.SHUTDOWN else COMMAND_REQUEST_TAG
        if tag != expected_tag:
            raise RuntimeError("controller MPI tag does not match SLR3 request type")
        if decoded.header.session_id != self._session_id or decoded.header.worker_id != self._spec.route_id:
            raise RuntimeError("controller SLR3 frame identity mismatch")
        if decoded.header.frame_type in (FrameType.TASK, FrameType.TASK_STAGE, FrameType.CONTROL):
            if decoded.header.sequence <= self._last_new_sequence:
                raise RuntimeError("controller reused an MPI command sequence")
            self._last_new_sequence = decoded.header.sequence
        if decoded.header.frame_type == FrameType.SHUTDOWN:
            self.shutdown_observed = True
            self._shutdown_frame = frame
            if self._cleanup_reporter is not None:
                self._cleanup_reporter.begin(command="observed")
        return decoded

    def receive_frame(self) -> Frame:
        if self._observation_failure is not None:
            raise self._observation_failure
        if self._deferred_frames:
            frame = self._deferred_frames.popleft()
            self._deferred_bytes -= FRAME_HEADER_BYTES + len(frame.payload)
            return frame
        while True:
            frame = self._poll_parent_frame(wait=True)
            if frame is not None:
                return frame

    def wait_for_chip_observation(
        self, native_wait: Callable[[], bool], cancel: Callable[[int], bool], cancel_all: Callable[[], None]
    ) -> tuple[bool, Exception | None] | None:
        """Yield to an already queued command, or wait on the owner while receiving cancellation."""
        try:
            if self.has_command():
                return None
        except Exception as error:
            self._observation_failure = error
            cancel_all()
            return native_wait(), error
        stop = threading.Event()
        deadline = time.monotonic() + self._timeout_s

        def receive_cancellation() -> None:
            try:
                while not stop.is_set():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("MPI chip observation exceeded its session deadline")
                    frame = self._poll_parent_frame(wait=False)
                    if frame is None:
                        stop.wait(0.001)
                        continue
                    header = frame.header
                    if header.frame_type == FrameType.TASK_CANCEL and cancel(header.sequence):
                        continue
                    size = FRAME_HEADER_BYTES + len(frame.payload)
                    if self._deferred_bytes + size > self._max_pending_frame_bytes:
                        raise BufferError("MPI chip observation exhausted the pending frame budget")
                    self._deferred_frames.append(frame)
                    self._deferred_bytes += size
                    if header.frame_type == FrameType.SHUTDOWN:
                        cancel_all()
            except Exception as error:
                self._observation_failure = error
                cancel_all()

        receiver = threading.Thread(target=receive_cancellation, name="simpler-mpi-chip-observe")
        receiver.start()
        try:
            result = native_wait()
        finally:
            stop.set()
            receiver.join()
        return result, self._observation_failure

    def has_command(self) -> bool:
        if self._observation_failure is not None:
            raise self._observation_failure
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        if self._deferred_frames:
            return True
        if self._progress is not None:
            return not self._progress.parent_requests.empty()
        with self._mpi_mu:
            return bool(self._world.Iprobe(source=self._spec.parent_rank, tag=self._MPI.ANY_TAG))

    def close(self) -> None:
        self._health_stop.set()
        if self._health_thread is not None:
            self._health_thread.join(self._heartbeat_interval_s + 1.0)
            if self._health_thread.is_alive():
                raise RuntimeError("executor heartbeat thread did not stop")
        if self._health_error is not None:
            raise RuntimeError("executor heartbeat failed") from self._health_error
        if self._shutdown_frame is not None:
            self._send(self._shutdown_frame, LIFECYCLE_TAG)
            self._shutdown_frame = None


def _load_controller(target: str) -> Callable[..., Any]:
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
        raise TypeError("controller target must resolve to a callable")
    return callback


def _run_controller(  # noqa: PLR0913 -- rank identity, startup state and application argv come from the manifest
    MPI,
    world,
    topology: MpiDirectTopology,
    session_id: int,
    target: str,
    reporter: _RankCleanupReporter | None = None,
    startup_record: dict | None = None,
    *,
    prepared_worker=None,
    progress: _ControllerProgress | None = None,
    controller_entry: str = "context",
    app_args: tuple[str, ...] = (),
) -> int:
    context = MpiDirectControllerContext(
        MPI, world, topology, session_id, reporter, startup_record, prepared_worker=prepared_worker, progress=progress
    )
    exit_code = 0
    try:
        if controller_entry == "app":
            if prepared_worker is None:
                worker = context.create_worker(
                    platform=topology.controller_platform,
                    runtime=topology.controller_runtime,
                    comm_profile=topology.controller_comm_profile,
                    startup_timeout_s=topology.startup_timeout_s,
                    remote_session_timeout_s=topology.session_timeout_s,
                )
                worker.init()
            else:
                worker = prepared_worker
            standalone = topology.controller_level == 2
            scope = (
                worker._as_application_root(standalone_workers=context._workers)
                if standalone
                else worker._as_application_root()
            )  # noqa: SLF001
            with scope:
                previous_argv = sys.argv
                previous_path = sys.path[:]
                try:
                    sys.argv = [target, *app_args]
                    if Path(target).is_file():
                        sys.path.insert(0, str(Path(target).resolve().parent))
                    try:
                        result = _load_controller(target)()
                    except SystemExit as exc:
                        result = exc.code
                    if isinstance(result, int):
                        exit_code = result
                    elif result is not None:
                        print(result, file=sys.stderr)
                        exit_code = 1
                finally:
                    sys.path[:] = previous_path
                    sys.argv = previous_argv
        else:
            _load_controller(target)(context)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        with contextlib.suppress(BaseException):
            context.close()
        raise
    else:
        context.close()
    return exit_code


def _executor_manifest(topology: MpiDirectTopology, spec: MpiDirectExecutorSpec, session_id: int) -> dict:
    manifest = {
        **spec.to_dict(),
        "mpi_topology": topology,
        "remote_worker_level": spec.level,
        "session_id": session_id,
        "transport": spec.comm_profile,
        "cluster_id": f"mpi-direct-{session_id:016x}",
        "session_timeout_s": topology.session_timeout_s,
        "heartbeat_interval_s": topology.heartbeat_interval_s,
        "parent_shares_host": topology.deployment_host(spec.parent_rank) == topology.deployment_host(spec.rank),
        "node_rank": spec.worker_id,
        "node_count": len(topology.children_of(spec.parent_rank)),
        "parent_owner_instance_id": topology.endpoint_owners[spec.parent_rank][0] if topology.endpoint_owners else None,
    }
    if spec.role == "SUB":
        manifest["worker_id"] = spec.route_id
    elif spec.level == 3:
        manifest["device_ids"], manifest["global_device_ranks"] = topology.chip_inventory(spec.rank)
    else:
        manifest["parent_worker_id"] = (
            topology.executor_for_rank(spec.parent_rank).worker_id if spec.parent_rank else None
        )
    return manifest


def _run_executor(
    MPI,
    world,
    topology: MpiDirectTopology,
    session_id: int,
    spec,
    worker,
    reporter: _RankCleanupReporter | None = None,
    *,
    startup_state=None,
    progress: _ControllerProgress | None = None,
) -> int:
    from .remote_l3_session import _run_command_loop  # noqa: PLC0415

    channel = _ExecutorFrameChannel(
        MPI,
        world,
        spec,
        session_id,
        topology.heartbeat_interval_s,
        reporter,
        progress=progress,
        timeout_s=topology.session_timeout_s,
        max_pending_frame_bytes=topology.max_pending_frame_bytes,
    )
    manifest = _executor_manifest(topology, spec, session_id)
    dispatch_registry, inner_handles, hook_state = startup_state or ({}, {}, None)
    cleanup_errors: list[BaseException] = []
    fatal_error: BaseException | None = None
    try:
        kwargs: _CommandLoopOptions = {"cleanup_errors": cleanup_errors}
        if hook_state is not None:
            kwargs["task_completed"] = getattr(hook_state, "task_completed", None)
        if spec.role == "SUB":
            worker.serve(channel, manifest)
        else:
            _run_command_loop(channel, manifest, worker, inner_handles, dispatch_registry, **kwargs)
    except BaseException as exc:  # noqa: BLE001
        fatal_error = exc
    failures = [cleanup_failure("command-loop buffer release", exc) for exc in cleanup_errors]
    if fatal_error is None:
        fatal_error = next((exc for exc in cleanup_errors if not isinstance(exc, Exception)), None)
    try:
        _close_executor_resources(worker, hook_state)
    except BaseException as exc:  # noqa: BLE001
        failures.append(cleanup_failure(f"{spec.report_role} Worker.close", exc))
        if isinstance(exc, _UnconfirmedExecutorDrain) or (fatal_error is None and not isinstance(exc, Exception)):
            fatal_error = exc
    try:
        channel.close()
    except BaseException as exc:  # noqa: BLE001
        failures.append(cleanup_failure("MPI channel close", exc))
        if fatal_error is None:
            fatal_error = exc
    if progress is not None:
        try:
            if not progress._hub.all_routes_shutdown:
                raise RuntimeError("MPI child routes did not reach shutdown")
            progress.stop(topology.session_timeout_s)
            progress._hub.close()
        except BaseException as exc:  # noqa: BLE001
            failures.append(cleanup_failure("MPI child routes close", exc))
            fatal_error = fatal_error or exc
    if reporter is not None:
        reporter.finish(failures, chip_teardown=worker._rank_teardown if spec.level == 2 else None)
    if isinstance(fatal_error, _UnconfirmedExecutorDrain):
        print(str(fatal_error), file=sys.stderr, flush=True)
        os._exit(124)
    if fatal_error is not None:
        raise fatal_error
    return 1 if failures else 0


def _close_executor_resources(worker, hook_state):
    error = None
    try:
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
            rank=spec.worker_id,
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
    worker.init(_startup_deadline=deadline)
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

    rank = spec.rank if spec else 0
    owner_config: dict[str, bytes | bool] = {"_mpi_job_rank": True}
    if topology.endpoint_owners:
        owner_config["_mpi_rank_owner"] = topology.endpoint_owners[rank][0]
    admission = topology.controller_admission
    sdma = topology.controller_enable_sdma
    collection = topology.controller_collect_across_runs
    if spec is not None and spec.level == 3:
        collection = spec.collect_across_runs
        admission = spec.admission
        sdma = spec.enable_sdma
    elif spec is not None and spec.parent_rank != 0:
        parent = topology.executor_for_rank(spec.parent_rank)
        collection, admission, sdma = parent.collect_across_runs, parent.admission, parent.enable_sdma
    if spec is None:
        if topology.controller_level == 2:
            return Worker(
                level=2,
                enable_sdma=topology.controller_enable_sdma,
                collect_across_runs=collection,
                **owner_config,
                device_id=topology.controller_device_id,
                platform=topology.controller_platform,
                runtime=topology.controller_runtime,
            )
        return Worker(
            level=3,
            **admission.worker_options(),
            enable_sdma=topology.controller_enable_sdma,
            collect_across_runs=collection,
            **owner_config,
            num_sub_workers=len(topology.subworkers_of(0)),
            platform=topology.controller_platform,
            runtime=topology.controller_runtime,
            device_ids=(),
            comm_profile=topology.controller_comm_profile,
            startup_timeout_s=topology.startup_timeout_s,
        )
    device_config = (
        {
            "device_id": spec.device_ids[0],
            "_mpi_parent_admission": admission,
            "_mpi_auto_admission": (
                spec.parent_rank == 0
                and topology.controller_level == 3
                and not spec.platform.endswith("sim")
                and not admission.worker_options()
            ),
        }
        if spec.level == 2
        else {
            **admission.worker_options(),
            "device_ids": (),
            "num_sub_workers": len(topology.subworkers_of(rank)),
        }
    )
    return Worker(
        level=spec.level,
        **owner_config,
        collect_across_runs=collection,
        enable_sdma=sdma or spec.enable_sdma,
        platform=spec.platform,
        runtime=spec.runtime,
        comm_profile=spec.comm_profile,
        startup_timeout_s=topology.startup_timeout_s,
        **device_config,
    )


def run_runtime(  # noqa: PLR0912, PLR0915 -- rank startup and cleanup share the rank-local resource owner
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
    controller_entry = data.get("controller_entry", "context")
    if controller_entry not in ("app", "context"):
        raise ValueError("controller_entry must be app or context")
    startup_token = os.environ.get(MPI_DIRECT_STARTUP_TOKEN_ENV)
    if not (startup_host and startup_port and startup_token):
        raise ValueError(f"startup gate requires host, port, and {MPI_DIRECT_STARTUP_TOKEN_ENV} environment variable")
    rank = _launcher_rank()
    if rank < 0 or rank >= topology.world_size:
        raise ValueError("launcher rank is outside the topology world")
    deadline = time.monotonic() + topology.startup_timeout_s
    worker = None
    startup_record = {}
    startup_state = None
    hook_state = [None]
    startup_error: BaseException | None = None
    spec = topology.executor_for_rank(rank) if rank else None
    bind_mpi_children = topology.controller_level == 3 if spec is None else bool(topology.routes_of(rank))
    MPI = world = progress = None
    gate_started = cleanup_started = False
    report_settings = data.get("cleanup_report")
    if report_settings is not None:
        from .task_interface import _bind_mpi_host_log_directory  # noqa: PLC0415

        host = topology.deployment_host(rank)
        leader = next(index for index in range(topology.world_size) if topology.deployment_host(index) == host)
        _bind_mpi_host_log_directory(
            data.get("host_log_directories", {}).get(host), report_settings["job_id"], leader, rank
        )
    reporter = (
        _RankCleanupReporter(
            startup_host,
            int(report_settings["port"]),
            startup_token,
            MpiDirectCleanupReport(
                str(report_settings["job_id"]),
                session_id,
                rank,
                None if spec is None else spec.worker_id,
                f"L{topology.controller_level}" if spec is None else spec.report_role,
            ),
        )
        if report_settings is not None
        else None
    )

    def cleanup_startup() -> bool:
        if worker is not None:
            _close_executor_resources(worker, hook_state[0])
        return True

    def report_startup_cleanup(action):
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
            if reporter is not None:
                reporter.finish(failures, chip_teardown=getattr(worker, "_rank_teardown", None))
        return not failures

    def gate(error=None, *, cleanup=cleanup_startup):
        nonlocal gate_started
        gate_started = True
        _pre_mpi_gate(
            startup_host,
            startup_port,
            startup_token,
            rank,
            topology.startup_timeout_s,
            error,
            deadline=deadline + topology.session_timeout_s,
            cleanup=lambda: report_startup_cleanup(cleanup),
        )

    def bind_child_ranks(candidate):
        hub = _make_hub(topology, rank, session_id)

        def rollback_prepared_rank() -> bool:
            candidate._cleanup_partial_init()  # noqa: SLF001 -- init owner is handling a failed startup gate
            if candidate._has_live_resources():
                return False
            if hook_state[0] is not None:
                hook_state[0].close()
                hook_state[0] = None
            return True

        def start_progress():
            nonlocal MPI, world, progress
            gate(cleanup=rollback_prepared_rank)
            MPI = _import_mpi()
            world = _init_mpi(MPI, rank, topology.world_size)
            progress = _ControllerProgress(
                MPI,
                world,
                hub,
                topology.effective_health_timeout_s,
                parent_rank=spec.parent_rank if spec is not None else None,
            )
            if rank == topology.controller_rank:
                progress.enable_root_idle_wait(topology)
            progress.start()

        candidate._global_cluster_id = f"mpi-direct-{session_id:016x}"  # noqa: SLF001
        candidate._configure_mpi_direct(  # noqa: SLF001
            topology,
            session_id,
            hub,
            parent_rank=rank,
            start_progress=start_progress,
        )

    try:
        if data.get("bootstrap"):
            startup_record, deadline = _receive_rank_startup(startup_host, startup_port, startup_token, rank, deadline)
        _assert_native_wire_constants()
        if rank == 0:
            from .startup_preparation import _install_node_artifacts  # noqa: PLC0415

            _install_node_artifacts(startup_record.get("startup_artifacts", []))
            if topology.controller_level <= 3:
                from .remote_l3_session import _install_manifest_inner_registry  # noqa: PLC0415

                worker = _create_rank_worker(topology, None)
                if bind_mpi_children:
                    bind_child_ranks(worker)
                _install_manifest_inner_registry(
                    {
                        **startup_record,
                        "platform": topology.controller_platform,
                        "runtime": topology.controller_runtime,
                    },
                    worker,
                )
                # Standalone applications can borrow an existing framework device context.
                # The rank binds its default chip only when the application requests it.
                if topology.controller_level != 2 or controller_entry != "app":
                    worker.init(_startup_deadline=deadline)
        elif spec is not None and spec.role == "SUB":
            from .mpi_sub_executor import MpiSubExecutor  # noqa: PLC0415

            worker = MpiSubExecutor()
        else:
            assert spec is not None
            worker = _create_rank_worker(topology, spec)
            if bind_mpi_children:
                bind_child_ranks(worker)
            if data.get("bootstrap"):
                startup_state = _prepare_executor(worker, spec, startup_record, deadline, hook_state)
            else:
                worker.init(_startup_deadline=deadline)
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
            world = _init_mpi(MPI, rank, topology.world_size)
        if rank == 0:
            return _run_controller(
                MPI,
                world,
                topology,
                session_id,
                controller,
                reporter,
                startup_record,
                prepared_worker=worker,
                progress=progress,
                controller_entry=controller_entry,
                app_args=tuple(data.get("app_args", ())),
            )
        else:
            assert worker is not None and spec is not None
            options = {"progress": progress} if progress is not None else {}
            return _run_executor(
                MPI,
                world,
                topology,
                session_id,
                spec,
                worker,
                reporter,
                startup_state=startup_state,
                **options,
            )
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
        with contextlib.suppress(BaseException):
            if progress is None:
                (world if world is not None else MPI.COMM_WORLD).Abort(1)
            else:
                progress._hub.fail("MPI Worker failed after initialization")
                progress.stop(topology.session_timeout_s)
                assert world is not None
                world.Abort(1)
        raise
    finally:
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
