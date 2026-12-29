# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded, process-reported Direct MPI close observations outside the MPI world."""

from __future__ import annotations

import contextlib
import json
import select
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from .mpi_direct_protocol import _gate_recv, _gate_send
from .mpi_direct_topology import MpiDirectTopology

CLEANUP_SCHEMA = 1
MAX_REPORT_BYTES = 32 * 1024
MAX_FAILURES = 8
MAX_FAILURE_BYTES = 512
REPORT_TIMEOUT_S = 1.0
# The supervisor can wait 5 s each after SIGTERM and SIGKILL, then publish reports.
SUPERVISOR_EXIT_GRACE_S = 12.0


def cleanup_failure(operation: str, error: BaseException) -> str:
    message = f"{operation}: {type(error).__name__}: {error}"
    return message.encode("utf-8", errors="replace")[:MAX_FAILURE_BYTES].decode("utf-8", errors="ignore")


@dataclass(frozen=True)
class MpiDirectCleanupReport:
    job_id: str
    session_id: int
    rank: int
    worker_id: int | None
    role: str
    sequence: int = 0
    command: str = "unknown"
    cleanup: str = "unknown"
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"schema": CLEANUP_SCHEMA, **asdict(self)}


def _decode_cleanup_report(payload: object) -> MpiDirectCleanupReport:
    if len(json.dumps(payload).encode("utf-8")) > MAX_REPORT_BYTES:
        raise ValueError("MPI cleanup report is too large")
    fields = set(MpiDirectCleanupReport.__dataclass_fields__) | {"schema"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError("incomplete or unsupported MPI cleanup report")
    if type(payload["schema"]) is not int or payload["schema"] != CLEANUP_SCHEMA:
        raise ValueError("unsupported MPI cleanup schema")
    for name in ("rank", "session_id", "sequence"):
        if type(payload[name]) is not int:
            raise ValueError(f"invalid MPI cleanup {name}")
    if payload["worker_id"] is not None and type(payload["worker_id"]) is not int:
        raise ValueError("invalid MPI cleanup worker_id")
    failures = payload["failures"]
    if not isinstance(failures, (list, tuple)) or len(failures) > MAX_FAILURES:
        raise ValueError("invalid MPI cleanup failures")
    if any(not isinstance(item, str) or len(item.encode("utf-8")) > MAX_FAILURE_BYTES for item in failures):
        raise ValueError("invalid MPI cleanup failure detail")
    report = MpiDirectCleanupReport(
        **{name: payload[name] for name in fields - {"schema", "failures"}}, failures=tuple(failures)
    )
    if report.command not in ("observed", "not_observed"):
        raise ValueError("invalid MPI shutdown command observation")
    if report.sequence == 1:
        if report.cleanup != "unknown" or failures:
            raise ValueError("command acknowledgement cannot assert cleanup")
    elif report.sequence == 2:
        if report.cleanup not in ("succeeded", "failed") or (report.cleanup == "failed") != bool(failures):
            raise ValueError("invalid MPI cleanup outcome")
    else:
        raise ValueError("invalid MPI cleanup sequence")
    return report


class MpiDirectCleanupLedger:
    """Missing ranks and incomplete closes retain UNKNOWN; exit is never self-reported."""

    def __init__(self, topology: MpiDirectTopology, job_id: str, session_id: int) -> None:
        self._reports = {0: MpiDirectCleanupReport(job_id, session_id, 0, None, f"L{topology.controller_level}")}
        self._reports.update(
            (spec.rank, MpiDirectCleanupReport(job_id, session_id, spec.rank, spec.public_worker_id, spec.role))
            for spec in topology.executors
        )
        self._lock = threading.Lock()

    def snapshot(self) -> dict[int, MpiDirectCleanupReport]:
        with self._lock:
            return dict(self._reports)

    def matches_rank(self, identity: object) -> bool:
        if not isinstance(identity, dict) or set(identity) != {"job_id", "session_id", "rank"}:
            return False
        rank = identity["rank"]
        with self._lock:
            report = self._reports.get(rank) if type(rank) is int else None
            return (
                report is not None
                and type(identity["session_id"]) is int
                and identity["session_id"] == report.session_id
                and identity["job_id"] == report.job_id
            )

    def accept(self, payload: object) -> bool:
        report = _decode_cleanup_report(payload)
        with self._lock:
            previous = self._reports.get(report.rank)
            if previous is None or any(
                getattr(report, key) != getattr(previous, key)
                for key in ("job_id", "session_id", "rank", "worker_id", "role")
            ):
                raise ValueError("MPI cleanup identity mismatch")
            if report == previous:
                return False
            if report.sequence <= previous.sequence or (previous.sequence and report.command != previous.command):
                raise ValueError("stale or conflicting MPI cleanup report")
            self._reports[report.rank] = report
            return True


class _CleanupReceiver:
    def __init__(self, host: str, token: str, ledger: MpiDirectCleanupLedger) -> None:
        self._token, self._ledger = token, ledger
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._listener.bind((host, 0))
            self._listener.listen()
            self._listener.settimeout(0.1)
        except BaseException:
            self._listener.close()
            raise
        self.port = int(self._listener.getsockname()[1])
        self._stop = threading.Event()
        self._failure: str | None = None
        self._failure_lock = threading.Lock()
        self._failure_pending = threading.Event()
        self._watches: dict[int, socket.socket] = {}
        self._thread = threading.Thread(target=self._run, name="simpler-mpi-cleanup", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self._stop.set()
        self._thread.join(REPORT_TIMEOUT_S + 0.5)
        self._listener.close()

    def wait_for_failure(self, timeout_s: float) -> bool:
        return self._failure_pending.wait(timeout_s)

    def request_failure(self, error: str) -> None:
        with self._failure_lock:
            if self._failure is None:
                self._failure = error
                self._failure_pending.set()

    @property
    def failure(self) -> str | None:
        return self._failure

    def _notify(self, peer: socket.socket) -> None:
        with peer, contextlib.suppress(OSError):
            peer.settimeout(REPORT_TIMEOUT_S)
            _gate_send(peer, {"failure": self._failure})

    def _handle_message(self, peer: socket.socket, deadline: float) -> bool:
        message = _gate_recv(peer, deadline)
        if message.get("token") != self._token:
            return False
        peer.settimeout(max(0.001, deadline - time.monotonic()))
        if "report" in message:
            self._ledger.accept(message["report"])
            _gate_send(peer, {"accepted": True})
            return False
        identity = message.get("identity")
        if not isinstance(identity, dict) or not self._ledger.matches_rank(identity):
            return False
        if "watch" in message and message["watch"] is True:
            rank = identity["rank"]
            if rank in self._watches:
                return False
            _gate_send(peer, {"accepted": True})
            if self._failure is not None:
                self._notify(peer)
                return False
            self._watches[rank] = peer
            return True
        error = message.get("failure")
        if isinstance(error, str) and 0 < len(error.encode("utf-8")) <= MAX_FAILURE_BYTES:
            self.request_failure(error)
            _gate_send(peer, {"accepted": True})
        return False

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self._failure is not None and self._watches:
                    watches, self._watches = self._watches, {}
                    for peer in watches.values():
                        self._notify(peer)
                try:
                    peer, _address = self._listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop.is_set() or self._listener.fileno() == -1:
                        return
                    self._stop.wait(0.01)
                    continue
                retained = False
                try:
                    retained = self._handle_message(peer, time.monotonic() + REPORT_TIMEOUT_S)
                except (OSError, ValueError, TypeError, KeyError, RecursionError):
                    pass
                finally:
                    if not retained:
                        peer.close()
        finally:
            for peer in self._watches.values():
                peer.close()


class _RankCleanupReporter:
    def __init__(self, host: str, port: int, token: str, identity: MpiDirectCleanupReport) -> None:
        self._port, self._token = port, token
        # Name resolution belongs to startup, outside the close-path socket deadline.
        try:
            self._address: str | None = socket.gethostbyname(host)
        except OSError:
            self._address = None
        self._identity = identity
        self._command = "not_observed"

    def _send(self, report: MpiDirectCleanupReport) -> bool:
        return self._request({"report": report.to_dict()})

    def _connect(self, peer: socket.socket, message: dict[str, object], *, deadline: float | None = None) -> bool:
        if self._address is None:
            return False
        now = time.monotonic()
        report_deadline = now + REPORT_TIMEOUT_S
        deadline = report_deadline if deadline is None else min(deadline, report_deadline)
        if deadline <= now:
            raise TimeoutError("MPI cleanup channel connection deadline exceeded")
        peer.settimeout(deadline - now)
        peer.connect((self._address, self._port))
        peer.settimeout(max(0.001, deadline - time.monotonic()))
        _gate_send(peer, {"token": self._token, **message})
        return _gate_recv(peer, deadline).get("accepted") is True

    def _request(self, message: dict[str, object]) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as peer:
                return self._connect(peer, message)
        except (OSError, ValueError, ConnectionError):
            return False

    def begin(self, *, command: str) -> None:
        self._command = command
        self._send(replace(self._identity, sequence=1, command=command))

    def finish(self, failures: list[str]) -> None:
        self._send(
            replace(
                self._identity,
                sequence=2,
                command=self._command,
                cleanup="failed" if failures else "succeeded",
                failures=tuple(failures[:MAX_FAILURES]),
            )
        )


class _RankFailureDrain:
    """Receive a job failure independently of MPI, including while the rank is blocked."""

    def __init__(self, reporter: _RankCleanupReporter) -> None:
        self._reporter = reporter
        identity = reporter._identity  # noqa: SLF001 -- same authenticated cleanup channel
        self._identity = {"job_id": identity.job_id, "session_id": identity.session_id, "rank": identity.rank}
        self._peer: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.requested = threading.Event()
        # A failed rank exits without MPI_Finalize. MPI may still access a posted frame until process exit.
        self.interrupted_transfer: tuple[object, object] | None = None
        self._on_failure: Callable[[], None] | None = None
        self._transport_error: Callable[[], str] | None = None

    def notify_progress_on_failure(self, callback: Callable[[], None]) -> None:
        self._on_failure = callback
        if self.requested.is_set():
            callback()

    def _signal_failure(self) -> None:
        self.requested.set()
        if self._on_failure is not None:
            self._on_failure()

    def start(self, *, transport_error: Callable[[], str] | None = None, watch_deadline: float | None = None) -> None:
        peer = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if watch_deadline is not None:
            try:
                if not self._subscribe(peer, deadline=watch_deadline):
                    raise ValueError("supervisor rejected the watch")
            except (OSError, ValueError) as exc:
                peer.close()
                raise RuntimeError(f"MPI Worker could not subscribe to supervisor failures: {exc}") from exc
        self._peer = peer
        self._transport_error = transport_error
        try:
            thread = threading.Thread(
                target=self._watch, args=(watch_deadline is not None,), name="simpler-mpi-failure", daemon=True
            )
            thread.start()
        except BaseException:
            self._peer = None
            peer.close()
            raise
        self._thread = thread

    def _subscribe(self, peer: socket.socket, *, deadline: float | None = None) -> bool:
        return self._reporter._connect(  # noqa: SLF001 -- same authenticated cleanup channel
            peer, {"identity": self._identity, "watch": True}, deadline=deadline
        )

    def _watch(self, subscribed: bool) -> None:
        peer = self._peer
        assert peer is not None
        try:
            if subscribed or self._subscribe(peer):
                poll_interval = 0.1 if self._transport_error is not None else None
                while not self.requested.is_set():
                    if select.select([peer], [], [], poll_interval)[0]:
                        message = _gate_recv(peer, time.monotonic() + REPORT_TIMEOUT_S)
                        if isinstance(message.get("failure"), str):
                            self._signal_failure()
                        return
                    # Keep supervisor I/O off the C++ scheduler thread.
                    if self._transport_error is not None and (reason := self._transport_error()):
                        self.request(RuntimeError(reason), operation="L4 root transport")
        except (OSError, ValueError):
            pass

    def request(self, error: BaseException, *, operation: str = "L2 command loop") -> None:
        if self._reporter._request(  # noqa: SLF001 -- same authenticated cleanup channel
            {"identity": self._identity, "failure": cleanup_failure(operation, error)}
        ):
            self._signal_failure()

    def close(self) -> None:
        if self._peer is None:
            return
        with contextlib.suppress(OSError):
            self._peer.shutdown(socket.SHUT_RDWR)
        self._peer.close()
        if self._thread is not None:
            self._thread.join(REPORT_TIMEOUT_S)


def _print_cleanup_reports(ledger: MpiDirectCleanupLedger) -> None:
    # Launcher status and each rank's process exit are separate external observations.
    for report in ledger.snapshot().values():
        with contextlib.suppress(OSError, ValueError):
            print(json.dumps({"mpi_direct_cleanup": report.to_dict(), "process_exit": "unknown"}), flush=True)
