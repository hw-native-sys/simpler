# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind an incoming parent task to the one inner run that it submitted."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time

# Retry an interrupted fan-in snapshot once before quarantining the worker.
RUN_CANCELLATION_ATTEMPTS = 2

_current_parent: contextvars.ContextVar[tuple[object, ParentCancellation] | None] = contextvars.ContextVar(
    "simpler_parent_run", default=None
)


def bind_parent_run(worker, orch, run_id) -> ParentCancellation | None:
    parent = _current_parent.get()
    if parent is not None and parent[0] is worker:
        parent[1].bind(orch, run_id)
        return parent[1]
    return None


class ParentTaskCancelled(RuntimeError):
    def __init__(self):
        super().__init__("parent dispatch failed before task entry (peer error 108)")


class ParentCancellation:
    def __init__(self):
        self._lock = threading.Lock()
        self._requested = False
        self._binding = None
        # The nested Run publishes this before the command returns to its parent.
        self.l2_draining = False

    def request(self):
        with self._lock:
            self._requested = True
            binding = self._binding
        if binding is not None:
            orch, run_id = binding
            for attempt in range(RUN_CANCELLATION_ATTEMPTS):
                try:
                    orch._request_parent_cancel(run_id)
                    return
                except MemoryError:
                    # The native sweep retains all unreleased references for a retry.
                    with self._lock:
                        if self._binding is not binding:
                            return
                    if attempt == 0:
                        time.sleep(0.01)
                except Exception:  # noqa: BLE001 -- quarantine the run and keep the cancel lane available.
                    logging.getLogger(__name__).exception("Parent cancellation failed for run %s", run_id)
                    break
            try:
                orch._abandon_parent_cancel(run_id)
            except BaseException:  # noqa: BLE001 -- keep the cancel lane alive when quarantine itself fails.
                logging.getLogger(__name__).exception(
                    "Parent cancellation quarantine failed for run %s; run isolation is unconfirmed",
                    run_id,
                )

    def bind(self, orch, run_id):
        with self._lock:
            if self._requested:
                raise ParentTaskCancelled
            self._binding = (orch, run_id)

    @contextlib.contextmanager
    def activate(self, worker):
        """Associate graph construction with this request until the callback returns."""
        token = _current_parent.set((worker, self))
        try:
            yield
        finally:
            _current_parent.reset(token)

    def close(self):
        with self._lock:
            self._binding = None

    @contextlib.contextmanager
    def scope(self, worker):
        try:
            with self.activate(worker):
                yield
        finally:
            self.close()


class SessionCancellation:
    """One ordered command in flight. The independent cancel lane may arrive first."""

    def __init__(self):
        self._lock = threading.Lock()
        self._retired = 0
        self._pending = 0
        self._active = None

    def accept_frame(self, frame, session_id, worker_id):
        from .remote_l3_protocol import FrameType  # noqa: PLC0415

        header = frame.header
        if (
            header.frame_type != FrameType.CANCEL_TASK
            or header.session_id != session_id
            or header.worker_id != worker_id
            or header.sequence <= 0
            or frame.payload
        ):
            raise ValueError("invalid task cancellation on health lane")
        self.request(header.sequence)

    def request(self, sequence):
        with self._lock:
            if sequence <= self._retired:
                return
            active = self._active
            if active is None or sequence != active[0]:
                self._pending = max(sequence, self._pending)
                return
        active[1].request()

    @contextlib.contextmanager
    def task(self, sequence, worker, submitted: ParentCancellation | None = None):
        # An early launch already bound this request to its inner run by
        # staging token. Its ordered sequence takes over the same binding.
        cancel = submitted or ParentCancellation()
        with self._lock:
            self._active = (sequence, cancel)
            pending = self._pending == sequence
        try:
            if pending:
                if submitted is None:
                    raise ParentTaskCancelled
                cancel.request()
            with cancel.scope(worker):
                yield cancel
        finally:
            with self._lock:
                self._retired = sequence
                self._active = None
                if self._pending <= sequence:
                    self._pending = 0


class MailboxCancellation:
    """Watch each live entry through its child run's last access."""

    def __init__(self, load_requested):
        self._load_requested = load_requested
        self._cv = threading.Condition()
        self._active: dict[int, ParentCancellation] = {}
        self._closed = False
        self._watcher = threading.Thread(target=self._watch, name="simpler-parent-cancel", daemon=True)
        self._watcher.start()

    @contextlib.contextmanager
    def task(self, addr, worker):
        with self.watch(addr) as cancel, cancel.activate(worker):
            yield

    @contextlib.contextmanager
    def watch(self, addr):
        cancel = ParentCancellation()
        with self._cv:
            if self._load_requested(addr):
                raise ParentTaskCancelled
            self._active[addr] = cancel
            self._cv.notify()
        try:
            yield cancel
        finally:
            with self._cv:
                self._active.pop(addr, None)
            cancel.close()

    def _watch(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._active or self._closed)
                if self._closed:
                    return
                addr = next((key for key in self._active if self._load_requested(key)), None)
                if addr is None:
                    self._cv.wait(0.01)
                    continue
                cancel = self._active.pop(addr)
            try:
                cancel.request()
            except BaseException:  # noqa: BLE001 -- one failed delivery must not terminate this mailbox's watcher.
                logging.getLogger(__name__).exception(
                    "Mailbox cancellation delivery failed; run isolation is unconfirmed"
                )

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._watcher.join()
