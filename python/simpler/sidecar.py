# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-slot Host–A5 sidecar bound to one L2 Worker invocation."""

from __future__ import annotations

import math
import os
import threading
import time
from typing import TYPE_CHECKING

from _task_interface import SidecarResult, SidecarTicket, _SidecarHost

from .task_interface import DataType, TaskArgs, TensorArgType, TensorTransfer

if TYPE_CHECKING:
    from .worker import Worker

__all__ = ["Sidecar", "SidecarResult", "SidecarTicket", "sidecar_open"]

_DEFAULT_JOIN_TIMEOUT = 5.0


def sidecar_open(worker: Worker, request_capacity: int, response_capacity: int) -> Sidecar:
    """Create a fresh sidecar on an initialized local A5 L2 Worker."""
    return Sidecar(worker, request_capacity, response_capacity)


class Sidecar:
    """Own the storage, one producer invocation, and its Host service thread."""

    def __init__(self, worker: Worker, request_capacity: int, response_capacity: int):
        if worker.level != 2 or worker._config.get("platform") != "a5":
            raise ValueError("sidecar_open requires a local A5 L2 Worker")
        self._worker = worker
        self._pid = os.getpid()
        self._cv = threading.Condition()
        self._close_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._service_error: BaseException | None = None
        self._runner: threading.Thread | None = None
        self._closing = False
        self._detached = False
        nbytes = _SidecarHost.storage_bytes(request_capacity, response_capacity)
        self._buffer = worker._create_sidecar_buffer(nbytes)
        try:
            self._view = self._buffer.host_view()
            try:
                self._native = _SidecarHost(self._buffer.base, nbytes, request_capacity, response_capacity)
            except BaseException:
                self._view.release()
                raise
        except BaseException:
            worker._release_sidecar_buffer(self._buffer)
            raise

    @property
    def epoch(self) -> int:
        return self._native.epoch

    def _check_process(self):
        if self._pid != os.getpid():
            raise RuntimeError("sidecar belongs to a different process")

    def _check_service(self):
        self._check_process()
        if threading.current_thread() is not self._thread:
            raise RuntimeError("this operation belongs to the sidecar service thread")

    def sidecar_take(self, timeout_ns: int = 0):
        """Return a result and, on READY, a (ticket, opcode, bytes) tuple."""
        self._check_service()
        return self._native.sidecar_take(timeout_ns)

    def sidecar_reply(self, ticket: SidecarTicket, status: int, payload: bytes = b"") -> SidecarResult:
        self._check_service()
        return self._native.sidecar_reply(ticket, status, payload)

    def sidecar_consumed(self, ticket: SidecarTicket) -> bool:
        self._check_process()
        return self._native.sidecar_consumed(ticket)

    def sidecar_cancel(self) -> None:
        self._check_process()
        with self._cv:
            self._closing = True
            self._native.sidecar_cancel()

    def _serve(self, service):
        with self._cv:
            if self._closing:
                return
        try:
            service(self)
        except BaseException as error:
            self._service_error = error
        finally:
            self.sidecar_cancel()

    def run(self, callable_handle, service, *, prepare=None, config=None) -> None:
        """Start the service and submit one invocation with the ring as tensor 0.

        The optional prepare callback appends the remaining arguments to TaskArgs.
        The service receives this Sidecar and exits on CANCELLED.
        """
        self._check_process()
        with self._cv:
            if self._closing or self._runner is not None or self._thread is not None:
                raise RuntimeError("sidecar accepts one invocation per epoch")
            self._runner = threading.current_thread()
        try:
            args = TaskArgs()
            tensor = self._buffer.tensor((self._buffer.nbytes,), DataType.UINT8)
            args.add_tensor(tensor, TensorArgType.INOUT, transfer=TensorTransfer.MAP)
            if prepare is not None:
                prepare(args)
            with self._cv:
                if self._closing:
                    raise RuntimeError("sidecar cancelled before launch")
                thread = threading.Thread(target=self._serve, args=(service,), name="sidecar-service", daemon=True)
                self._thread = thread
                thread.start()
            self._worker.submit(callable_handle, args, config).wait()
        finally:
            with self._cv:
                self.sidecar_cancel()
                self._runner = None
                self._cv.notify_all()
        self._join_service(_DEFAULT_JOIN_TIMEOUT)
        self._raise_service_error()

    def _join_service(self, timeout: float) -> None:
        thread = self._thread
        if thread is not None and thread.ident is not None:
            thread.join(max(0.0, timeout))
            if thread.is_alive():
                raise TimeoutError("sidecar service has not stopped")

    def _raise_service_error(self) -> None:
        with self._cv:
            error, self._service_error = self._service_error, None
        if error is not None:
            raise error

    def sidecar_close(self, timeout: float = _DEFAULT_JOIN_TIMEOUT) -> None:
        """Cancel, wait for the invocation and service, then release the storage.

        A timeout retains the storage and permits a later close to retry.
        """
        self._check_process()
        if not math.isfinite(timeout) or not 0 <= timeout <= threading.TIMEOUT_MAX:
            raise ValueError("sidecar close timeout must be finite and nonnegative")
        if self._thread is threading.current_thread() or self._runner is threading.current_thread():
            raise RuntimeError("use sidecar_cancel from a sidecar callback")
        deadline = time.monotonic() + timeout
        if not self._close_lock.acquire(timeout=timeout):
            raise TimeoutError("another sidecar close is still running")
        try:
            self.sidecar_cancel()
            with self._cv:
                if not self._cv.wait_for(lambda: self._runner is None, timeout=max(0.0, deadline - time.monotonic())):
                    raise TimeoutError("sidecar producer has not retired")
            self._join_service(deadline - time.monotonic())
            if not self._detached:
                self._native.sidecar_close()
                self._view.release()
                self._detached = True
            if not self._buffer.closed:
                self._worker._release_sidecar_buffer(self._buffer)
            self._raise_service_error()
        finally:
            self._close_lock.release()

    def __enter__(self) -> Sidecar:
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.sidecar_close()
        except BaseException as cleanup_error:
            if exc is not None:
                raise exc.with_traceback(traceback) from cleanup_error
            raise
