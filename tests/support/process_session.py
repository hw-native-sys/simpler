# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Linux process-session cleanup for isolated scene tests."""

import contextlib
import ctypes
import os
import selectors
import signal
import socket
import threading
import time
from pathlib import Path


@contextlib.contextmanager
def session_cancellation():
    """Wait for SIGTERM alongside scene I/O, deferring delivery until ownership cleanup finishes."""
    reader, writer = socket.socketpair()
    with reader, writer, selectors.DefaultSelector() as events:
        events.register(reader, selectors.EVENT_READ)
        previous = signal.getsignal(signal.SIGTERM)
        if previous in (None, signal.SIG_IGN) or threading.current_thread() is not threading.main_thread():
            yield events
            return

        def request_stop(_signum, _frame):
            # EOF remains readable even if SIGTERM arrives before the controller waits.
            writer.close()

        try:
            signal.signal(signal.SIGTERM, request_stop)
            yield events
        finally:
            signal.signal(signal.SIGTERM, previous)
            if writer.fileno() == -1:
                signal.raise_signal(signal.SIGTERM)


def _kill_pinned_process(fd):
    send_signal = getattr(signal, "pidfd_send_signal", None)
    if send_signal is not None:
        send_signal(fd, signal.SIGKILL)
        return
    # Some Python builds omit the binding even when libc provides it.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.pidfd_send_signal(fd, signal.SIGKILL, None, 0) == -1:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _stop_session_members(sid):
    members = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_bytes().rsplit(b") ", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if int(fields[3]) != sid or fields[0] in (b"Z", b"X"):
            continue
        pid = int(path.parent.name)
        members.append(pid)
        if int(fields[2]) == sid:
            continue  # The supervisor already signalled its own process group.
        # A root Worker creates its own child process groups within this session.
        # A /proc/<pid> directory fd also pins the target for pidfd_send_signal.
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                if os.getsid(pid) == sid:
                    _kill_pinned_process(fd)
            finally:
                os.close(fd)
    return members


def stop_session(sid):
    """Kill all live members while the caller still owns the unreaped session leader."""
    deadline = time.monotonic() + 5.0
    while True:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(sid, signal.SIGKILL)
        live = _stop_session_members(sid)
        if not live:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"processes still live in session {sid}: {live}")
        time.sleep(min(0.01, remaining))  # Backoff only; actual process exit is the proof.
