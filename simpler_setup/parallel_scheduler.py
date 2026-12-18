# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-aware subprocess scheduler for parallel L3 test dispatch.

Given a list of jobs, each declaring how many devices it needs, this module
runs them as isolated subprocesses in parallel up to the device pool's
capacity. Used by the pytest test dispatcher (conftest.py) and the standalone
runner (scene_test.run_module) to parallelize Level-3 test cases.

Concurrency is bounded by the caller's device pool and ``max_parallel``.

Static safety: a job that cannot fit the full pool fails the whole batch
up front (otherwise it would deadlock on the wait queue).

Fail-fast: when ``fail_fast=True`` and any job fails, cancel the pending
queue, SIGTERM running children, and return promptly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    """A single scheduled subprocess.

    ``build_cmd`` receives the list of device ids allocated to this job and
    must return the argv. We build the command lazily so the caller can
    substitute the allocated ``--device <range>`` at launch time.
    """

    label: str  # Human label for logs
    device_count: int  # Devices required
    build_cmd: Callable[[list[int]], list[str]]  # Given allocated ids → argv
    cwd: str | None = None
    env: dict | None = None
    nodeid: str | None = None  # pytest nodeid, when the caller has one
    isolated_process_group: bool = False
    output_path: str | None = None  # Optional live stdout/stderr log, independent of completion callbacks.
    aligned_devices: bool = False  # Require one aligned block of device_count consecutive IDs.

    def validate_pool(self, device_ids: list[int]) -> None:
        if self.device_count <= 0:
            raise ValueError(f"job {self.label!r} needs a positive device_count")
        if self.device_count > len(device_ids):
            raise ValueError(
                f"job {self.label!r} needs {self.device_count} devices but pool has "
                f"{len(device_ids)}; widen --device range or shrink the case's device_count"
            )
        if self.aligned_devices and not _aligned_block(device_ids, self.device_count):
            raise ValueError(
                f"job {self.label!r} needs an aligned block of {self.device_count} devices in {device_ids}"
            )


@dataclass
class JobResult:
    label: str
    returncode: int
    device_ids: list[int]
    output: str = ""  # Captured combined stdout+stderr
    duration_s: float = 0.0
    nodeid: str | None = None


@dataclass
class _RunningJob:
    """Per-subprocess book-keeping held while the job is in flight."""

    job: Job
    device_ids: list[int]
    start_time: float
    output_lines: list[str]
    pump_thread: threading.Thread | None = None
    output_offset: int = 0
    output_error: Exception | None = None

    def join_output(self) -> None:
        if self.pump_thread is not None:
            self.pump_thread.join(timeout=2.0)

    def echo_output(self, enabled: bool) -> None:
        if self.output_error is not None:
            raise OSError(
                f"Cannot write subprocess log {self.job.output_path}: {self.output_error}"
            ) from self.output_error
        if enabled and self.output_offset < len(self.output_lines):
            end = len(self.output_lines)
            print("".join(self.output_lines[self.output_offset : end]), end="", flush=True)
            self.output_offset = end

    def pump_output(self, p: subprocess.Popen) -> None:
        """Drain ``p.stdout`` into the capture buffer and optional live log.

        Without a continuous reader the child would block once the OS pipe
        buffer fills up (~64 KB on Linux / macOS) — typical for a verbose
        pytest run. Runs on its own daemon thread per job so the pump
        cannot contend with the scheduler loop's ``poll`` cadence.
        """
        assert p.stdout is not None
        output_file = None
        try:
            if self.job.output_path is not None:
                try:
                    output_file = open(self.job.output_path, "w", encoding="utf-8")
                except OSError as error:
                    self.output_error = error
            for line in iter(p.stdout.readline, ""):
                if output_file is not None and self.output_error is None:
                    try:
                        output_file.write(line)
                        output_file.flush()
                    except (OSError, UnicodeError) as error:
                        self.output_error = error
                self.output_lines.append(line)
        finally:
            p.stdout.close()
            if output_file is not None:
                try:
                    output_file.close()
                except OSError as error:
                    self.output_error = error


@dataclass
class _RunState:
    free_devices: list[int]
    running: dict[subprocess.Popen, _RunningJob] = field(default_factory=dict)
    results: list[JobResult] = field(default_factory=list)
    failed: bool = False
    cancelled: bool = False

    def echo_output(self, enabled: bool) -> None:
        for running in self.running.values():
            running.echo_output(enabled)


# Module-global handle to the active _RunState while run_jobs is in flight.
# Read by conftest's session-timeout SIGALRM handler so it can SIGUSR1 every
# stuck child and dump their captured buffers before tearing the parent down.
# At most one run_jobs is active at a time (the dispatcher is single-threaded).
_active_state: _RunState | None = None


def _device_range_str(ids: list[int]) -> str:
    """Format a device-id list as a CLI-friendly range or comma list.

    [0,1,2,3] -> "0-3"   (contiguous ascending)
    [4]       -> "4"
    [0,2,5]   -> "0,2,5" (non-contiguous)
    """
    if not ids:
        return ""
    if len(ids) == 1:
        return str(ids[0])
    s = sorted(ids)
    contiguous = all(s[i + 1] - s[i] == 1 for i in range(len(s) - 1))
    if contiguous:
        return f"{s[0]}-{s[-1]}"
    return ",".join(str(i) for i in s)


def _aligned_block(available: list[int], count: int) -> list[int]:
    # Jobs return IDs in completion order. An aligned block may span the free list.
    free = set(available)
    for start in available:
        if start % count == 0:
            block = range(start, start + count)
            if free.issuperset(block):
                return list(block)
    return []


def allocate_devices(available: list[int], count: int, *, aligned: bool = False) -> list[int]:
    """Take a full allocation or return [] without changing the pool."""
    if count <= 0 or len(available) < count:
        return []
    if not aligned:
        allocated = available[:count]
        del available[:count]
        return allocated

    block = _aligned_block(available, count)
    for device in block:
        available.remove(device)
    return block


def _release_devices(state: _RunState, ids: list[int]) -> None:
    state.free_devices.extend(ids)


def _restore_stop_handlers(handlers):
    """Restore all handlers despite Python interrupts delivered through other threads."""
    previous_mask = None
    restore_error = None
    if hasattr(signal, "pthread_sigmask"):
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set(handlers))
    try:
        remaining = dict(handlers)
        while remaining:
            try:
                for signum, handler in tuple(remaining.items()):
                    signal.signal(signum, handler)
                    remaining.pop(signum)
            except BaseException as error:
                if restore_error is None:
                    restore_error = error
    finally:
        if previous_mask is not None:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
            except BaseException as error:
                if restore_error is None:
                    restore_error = error
    return restore_error


@contextmanager
def _defer_interrupts():
    """Defer installed stop handlers until subprocess bookkeeping is consistent.

    Only Python handlers are deferred; ignored/default dispositions remain
    unchanged. Children keep the caller's signal mask. Only handler restoration
    briefly blocks signals in the controller, after subprocess bookkeeping.
    Signal handlers and the scheduler's process lifecycle run on the main thread.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    handlers = {}
    pending = {}

    def defer(signum, frame):
        pending.setdefault(signum, frame)

    try:
        for name in ("SIGINT", "SIGTERM", "SIGALRM"):
            signum = getattr(signal, name, None)
            if signum is not None:
                handler = signal.getsignal(signum)
                if callable(handler):
                    handlers[signum] = handler
                    signal.signal(signum, defer)
        yield
    finally:
        restore_error = _restore_stop_handlers(handlers)
        for signum, frame in pending.items():
            handlers[signum](signum, frame)
        if restore_error is not None:
            raise restore_error


def _signal_process_group(p: subprocess.Popen, job: Job, signum: int) -> None:
    if job.isolated_process_group and os.name == "posix":
        try:
            os.killpg(p.pid, signum)
        except ProcessLookupError:
            pass


@_defer_interrupts()
def _terminate_all(state: _RunState, timeout_s: float = 5.0) -> None:
    """SIGTERM all running children, wait briefly, then SIGKILL stragglers."""
    for p in list(state.running):
        job = state.running[p].job
        if job.isolated_process_group and os.name == "posix":
            _signal_process_group(p, job, signal.SIGTERM)
        elif p.poll() is None:
            try:
                p.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
    for p in list(state.running):
        try:
            p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
                p.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        finally:
            _signal_process_group(p, state.running[p].job, signal.SIGKILL)
    for running in state.running.values():
        running.join_output()


def run_jobs(
    jobs: list[Job],
    device_ids: list[int],
    *,
    max_parallel: int | None = None,
    fail_fast: bool = False,
    poll_interval_s: float = 0.1,
    on_job_done: Callable[[JobResult], None] | None = None,
    stream_output: bool = False,
) -> list[JobResult]:
    """Run jobs concurrently up to the device-pool capacity.

    Scheduling is FIFO. The queue waits for a running job to finish when
    the head cannot obtain its requested devices or ``max_parallel`` is reached.

    Args:
        jobs: jobs to dispatch, in preferred order.
        device_ids: full pool of available device ids. ``len(device_ids)`` is
            the device-side hard cap — a single job is still capped by its
            own ``device_count``, and the sum of running jobs' ``device_count``
            can never exceed the pool.
        max_parallel: max number of subprocesses in flight simultaneously
            (``-j`` semantics, same as ``make -j``). ``None`` means "no
            extra cap" and the only bound is the device pool. Use this to
            throttle CPU contention on sim where one subprocess can already
            fork many internal workers.
        fail_fast: on first non-zero return code, cancel remaining queue and
            terminate running children.
        poll_interval_s: how often to check for finished children.
        on_job_done: called (thread-safe w.r.t. this function — which is
            single-threaded) whenever a job completes, useful for streaming
            pytest reports or printing PASS/FAIL lines.
        stream_output: echo child output while jobs run, retaining it in results.

    Returns:
        List of JobResult in completion order. Jobs cancelled under
        ``fail_fast`` do not appear.
    """
    for job in jobs:
        job.validate_pool(device_ids)

    # Module-global is intentional: the conftest SIGALRM handler runs in a
    # signal context with no reference to this function's locals, so it has
    # to find the in-flight state through a known module attribute.
    global _active_state  # noqa: PLW0603
    state = _RunState(free_devices=list(device_ids))
    _active_state = state
    queue = list(jobs)

    def _try_launch_head() -> bool:
        """Return True only when the head job launches."""
        if not queue:
            return False
        # Respect the in-flight subprocess cap if one is set.
        if max_parallel is not None and len(state.running) >= max_parallel:
            return False
        head = queue[0]
        allocated = allocate_devices(state.free_devices, head.device_count, aligned=head.aligned_devices)
        if not allocated:
            return False
        queue.pop(0)
        cmd = head.build_cmd(allocated)
        with _defer_interrupts():
            # Capture both streams into a single pipe so the buffer we replay
            # preserves natural interleaving. Without ``text=True`` readline()
            # would return bytes and we'd have to decode ourselves.
            try:
                p = subprocess.Popen(
                    cmd,
                    cwd=head.cwd,
                    env=head.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,  # line-buffered; pump sees each line as it's written
                    start_new_session=head.isolated_process_group,
                )
            except Exception:
                _release_devices(state, allocated)
                raise
            output_lines: list[str] = []
            rj = _RunningJob(
                job=head,
                device_ids=allocated,
                start_time=time.monotonic(),
                output_lines=output_lines,
            )
            state.running[p] = rj
            pump = threading.Thread(target=rj.pump_output, args=(p,), daemon=True)
            pump.start()
            rj.pump_thread = pump
        # Emit at launch (not just at completion) so a hung child is locatable:
        # the last START without a matching PASS/FAIL line in _emit_group output
        # is the case that's stuck.
        print(
            f"[scheduler] START {head.label} pid={p.pid} devices={allocated}",
            flush=True,
        )
        return True

    def _reap_one() -> JobResult | None:
        """Poll for one finished child; return its JobResult or None."""
        for p in list(state.running):
            rc = p.poll()
            if rc is None:
                continue
            rj = state.running[p]
            _signal_process_group(p, rj.job, signal.SIGKILL)
            state.running.pop(p)
            _release_devices(state, rj.device_ids)
            # Wait for the pump to drain remaining buffer (EOF after the child
            # exits). ``join`` is essentially instant at this point.
            rj.join_output()
            rj.echo_output(stream_output)
            duration = time.monotonic() - rj.start_time
            res = JobResult(
                label=rj.job.label,
                returncode=rc,
                device_ids=rj.device_ids,
                output="".join(rj.output_lines),
                duration_s=duration,
                nodeid=rj.job.nodeid,
            )
            state.results.append(res)
            if rc != 0:
                state.failed = True
            return res
        return None

    try:
        # Fill until blocked
        while queue and _try_launch_head():
            pass

        while state.running or queue:
            state.echo_output(stream_output)
            # If cancelled, stop pulling from queue
            if state.cancelled:
                queue.clear()

            reaped = _reap_one()
            if reaped is not None:
                if on_job_done is not None:
                    on_job_done(reaped)
                if fail_fast and state.failed and not state.cancelled:
                    state.cancelled = True
                    queue.clear()
                    continue
                # Fill freed slot
                while queue and _try_launch_head():
                    pass
                continue

            # Nothing to reap; wait briefly
            try:
                # Block on the first running child up to poll_interval_s
                first = next(iter(state.running), None)
                if first is None:
                    break
                first.wait(timeout=poll_interval_s)
            except subprocess.TimeoutExpired:
                pass
    finally:
        with _defer_interrupts():
            if state.running:
                _terminate_all(state)
                # Sweep final results for the terminated ones
                for p in list(state.running):
                    rc = p.poll()
                    if rc is None:
                        rc = -signal.SIGTERM
                    rj = state.running.pop(p)
                    _release_devices(state, rj.device_ids)
                    rj.join_output()
                    duration = time.monotonic() - rj.start_time
                    state.results.append(
                        JobResult(
                            label=rj.job.label,
                            returncode=rc,
                            device_ids=rj.device_ids,
                            output="".join(rj.output_lines),
                            duration_s=duration,
                            nodeid=rj.job.nodeid,
                        )
                    )
            _active_state = None

    return state.results


# ---------------------------------------------------------------------------
# Lock used by callers that share a scheduler across threads (reserved for
# future use; the current single-threaded scheduler above does not need it).
# ---------------------------------------------------------------------------

_scheduler_lock = threading.Lock()


def default_max_parallel(platform: str, device_ids: list[int]) -> int:
    """Compute the ``-j auto`` default for this invocation.

    - Hardware (platform does not end in ``"sim"``): bound is the device count.
      Host CPU is mostly idle waiting on the NPU, so no further cap is useful.
    - Sim: bound is ``min(nproc, len(device_ids))``. Each sim subprocess
      already multiplexes many internal threads onto CPUs; running one
      subprocess per CPU is the practical ceiling.
    """
    n_dev = len(device_ids)
    if not platform.endswith("sim"):
        return max(n_dev, 1)
    try:
        cpu = os.cpu_count() or 1
    except Exception:  # noqa: BLE001
        cpu = 1
    return max(1, min(n_dev, cpu))


def device_range_to_list(spec: str) -> list[int]:
    """Parse a --device spec into a sorted deduplicated list of ints.

    Supports comma-separated mixed forms including ranges:

      ``"0"``        → ``[0]``
      ``"0-3"``      → ``[0, 1, 2, 3]``
      ``"0,2,5"``    → ``[0, 2, 5]``
      ``"0,2-4,7"``  → ``[0, 2, 3, 4, 7]``

    Whitespace inside comma-separated parts is trimmed. Empty input returns
    an empty list so callers can uniformly handle the unset case.
    Kept here (rather than in conftest.py) so standalone can share the same
    parsing.
    """
    if not spec:
        return []
    ids: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.update(range(int(start), int(end) + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


def format_device_range(ids: list[int]) -> str:
    """Inverse of device_range_to_list — public wrapper around _device_range_str."""
    return _device_range_str(ids)
