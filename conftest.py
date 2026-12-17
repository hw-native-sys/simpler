# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root conftest — CLI options, markers, ST platform filtering, runtime isolation, and ST fixtures.

Runtime isolation: CANN's AICPU framework caches the user .so per device context.
Switching runtimes on the same device within one process causes hangs. When multiple
runtimes are collected and this is not a dispatcher child, pytest_runtestloop spawns a
subprocess per runtime so each gets a clean CANN context. See docs/testing.md.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import typing
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from types import SimpleNamespace

# Make simpler's TIMING and NUL levels acceptable to pytest's `--log-level` validator.
# pytest does `int(getattr(logging, level.upper(), level))`, so the value must
# exist as a module attribute on `logging` (not just registered via
# `addLevelName`). Set both — the addLevelName side gives nice formatter output
# (`%(levelname)s` shows `TIMING` instead of `Level 25`); the setattr side is what
# pytest's CLI parser actually consumes.
logging.addLevelName(25, "TIMING")
setattr(logging, "TIMING", 25)
logging.addLevelName(60, "NUL")
setattr(logging, "NUL", 60)
# `pytest --log-level null` upcases to "NULL" before the getattr lookup, so
# expose both spellings.
setattr(logging, "NULL", 60)

# macOS libomp collision workaround — must run before any import that may
# transitively load numpy or torch (i.e. before pytest collects scene test
# goldens). See docs/troubleshooting/macos-libomp-collision.md.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pytest  # noqa: E402

from simpler_setup import parallel_scheduler as _ps  # noqa: E402
from simpler_setup import test_coverage as _test_coverage  # noqa: E402
from simpler_setup import test_environments as _test_environments  # noqa: E402
from simpler_setup.log_config import DEFAULT_LOG_LEVEL, configure_logging  # noqa: E402
from simpler_setup.platform_info import ARCHS  # noqa: E402
from simpler_setup.pto_isa import ensure_pto_isa_root, prepared_pto_isa_root  # noqa: E402
from simpler_setup.scene_test import (  # noqa: E402
    SceneTestLevel,
    clear_compile_cache,
    is_manual_item,
    is_manual_scene_case,
)

# Exit code used when the session watchdog fires. Matches the GNU `timeout`
# convention so shell wrappers (e.g. CI) can distinguish timeout from other
# failures.
TIMEOUT_EXIT_CODE = 124
_SCENE_LEVEL_CHOICES = [int(level) for level in SceneTestLevel]


def _parse_device_range(s: str) -> list[int]:
    """Parse a --device spec into a sorted list of ints.

    Delegates to :func:`simpler_setup.parallel_scheduler.device_range_to_list`
    so both conftest and standalone share the same parser (supports ``0``,
    ``0-7``, ``0,2,5``, and mixed ``0,2-4,7``).
    """
    return _ps.device_range_to_list(s)


def _normalize_cli_scene_level(level: int | None) -> SceneTestLevel | None:
    if level is None:
        return None
    return SceneTestLevel(level)


def _item_scene_level(item) -> SceneTestLevel | None:
    cls = getattr(item, "cls", None)
    if cls is not None:
        level = getattr(cls, "_st_level", None)
        if level is not None:
            return SceneTestLevel(level)
    function = getattr(item, "function", None)
    level = getattr(function, "_st_level", None)
    if level is not None:
        return SceneTestLevel(level)
    return None


class DevicePool:
    """Device allocator for pytest fixtures.

    Manages a fixed set of device IDs. Tests allocate IDs before use
    and release them after. Works identically for sim and onboard.
    """

    def __init__(self, device_ids: list[int]):
        self._available = list(device_ids)

    def allocate(self, n: int = 1, *, aligned: bool = False) -> list[int]:
        return _ps.allocate_devices(self._available, n, aligned=aligned)

    def release(self, ids: list[int]) -> None:
        self._available.extend(ids)


_device_pool: DevicePool | None = None


class Network1Peer(typing.NamedTuple):
    endpoint: str
    remote_device_ids: tuple[int, ...]
    session_timeout_s: float
    session_listen_host: str


@pytest.fixture
def drain_host_log(tmp_path_factory):
    """Read new host-log output from the process's active sink.

    A `[STRACE]` record reaches stderr or ``host.<pid>.log`` through the process
    writer thread, so a bare ``capfd.readouterr()`` both races the writer and
    misses records after a run binds the logger to its output directory. Track
    the file cursor as well as captured output so repeated drains consume each
    record exactly once regardless of which sink is active. Bind an unbound
    logger to a session directory because direct chip runs need a file source
    when exporting host clock alignment logs. The logger's first file binding
    is process-wide and cannot be undone.

    The wait is bounded but it is not the verdict. Producers are quiescent by the
    time a test reads — the run has completed — so `pending_record_count`
    reaching zero is a real drain rather than a deadline standing in for
    correctness, and the caller's own assertion stays the thing that decides.
    Exhausting the bound means the writer is genuinely stuck, and the message
    reports the drop counter so a queue loss is not mistaken for a slow drain.
    """
    from _task_interface import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        _host_log_directory,
        _monotonic_now_ns,
        _set_host_log_directory,
    )
    from simpler.task_interface import (  # noqa: PLC0415
        _flush_host_log,
        _host_log_dropped_records,
        _host_log_pending_records,
    )

    if not _host_log_directory():
        _set_host_log_directory(str(tmp_path_factory.mktemp("host-logs")))
    file_directory = _host_log_directory()
    fixture_start_ns = _monotonic_now_ns()
    file_offset = 0
    if file_directory:
        host_log = Path(file_directory) / f"host.{os.getpid()}.log"
        if host_log.exists():
            file_offset = host_log.stat().st_size

    def _read_file_tail() -> str:
        nonlocal file_directory, file_offset
        active_directory = _host_log_directory()
        if not active_directory:
            file_directory = ""
            file_offset = 0
            return ""

        changed_directory = active_directory != file_directory
        if changed_directory:
            file_directory = active_directory
            file_offset = 0
        host_log = Path(active_directory) / f"host.{os.getpid()}.log"
        try:
            with host_log.open("rb") as stream:
                stream.seek(file_offset)
                chunk = stream.read()
                file_offset = stream.tell()
        except FileNotFoundError:
            return ""
        text = chunk.decode("utf-8", errors="replace")
        if not changed_directory:
            return text

        # The bind may happen after fixture setup but before this first read.
        # Starting at EOF would discard this test's already-flushed records;
        # starting at zero without a cutoff would replay an earlier session.
        # Every unified record carries the same monotonic envelope, so retain
        # precisely the records produced after this fixture began.
        kept = []
        for line in text.splitlines(keepends=True):
            match = re.match(r"\[mono_ns=(\d+)\]", line)
            if match is not None and int(match.group(1)) >= fixture_start_ns:
                kept.append(line)
        return "".join(kept)

    def _drain(capfd, timeout_s: float = 5.0) -> str:
        dropped_before = _host_log_dropped_records()
        chunks: list[str] = []
        deadline = time.monotonic() + timeout_s
        while True:
            flushed = _flush_host_log(100)
            captured = capfd.readouterr()
            chunks.extend((captured.err, captured.out))
            if flushed and _host_log_pending_records() == 0:
                chunks.append(_read_file_tail())
                return "".join(chunks)
            if time.monotonic() >= deadline:
                pending = _host_log_pending_records()
                dropped = _host_log_dropped_records() - dropped_before
                raise AssertionError(
                    f"host-log writer did not drain within {timeout_s:.1f}s: "
                    f"pending={pending}, dropped_delta={dropped}, last_flush={flushed}"
                )
            time.sleep(0.01)

    return _drain


def _parse_ut_arches(value):
    arches = frozenset(arch.strip() for arch in value.split(","))
    if not arches.issubset(ARCHS):
        raise argparse.ArgumentTypeError("--ut-arches expects a comma-separated subset of " + ", ".join(ARCHS))
    return arches


def pytest_addoption(parser):
    """Register CLI options."""
    parser.addoption(
        "--ut-arches",
        type=_parse_ut_arches,
        help="Run shared Python unit tests plus tests for these comma-separated architectures (default: all).",
    )
    parser.addoption(
        "--environment-receipts", action="store_true", help="Verify default-environment execution receipts"
    )
    parser.addoption("--environment-parent-plan", default=None, help=argparse.SUPPRESS)
    parser.addoption("--environment-retry-case", action="append", default=[], help=argparse.SUPPRESS)
    parser.addoption("--environment-shard-case", action="append", default=[], help=argparse.SUPPRESS)
    parser.addoption("--require-execution-mode", action="append", default=[])
    parser.addoption("--verify-feature-coverage", action="store_true", help="Check declared feature obligations")
    parser.addoption(
        "--coverage-partition",
        choices=("main", "sdma", "sdma_fault", "all"),
        default="all",
        help="Coverage partition selected by this invocation; CI passes it explicitly",
    )
    parser.addoption(
        "--require-direct-mpi",
        action="store_true",
        help="Fail a selected Direct MPI skip unless its platform and reason match a declared coverage exception",
    )
    parser.addoption("--platform", action="store", default=None, help="Target platform (e.g., a2a3sim, a2a3)")
    parser.addoption("--device", action="store", default="0", help="Device ID or range (e.g., 0, 4-7)")
    parser.addoption(
        "--case",
        action="append",
        default=None,
        help="Case selector; repeatable. Forms: 'Foo' (any class), 'ClassA::Foo', 'ClassA::' (whole class).",
    )
    parser.addoption(
        "--manual",
        action="store",
        choices=["exclude", "include", "only"],
        default="exclude",
        help="Manual test handling: exclude (default), include, only",
    )
    parser.addoption(
        "--runtime",
        action="store",
        default=None,
        help="Only run tests for this runtime",
    )
    parser.addoption(
        "--test-environment", default="default", help="Registered dependency environment (default: default)"
    )
    parser.addoption(
        "--resource-child",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.addoption(
        "--level",
        action="store",
        type=int,
        default=None,
        choices=_SCENE_LEVEL_CHOICES,
        help="Only run tests for this scene-test level (2, 3, or 4); default: all levels",
    )
    parser.addoption(
        "--exclude-level",
        action="store",
        type=int,
        default=None,
        choices=_SCENE_LEVEL_CHOICES,
        help="Exclude tests carrying this scene-test level (2, 3, or 4)",
    )
    parser.addoption(
        "--max-parallel",
        action="store",
        default="auto",
        help=(
            "Max in-flight subprocesses (make-style); decouples the device pool size "
            "from parallelism. 'auto' = min(nproc, len(--device)) on sim, "
            "len(--device) on hardware. Use '--max-parallel 2' to throttle sim on a "
            "CPU-constrained CI runner without shrinking --device. pytest reserves "
            "lowercase short options for itself, so no '-j' short is registered — "
            "use the long form in both pytest and standalone."
        ),
    )
    from simpler_setup.scene_test import add_wse_trace_options  # noqa: PLC0415

    add_wse_trace_options(parser.addoption)
    parser.addoption("--rounds", type=int, default=1, help="Run each case N times (default: 1)")
    parser.addoption(
        "--skip-golden", action="store_true", default=False, help="Skip golden comparison (benchmark mode)"
    )
    parser.addoption(
        "--enable-chip-swimlane",
        nargs="?",
        const=4,
        default=None,
        type=int,
        metavar="PERF_LEVEL",
        help="Enable chip swimlane. Bare flag=level 4 (full). "
        "1=AICore timing, 2=+dispatch/fanout, 3=+sched phases, 4=+orch phases",
    )
    parser.addoption(
        "--core-swimlane-ring-size-mib",
        type=int,
        default=0,
        help="A5 Core Swimlane ring payload in MiB per physical sub-core. Zero inherits the worker size (initially 4).",
    )
    parser.addoption(
        "--enable-core-swimlane",
        action="store_true",
        default=False,
        help="Capture Core Swimlane on A5 hardware (writes <output_prefix>/recording_N/execution_M/core_swimlane/). "
        "Independent of --enable-chip-swimlane; not implied by any chip-swimlane level.",
    )
    parser.addoption(
        "--dump-args",
        nargs="?",
        const="partial",
        default="off",
        choices=("off", "partial", "hybrid", "full"),
        help="Dump per-task args at runtime. Two independent choices, not a dial: "
        "which tasks reach the JSON manifest, and which of those also write payload. "
        "partial (default when given without a value) = only args selected via "
        "Arg::dump(...), manifest and payload; hybrid = every task's manifest, payload "
        "only for Arg::dump(...)-marked args (the mode "
        "simpler_setup.tools.core_swimlane replays from); full = every task, every "
        "arg, manifest and payload.",
    )
    parser.addoption(
        "--enable-dep-gen",
        action="store_true",
        default=False,
        help="Enable dep_gen capture (disabled when --rounds > 1)",
    )
    parser.addoption(
        "--enable-pmu",
        nargs="?",
        const=2,
        default=0,
        type=int,
        metavar="EVENT_TYPE",
        help="Enable PMU collection. Bare flag = PIPE_UTILIZATION(2). "
        "Pass event type to override (e.g. --enable-pmu 4)",
    )
    parser.addoption(
        "--enable-scope-stats",
        action="store_true",
        default=False,
        help="Write per-scope ring-fill peaks to "
        "<output_prefix>/recording_N/execution_M/scope_stats/scope_stats.jsonl.",
    )
    parser.addoption(
        "--enable-swimlane-overhead",
        action="store_true",
        default=False,
        help="Add the 8 Overhead Analysis counter tracks (per-engine "
        "idle/ready/overhead + system all/has overhead) to the swimlane JSON. "
        "Requires --enable-chip-swimlane + deps.json (re-run with --enable-dep-gen if absent).",
    )
    parser.addoption(
        "--sanitizer",
        action="store",
        default="none",
        help=(
            "Run against sanitizer-built binaries. Preset (asan/ubsan/tsan) or raw "
            "-fsanitize tokens. Must match the SIMPLER_SANITIZER the runtime was "
            "pip-installed with, and needs the matching runtime preloaded "
            "(e.g. LD_PRELOAD=$(g++ -print-file-name=libasan.so))."
        ),
    )
    parser.addoption(
        "--require-pto-isa",
        action="store_true",
        default=False,
        help="Abort the session immediately if PTO-ISA can't be resolved/cloned, "
        "instead of deferring to the per-test lazy path. CI scene-test jobs pass "
        "this so a transient clone failure fails fast rather than fanning out into "
        "device subprocesses that each re-clone into a poisoned directory.",
    )
    # Distinct from pytest-timeout's per-test --timeout (which `.[test]` pulls
    # in on the a2a3 hardware runner); this is session-level.
    parser.addoption(
        "--pto-session-timeout",
        action="store",
        type=int,
        default=0,
        help=(f"Abort whole pytest session after N seconds (0 = disabled; exit code {TIMEOUT_EXIT_CODE} on timeout)"),
    )


def _collect_descendant_pids(pid: int) -> list[int]:
    """Return all descendant pids of ``pid``, BFS via Linux ``/proc``.

    L3 ``Worker`` forks ChipWorker / SubWorker / next-level children
    (``python/simpler/worker.py::_start_hierarchical``). When a sim test
    deadlocks inside one of those forked grandchildren, sending SIGUSR1 only
    to the dispatched pytest pid is useless — that process is calmly waiting
    in ``waitpid``; the real deadlock site sees no signal. Walking the tree
    via ``/proc/<pid>/task/<tid>/children`` lets the timeout handler hit
    every descendant so faulthandler (which is inherited across ``fork``)
    fires in the one that's actually stuck.

    Returns ``[]`` on platforms without ``/proc`` (macOS) or if the pid is
    already gone. Best-effort: races with grandchild exit are silently
    ignored.
    """
    from collections import deque  # noqa: PLC0415 — local import keeps the signal-handler import surface minimal

    out: list[int] = []
    visited: set[int] = {pid}
    queue: deque[int] = deque([pid])
    while queue:
        cur = queue.popleft()
        try:
            task_dir = f"/proc/{cur}/task"
            tids = os.listdir(task_dir)
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
        for tid in tids:
            try:
                with open(f"{task_dir}/{tid}/children") as f:
                    raw = f.read()
            except (FileNotFoundError, PermissionError):
                continue
            for tok in raw.split():
                try:
                    child = int(tok)
                except ValueError:
                    continue
                if child not in visited:
                    visited.add(child)
                    out.append(child)
                    queue.append(child)
    return out


def _drain_until_quiet(state: object, max_wait_s: float = 10.0) -> None:
    """Wait until the pump's output stops growing (bounded), so a signaled
    process's faulthandler dump lands before the next signal or the SIGTERM.
    A fixed sleep races slow signal delivery: a starved process can take
    longer than a few seconds to run its dump, and the dump then dies with
    the SIGTERM. Called from the session-timeout handler between signals."""
    drain_deadline = time.monotonic() + max_wait_s
    quiet_rounds = 0
    prev_lines = -1
    while time.monotonic() < drain_deadline:
        cur_lines = sum(len(rj.output_lines) for rj in state.running.values())
        if cur_lines == prev_lines:
            quiet_rounds += 1
            if quiet_rounds >= 5:  # ~1 s of no new output
                break
        else:
            quiet_rounds = 0
            prev_lines = cur_lines
        time.sleep(0.2)


def _install_session_timeout(timeout_s: int) -> None:
    # Module-level `_ps` import is intentional (rather than a function-local
    # one): doing `from simpler_setup import parallel_scheduler` inside a
    # signal handler can deadlock on the import lock if the module hasn't
    # been imported yet. Hoisting it to the top guarantees the handler only
    # touches an already-loaded module.
    def _handler(signum, frame):
        print(
            f"\n{'=' * 40}\n[pytest] TIMEOUT: session exceeded {timeout_s}s ({timeout_s // 60}min) limit\n{'=' * 40}",
            flush=True,
        )

        # If the dispatcher is mid-flight, surface every stuck child:
        # 1. SIGUSR1 each pid AND its descendants so faulthandler (inherited
        #    across fork in L3 Worker's ChipWorker/SubWorker children) dumps
        #    all-thread tracebacks (Python + C frames) into the child's
        #    stdout — pumped into output_lines.
        # 2. Briefly let the pump thread drain those bytes (``join`` with a
        #    short timeout) before reading the tail buffer; otherwise bytes
        #    sit in the OS pipe and are dropped when SIGTERM closes it.
        # 3. Print each in-flight job's tail buffer in a HUNG group so the log
        #    contains the actual cause, not just the timeout banner.
        # 4. SIGTERM/SIGKILL the children so they don't outlive us as orphans
        #    holding NPU device state.
        state = _ps._active_state
        if state is not None and state.running:
            descendants: dict[int, list[int]] = {}
            for p in list(state.running):
                kin = _collect_descendant_pids(p.pid) if hasattr(signal, "SIGUSR1") else []
                descendants[p.pid] = kin
                if not hasattr(signal, "SIGUSR1"):
                    continue
                # Signal the dispatched pytest itself, then every descendant
                # (in BFS order — closer kin first is fine, ordering doesn't
                # affect the dump). Each signal is followed by a drain until
                # the output settles: concurrent faulthandler dumps to the
                # same pipe interleave at the byte level, splitting frame
                # names, so a signaled process must finish dumping before the
                # next one starts.
                for target_pid in (p.pid, *kin):
                    try:
                        os.kill(target_pid, signal.SIGUSR1)
                    except (ProcessLookupError, OSError):
                        pass
                    _drain_until_quiet(state)

            now = time.monotonic()
            for p, rj in list(state.running.items()):
                elapsed = now - rj.start_time
                # ``join`` here only yields the GIL so the pump's pending
                # ``output_lines.append`` lands before we read the list. Short
                # timeout — pump will block on the next ``readline()`` since
                # the child is still alive.
                pump = getattr(rj, "pump_thread", None)
                if pump is not None:
                    pump.join(timeout=0.05)
                tail = "".join(rj.output_lines[-200:])
                kin = descendants.get(p.pid, [])
                kin_str = f" descendants={kin}" if kin else ""
                print(
                    f"::group::HUNG {rj.job.label} pid={p.pid} devices={rj.device_ids} elapsed={elapsed:.1f}s{kin_str}",
                    flush=True,
                )
                if tail:
                    print(tail, end="" if tail.endswith("\n") else "\n", flush=True)
                print("::endgroup::", flush=True)
                print(
                    f"*** HUNG: {rj.job.label} (devices={rj.device_ids}) — expand group above ***",
                    flush=True,
                )

            try:
                _ps._terminate_all(state)
            except Exception:  # noqa: BLE001
                pass

        os._exit(TIMEOUT_EXIT_CODE)

    # signal.alarm / SIGALRM are Unix-only; skip silently on platforms without
    # them so --pto-session-timeout is a no-op rather than a crash (e.g. Windows).
    if hasattr(signal, "alarm") and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout_s)


def _install_child_faulthandler() -> None:
    """In dispatched child pytest processes, let SIGUSR1 dump all-thread stacks.

    The parent dispatcher's session-timeout handler sends SIGUSR1 to every
    in-flight child before tearing the run down. ``faulthandler.register``
    runs in the C signal handler, so it works even when the main thread is
    blocked inside a native call that doesn't release the GIL (NPU runtime,
    nanobind into C++) — exactly the case Python-level watchdogs miss.

    Always-on ``faulthandler.enable()`` also gives us a stack on real crashes
    (SIGSEGV/SIGABRT) instead of a silent exit.
    """
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, chain=False, all_threads=True)
        except (ValueError, RuntimeError):
            # Fails when stdout/stderr can't be duped (rare in child subprocs);
            # leave faulthandler.enable() in place and continue.
            pass


def _configure_sanitizer(config):
    """Wire the `--sanitizer` option: drive kernel compile + require the preload.

    The runtime `.so` are sanitizer-built at install time
    (`pip install --config-settings=cmake.define.SIMPLER_SANITIZER=...`); this
    only has to (a) compile the per-test kernels/orchestration to match and
    (b) fail early if the runtime isn't preloaded.
    """
    from simpler_setup import sanitizers as san  # noqa: PLC0415
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    selection = config.getoption("--sanitizer", default="none")
    tokens = san.resolve(selection)
    if not tokens:
        return
    try:
        san.validate(tokens)
    except ValueError as e:
        raise pytest.UsageError(f"--sanitizer={selection}: {e}") from e
    KernelCompiler._sanitizers = tokens

    lib = san.preload_lib(tokens)
    if lib and not san.is_runtime_loaded(lib):
        platform = config.getoption("--platform", default="") or ""
        raise pytest.UsageError(
            f"--sanitizer={selection} needs the {lib} runtime preloaded "
            f"(the instrumented .so are dlopen'd into this Python). Re-run with:\n"
            f"  {san.preload_command(tokens, platform)} pytest --sanitizer {selection} ..."
        )


def _validate_diagnostic_flags(config) -> None:
    # Imported by full path: `simpler_setup.scene_test` as an attribute is the
    # @scene_test decorator, not this module.
    from simpler_setup.scene_test import _validate_diagnostic_flags as validate  # noqa: PLC0415

    try:
        validate(
            chip_swimlane=config.getoption("--enable-chip-swimlane", default=0) or 0,
            swimlane_overhead=config.getoption("--enable-swimlane-overhead", default=False),
        )
    except ValueError as e:
        raise pytest.UsageError(str(e)) from e


def _validate_level_filters(config) -> None:
    if config.getoption("--level", default=None) is not None and (
        config.getoption("--exclude-level", default=None) is not None
    ):
        raise pytest.UsageError("--level and --exclude-level cannot be used together")


def _configure_ascend_logs(config) -> None:
    """Keep A5 process/device logs with the JUnit artifacts, including child processes."""
    report = getattr(config, "_environment_xmlpath", config.getoption("xmlpath", default=None))
    if config.getoption("--platform", default=None) != "a5" or not report:
        return
    if os.environ.get("ASCEND_PROCESS_LOG_PATH"):
        return
    log_dir = Path(report).resolve().parent / "ascend"
    log_dir.mkdir(parents=True, exist_ok=True)
    patch = pytest.MonkeyPatch()
    patch.setenv("ASCEND_PROCESS_LOG_PATH", str(log_dir))
    config.add_cleanup(patch.undo)


def _prepare_session_pto_isa(config) -> None:
    """A5 queue jobs consume the checkout prepared before device allocation."""
    required = config.getoption("--require-pto-isa")
    allocated = config.getoption("--platform") == "a5" and os.environ.get("TASK_DEVICE")
    if allocated and not required:
        return
    try:
        if allocated:
            prepared_pto_isa_root()
        else:
            ensure_pto_isa_root(verbose=True)
    except OSError as e:
        if required:
            pytest.exit(f"PTO-ISA required but unavailable: {e}", returncode=pytest.ExitCode.USAGE_ERROR)
        print(f"[pytest] PTO-ISA pre-clone skipped: {e}", file=sys.stderr)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Register custom markers and apply global config."""
    config.addinivalue_line("markers", "platforms(list): supported execution platforms")
    config.addinivalue_line("markers", "ut_arches(*arches): architectures a Python unit test covers")
    config.addinivalue_line("markers", "direct_mpi: test launches a real Direct MPI job")
    config.addinivalue_line("markers", "requires_hardware: test needs a real Ascend device")
    config.addinivalue_line("markers", "requires_toolkit: host unit test needs the Ascend SDK without a device")
    config.addinivalue_line(
        "markers", "device_count(n, aligned=False): request n devices, optionally in one n-aligned contiguous block"
    )
    config.addinivalue_line(
        "markers", "manual(platforms=None): test runs only when --manual is include or only on selected platforms"
    )
    config.addinivalue_line(
        "markers",
        "network1_remote_device_count(n): number of remote NPU devices needed on the peer machine",
    )
    config.addinivalue_line(
        "markers",
        "sdma: the test exercises PTO-ISA async SDMA. SceneTestCase pytest "
        "fixtures and standalone runners build its Worker with enable_sdma=True "
        "unless worker_workspace=False selects a platform-provisioned "
        "communication-domain workspace. "
        "On onboard a2a3, worker-global provisioning creates 48 "
        "device-only STARS streams that sit in the device fault domain, which "
        "makes a later AICore fault on that device cost minutes instead of "
        "~0.3 s (#1425). Two consequences follow from the one marker: such a "
        "test never shares an L2 Worker (the pool key carries the flag) and it "
        "sorts after every ordinary test. The a2a3 CI runs the SDMA demos and "
        "the `sdma_fault` case in separate task-submit jobs until #1425 is fixed. "
        "On sim platforms, "
        "the workspace is inert scratch and no hardware streams are created.",
    )
    config.addinivalue_line(
        "markers",
        "sdma_fault: a fault-injection case that provisions SDMA and then faults an "
        "AICore, so its own teardown is what #1425 charges. The a2a3 CI selects it "
        "into a one-device task of its own, and both other selections exclude it by "
        "name -- so it reaches that task whether or not it also carries `sdma`.",
    )
    config.addinivalue_line(
        "markers",
        "runtime(name): runtime this standalone test targets; used by runtime-isolation subprocess "
        "filtering so non-@scene_test tests only run under their matching runtime",
    )

    config.addinivalue_line("markers", "test_environment(name): required registered test environment")
    config.addinivalue_line("markers", "execution_mode(name): Kernel eager or capture_replay")
    config.addinivalue_line("markers", "runtime_product(name): Kernel or auxiliary product; Program is the default")
    config.addinivalue_line("markers", "coverage_runtime(name): feature runtime without changing runtime selection")
    config.addinivalue_line("markers", "coverage_skip(reason, platforms): scoped optional skip exception")
    if config.getoption("--verify-feature-coverage") and not config.getoption("--environment-receipts"):
        raise pytest.UsageError("Feature verification requires --environment-receipts")
    try:
        _test_environments.select_environment([], config.getoption("--test-environment"))
        _test_environments.validate_execution(config)
        _test_environments.claim_result_output(config)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error

    wse_trace = config.getoption("--enable-memory-trace") or config.getoption("--enable-sync-trace")
    if wse_trace and config.getoption("--platform") != "wsesim":
        raise pytest.UsageError("--enable-memory-trace and --enable-sync-trace require --platform wsesim")
    if wse_trace or (config.getoption("--platform") == "wsesim" and config.getoption("--enable-chip-swimlane")):
        from simpler_setup.tools.wse.pytest_capture import register  # noqa: PLC0415

        register(config, _wse_item_command)
    _validate_level_filters(config)
    _validate_diagnostic_flags(config)
    _configure_sanitizer(config)
    _configure_ascend_logs(config)

    # Configure logging unconditionally (not only when --log-level is passed) so
    # simpler's own WARNINGs — e.g. the device-log-timing "no device log written"
    # diagnostic — reach stderr by default under pytest, matching the standalone
    # CLI path. Without this the root logger has no handler, so pytest's log
    # capture swallows the message and a passing run shows nothing. An explicit
    # --log-level still overrides the default threshold.
    log_level = config.getoption("--log-level", default=None)
    configure_logging(log_level or DEFAULT_LOG_LEVEL)

    _prepare_session_pto_isa(config)

    timeout = config.getoption("--pto-session-timeout")
    if timeout and timeout > 0:
        _install_session_timeout(timeout)

    # Always register SIGUSR1 → faulthandler. In dispatched child pytest
    # processes this is what the parent's session-timeout handler relies on
    # to extract a stack from a hung run. In the parent dispatcher itself
    # it's harmless and lets a developer query "what is this process doing?"
    # interactively with `kill -USR1 <pid>`.
    _install_child_faulthandler()

    # Bind gwN to the Nth device only for this session's xdist workers.
    # Independent pytest subprocesses inherit PYTEST_XDIST_WORKER, but not workerinput.
    worker_id = getattr(config, "workerinput", {}).get("workerid")
    if worker_id and worker_id.startswith("gw"):
        try:
            idx = int(worker_id[2:])
        except ValueError:
            idx = 0
        device_spec = config.getoption("--device", default="0")
        ids = _parse_device_range(device_spec)
        if 0 <= idx < len(ids):
            config.option.device = str(ids[idx])

    # Profiling + parallelism is safe: each test case sets its own per-task
    # `output_prefix` on CallConfig (see scene_test.py::_build_config), so
    # diagnostic artifacts land in distinct directories with no shared
    # filenames or rename dance.


def _manual_mode_matches(is_manual: bool, manual_mode: str) -> bool:
    return manual_mode == "include" or is_manual == (manual_mode == "only")


def pytest_itemcollected(item):
    try:
        _test_environments.environment_for_item(item)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items):  # noqa: PLR0912
    """Filter ST tests by platform, runtime, and level; order L3 before L2.

    Static filter mismatches (wrong level, wrong runtime, wrong platform)
    are **deselected** rather than marked ``pytest.skip`` so they don't
    inflate the "N skipped" count in each subprocess's terminal summary —
    the L2 subprocess alone re-collects ~50 items per runtime, and the
    skipped variant produced one SKIPPED line per item under ``-v``.
    Deselection goes through ``config.hook.pytest_deselected`` (the same
    path pytest's ``-k`` / ``-m`` use), which reports "M deselected"
    instead of per-item output.

    User-actionable problems (``--platform required``) stay as real skips
    so the reason still surfaces in the default pytest summary.
    """
    platform = config.getoption("--platform")
    runtime_filter = config.getoption("--runtime")
    level_filter = _normalize_cli_scene_level(config.getoption("--level"))
    exclude_level_filter = _normalize_cli_scene_level(config.getoption("--exclude-level"))
    manual_mode = config.getoption("--manual", default="exclude")

    from simpler_setup.scene_test import _scene_l2_transport  # noqa: PLC0415

    for item in items:
        cls = getattr(item, "cls", None)
        if _scene_l2_transport(cls, platform) is None:
            item.add_marker(pytest.mark.direct_mpi)

    try:
        environment_items, environment_deselected = _test_environments.select_environment(
            items, config.getoption("--test-environment", default="default")
        )
        for option in ("--environment-shard-case", "--environment-retry-case"):
            assigned = config.getoption(option, default=[])
            if assigned:
                environment_deselected.extend(item for item in environment_items if item.nodeid not in assigned)
                environment_items = [item for item in environment_items if item.nodeid in assigned]
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    keep: list = []
    deselected: list = list(environment_deselected)

    for item in environment_items:
        # Pre-existing skip markers (e.g. explicit ``@pytest.mark.skip``)
        # stay put — the user asked for a visible skip, not a silent drop.
        if any(m.name == "skip" for m in item.iter_markers()):
            keep.append(item)
            continue

        cls = getattr(item, "cls", None)

        item_level = _item_scene_level(item)
        platforms_marker = item.get_closest_marker("platforms")
        if platform and platforms_marker and platform not in platforms_marker.args[0]:
            deselected.append(item)
            continue

        if cls is not None and hasattr(cls, "CASES") and isinstance(cls.CASES, list):
            # SceneTestCase class item.
            if not platform:
                # User error: surface it as a real skip so the reason is visible.
                item.add_marker(pytest.mark.skip(reason="--platform required"))
                keep.append(item)
                continue
            if not any(
                platform in case.get("platforms", [])
                and _manual_mode_matches(is_manual_scene_case(item, case, platform), manual_mode)
                for case in cls.CASES
            ):
                deselected.append(item)
                continue
            if runtime_filter and getattr(cls, "_st_runtime", None) != runtime_filter:
                deselected.append(item)
                continue
            if level_filter is not None and item_level != level_filter:
                deselected.append(item)
                continue
            if exclude_level_filter is not None and item_level == exclude_level_filter:
                deselected.append(item)
                continue
            keep.append(item)
            continue

        # Standalone pytest test (resource functions and ordinary tests).
        is_manual = is_manual_item(item, platform)
        if not _manual_mode_matches(is_manual, manual_mode):
            deselected.append(item)
            continue

        if platforms_marker and not platform:
            ut_arches = config.getoption("--ut-arches")
            sdk_selected = (
                item.get_closest_marker("requires_toolkit")
                and ut_arches
                and not ut_arches.isdisjoint(platforms_marker.args[0])
            )
            if not sdk_selected:
                item.add_marker(pytest.mark.skip(reason="--platform required"))
                keep.append(item)
                continue

        # runtime-isolation filter for non-@scene_test tests: if the item
        # declares ``@pytest.mark.runtime("X")`` and a runtime filter is
        # active, deselect when they don't match. Prevents
        # test_explicit_fatal_reports and friends from running under every
        # runtime's subprocess.
        runtime_marker = item.get_closest_marker("runtime")
        if runtime_marker and runtime_marker.args and runtime_filter and runtime_marker.args[0] != runtime_filter:
            deselected.append(item)
            continue

        if level_filter is not None and item_level != level_filter:
            deselected.append(item)
            continue
        if exclude_level_filter is not None and item_level == exclude_level_filter:
            deselected.append(item)
            continue

        keep.append(item)

    if deselected:
        items[:] = keep
        config.hook.pytest_deselected(items=deselected)

    # Sort: L3 tests first (they fork child processes that inherit main process CANN state,
    # so they must run before L2 tests pollute the CANN context).
    def sort_key(item):
        level = _item_scene_level(item) or 0
        # SDMA last, for the same class of reason L3 goes first: provisioning
        # the workspace leaves 48 STARS streams in the device's fault domain,
        # so every fault-injection case must have already run on a device that
        # never provisioned (#1425). Keyed off the marker, not the class, since
        # the fault-injection tests are plain functions with no _st_level.
        sdma_last = 1 if item.get_closest_marker("sdma") else 0
        return (sdma_last, 0 if level >= 3 else 1, item.nodeid)

    items.sort(key=sort_key)
    try:
        _test_coverage.remember_candidates(config, items)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error

    # The automatic rankN/dN layout is scoped to one same-host L3 Worker. Every
    # level above NODE owns several L3 Workers, each of which numbers its local
    # chips from zero, so accepting one would reintroduce directory collisions.
    if config.getoption("--enable-chip-swimlane", default=0) and config.getoption("--rounds", default=1) <= 1:
        multi_node_items = [
            item
            for item in items
            if (_item_scene_level(item) or SceneTestLevel.CHIP) > SceneTestLevel.NODE
            and not any(marker.name == "skip" for marker in item.iter_markers())
        ]
        if multi_node_items:
            sample = ", ".join(sorted({item.nodeid for item in multi_node_items})[:3])
            more = "" if len(multi_node_items) <= 3 else f" (+{len(multi_node_items) - 3} more)"
            raise pytest.UsageError(
                "--enable-chip-swimlane supports automatic multi-Rank merging only for same-host L3 tests; "
                f"NETWORK1/L4 needs a node namespace before it is safe. Items: {sample}{more}."
            )


# ---------------------------------------------------------------------------
# Test dispatcher: Resource phase (device-aware parallel subprocesses for L3
# classes *and* standalone resource-marked functions) + L2 phase (per-runtime
# subprocess). Dispatcher-spawned children carry --resource-child, so they
# fall through to pytest's default runtestloop without recursing.
# ---------------------------------------------------------------------------


class _ResourceJob(typing.NamedTuple):
    """One device-allocating subprocess job fed into Resource phase.

    ``kind`` drives the ``--level 3`` filter added to the child command (for
    L3 classes). The dispatch itself (bin-pack over ``--device`` pool,
    ``run_jobs`` scheduling, fail-fast semantics) is identical.
    """

    kind: str  # "l3" or "standalone"
    nodeid: str
    label: str  # class name for "l3", function name for "standalone"
    # ``None`` for a standalone function that declares no runtime: it is
    # runtime-agnostic, so its child is narrowed by nodeid alone and carries no
    # ``--runtime``.
    runtime: str | None
    device_count: int
    aligned_devices: bool = False


def _collect_st_runtimes(items, level=None):
    """Return sorted list of unique runtimes from items, optionally filtered by level."""
    runtimes = set()
    for item in items:
        cls = getattr(item, "cls", None)
        if not cls:
            continue
        rt = getattr(cls, "_st_runtime", None)
        lvl = getattr(cls, "_st_level", None)
        if rt and (level is None or lvl == level):
            runtimes.add(rt)
    return sorted(runtimes)


def _collect_resource_jobs(items, platform, manual_mode="exclude"):
    """Collect every item that needs a dedicated device-allocating subprocess.

    Two job kinds share one phase:

      - ``l3``:         one per L3 scene item, split by capacity.
        ``device_count`` is the max across the class's platform-matching
        cases selected by ``manual_mode``.
      - ``standalone``: one per non-class pytest function that declares its
        resource needs via ``@pytest.mark.device_count(n)`` (and optional
        ``@pytest.mark.runtime("...")`` / ``@pytest.mark.platforms([...])``).
        A function that names no runtime is runtime-agnostic: it gets the
        same devices and the same isolation, and its child carries no
        ``--runtime``.

    Both are dispatched through the same ``parallel_scheduler.run_jobs``
    bin-pack, so merging them reduces the dispatcher to a single phase in
    front of L2.
    """
    jobs: list[_ResourceJob] = []

    # Each parameterized L3 capacity group has its own nodeid.
    l3_by_nodeid: dict[str, _ResourceJob] = {}
    for item in items:
        if any(m.name == "skip" for m in item.iter_markers()):
            continue
        cls = getattr(item, "cls", None)
        if not cls or getattr(cls, "_st_level", None) != 3:
            continue
        rt = getattr(cls, "_st_runtime", None)
        if not rt:
            continue
        max_dev = 1
        saw_case = False
        for case in getattr(cls, "CASES", []):
            if platform and platform not in case.get("platforms", []):
                continue
            if not _manual_mode_matches(is_manual_scene_case(item, case, platform), manual_mode):
                continue
            saw_case = True
            max_dev = max(max_dev, int(case.get("config", {}).get("device_count", 1)))
        if saw_case:
            l3_by_nodeid[item.nodeid] = _ResourceJob(
                kind="l3", nodeid=item.nodeid, label=cls.__name__, runtime=rt, device_count=max_dev
            )
    jobs.extend(l3_by_nodeid.values())

    # Standalone pytest functions with a device_count marker. ``runtime`` is
    # optional: a test that names no runtime needs the same dedicated devices
    # and the same subprocess isolation as one that does.
    standalone_by_nodeid: dict[str, _ResourceJob] = {}
    for item in items:
        if any(m.name == "skip" for m in item.iter_markers()):
            continue
        if getattr(item, "cls", None) is not None:
            continue
        dev_marker = item.get_closest_marker("device_count")
        if dev_marker is None:
            continue
        rt_marker = item.get_closest_marker("runtime")
        runtime = rt_marker.args[0] if rt_marker is not None and rt_marker.args else None
        platforms_marker = item.get_closest_marker("platforms")
        if platforms_marker and platform and platform not in platforms_marker.args[0]:
            continue
        dev_count = int(dev_marker.args[0]) if dev_marker.args else 1
        standalone_by_nodeid[item.nodeid] = _ResourceJob(
            kind="standalone",
            nodeid=item.nodeid,
            label=item.name,
            runtime=runtime,
            device_count=dev_count,
            aligned_devices=dev_marker.kwargs.get("aligned", False),
        )
    jobs.extend(standalone_by_nodeid.values())

    return jobs


def _collect_unclaimed_items(items, resource_specs, l2_runtimes):
    """Return the selected items neither the Resource nor the L2 phase runs.

    The two phases select by marker and by SceneTestCase runtime, so their
    union is not all of ``items``. The difference is what the dispatcher would
    otherwise drop: collected and selected, reported in neither the "passed"
    nor the "skipped" count, and therefore invisible.
    """
    claimed = {spec.nodeid for spec in resource_specs}
    runtimes = set(l2_runtimes)
    unclaimed = []
    for item in items:
        cls = getattr(item, "cls", None)
        if (
            cls is not None
            and getattr(cls, "_st_runtime", None) in runtimes
            and _item_scene_level(item) == SceneTestLevel.CHIP
        ):
            # An L2 SceneTestCase its runtime's subprocess re-collects.
            continue
        if item.nodeid in claimed:
            continue
        unclaimed.append(item)
    return unclaimed


def _strip_value_options(args, options):
    stripped = []
    skip_next = False
    for index, arg in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        text = str(arg)
        if text == "--":
            stripped.extend(args[index:])
            break
        if text in options:
            skip_next = True
            continue
        if any(text.startswith(f"{option}=") for option in options):
            continue
        stripped.append(text)
    return stripped


# Options that change what a case does rather than which case runs. The
# resource child's argv is built from scratch so it can be narrowed to one
# nodeid (see _build in the dispatcher), which means nothing reaches it that is
# not listed here — a diagnostic the parent asked for is silently dropped
# otherwise, and the run passes while producing no artifact at all.
#
# The options that select which case runs — --manual and --case — are forwarded
# by _resource_child_command alongside the nodeid they refine, because a nodeid
# names a whole SceneTestCase class: `--case` filters inside its single
# `test_run` item at run time, so a child that does not receive it runs every
# case of the class the parent narrowed to one.
_RESOURCE_CHILD_VALUE_OPTIONS = (
    ("--rounds", 1),
    ("--sanitizer", "none"),
    ("--enable-chip-swimlane", None),
    ("--dump-args", "off"),
    ("--enable-pmu", 0),
    ("--core-swimlane-ring-size-mib", 0),
)
_RESOURCE_CHILD_FLAG_OPTIONS = (
    "--enable-memory-trace",
    "--enable-sync-trace",
    "--skip-golden",
    "--enable-dep-gen",
    "--enable-scope-stats",
    "--enable-swimlane-overhead",
    "--enable-core-swimlane",
)


def _resource_child_diagnostic_argv(cfg):
    """Forward the parent's diagnostic and round selection to a resource child."""
    argv = []
    for option, unset in _RESOURCE_CHILD_VALUE_OPTIONS:
        value = cfg.getoption(option, default=unset)
        if value != unset:
            argv.extend([option, str(value)])
    for option in _RESOURCE_CHILD_FLAG_OPTIONS:
        if cfg.getoption(option, default=False):
            argv.append(option)
    return argv


def _resource_child_command(spec, device_ids, platform, manual_mode, cfg, *, selectors=None):
    command = [
        sys.executable,
        "-m",
        "pytest",
        spec.nodeid,
        # This child is one job the parent already scheduled. Without the flag
        # a runtime-less job carries no option that distinguishes it, and the
        # child would schedule itself again.
        "--resource-child",
        "--device",
        _ps.format_device_range(device_ids),
    ]
    if spec.runtime is not None:
        command.extend(["--runtime", spec.runtime])
    if spec.kind == "l3":
        command.extend(["--level", "3"])
    if platform:
        command.extend(["--platform", platform])
    command.extend(["--manual", manual_mode])
    if cfg.getoption("--require-direct-mpi", default=False):
        command.append("--require-direct-mpi")
    command.extend(_test_environments.environment_argv(cfg))
    owns_receipt = selectors is None
    if selectors is None:
        selectors = cfg.getoption("--case", default=None) or []
    for selector in selectors:
        command.extend(["--case", str(selector)])
    command.extend(_resource_child_diagnostic_argv(cfg))
    if owns_receipt:
        command.extend(_test_environments.child_receipt_argv(cfg, [spec.nodeid]))
    return command


def _wse_item_command(item, selectors):
    cfg = item.config
    ids = _parse_device_range(cfg.getoption("--device"))
    runtime = cfg.getoption("--runtime")
    spec = _ResourceJob("standalone", item.nodeid, item.name, runtime, len(ids))
    return _resource_child_command(spec, ids, "wsesim", cfg.getoption("--manual"), cfg, selectors=selectors)


def _base_pytest_argv(session, *, strip_options=()):
    """Inherit the user's original pytest invocation args."""
    base = [sys.executable, "-m", "pytest"]
    args = _strip_value_options(session.config.invocation_params.args, set(strip_options))
    for arg in args:
        base.append(str(arg))
    return base


def _resolve_max_parallel(cfg, platform: str, device_ids: list[int]) -> int:
    """Parse --max-parallel; 'auto' selects a platform-aware default."""
    raw = cfg.getoption("--max-parallel", default="auto")
    if raw in (None, "", "auto"):
        return _ps.default_max_parallel(platform or "", device_ids)
    try:
        val = int(raw)
    except (TypeError, ValueError) as e:
        raise pytest.UsageError(f"--max-parallel must be 'auto' or an integer, got {raw!r}") from e
    if val < 1:
        raise pytest.UsageError(f"--max-parallel must be >= 1, got {val}")
    return val


def _invocation_has_option(cfg, options):
    """Return whether the original command line contains one of ``options``."""
    for arg in cfg.invocation_params.args:
        text = str(arg)
        if text in options or any(text.startswith(f"{option}=") for option in options):
            return True
    return False


def _l2_xdist_options(cfg, max_parallel: int):
    """Return whether L2 uses xdist, child defaults, and the worker label.

    ``numprocesses`` arrives here as ``None`` or ``0``. A top-level ``-n N``
    with N > 0 puts xdist in distribution mode, and its ``pytest_runtestloop``
    runs the whole session before this dispatcher's own hook is reached, so a
    positive worker count is only ever seen from a direct caller.

    ``--pdb`` is serial whatever ``numprocesses`` says: xdist zeroes the worker
    count only for ``-n auto`` / ``-n logical``, so a bare ``--pdb`` arrives
    with it unset — and the L2 child inherits ``--pdb``, which xdist rejects
    with a usage error as soon as ``-n`` puts the child in distribution mode.
    """
    plugin_active = cfg.pluginmanager.hasplugin("xdist")
    if not plugin_active or cfg.getoption("usepdb", default=False):
        return False, [], None

    requested_workers = cfg.getoption("numprocesses", default=None)
    if requested_workers == 0:
        return False, [], None

    if requested_workers is None and max_parallel <= 1:
        return False, [], None

    options = []
    if requested_workers is None:
        options.extend(["-n", str(max_parallel)])
    # xdist rewrites its effective default from ``no`` to ``load`` as soon as
    # ``-n`` is active. Inspect the original command line so that derived
    # ``load`` does not masquerade as an explicit user choice. ``-d`` is
    # xdist's shortcut for ``--dist=load`` and overrides a ``--dist`` passed
    # alongside it, so it is an explicit choice too. The scan sees the
    # invocation argv only: a ``--dist`` coming from ini ``addopts`` reads as
    # unset here, and ``addopts`` is prepended to the child's argv, so the
    # appended default wins over it.
    if not _invocation_has_option(cfg, {"--dist", "-d"}):
        options.extend(["--dist", "loadfile"])
    worker_label = requested_workers if requested_workers is not None else max_parallel
    return True, options, worker_label


def _emit_group(header: str, body: str) -> None:
    """Print a GitHub Actions collapsible group around ``body``.

    ``::group::`` / ``::endgroup::`` are workflow commands — Actions
    renders them as a fold, other shells treat them as plain text so
    running pytest locally still reads sensibly.
    """
    print(f"::group::{header}", flush=True)
    if body:
        print(body, end="" if body.endswith("\n") else "\n", flush=True)
    print("::endgroup::", flush=True)


# Every native host-log record is formatted `[mono_ns=<n>][T0x<tid>][LEVEL] ` by
# `format_record` in src/common/log/host_log.cpp, so this matches those records and
# nothing a scene child's pytest report contains. The level is captured because it
# decides whether a record may be dropped at all.
_HOST_LOG_RECORD = re.compile(r"^\[mono_ns=\d+\]\[T0x[0-9a-f]+\]\[([A-Z?]+)\]")
# The one level this bounds. `TIMING` carries the `[STRACE]` spans that produced
# the observed flood; DEBUG, INFO, WARN and ERROR are never dropped, because a
# fault report is the thing a reader came for and the spool file is not reachable
# from a normal CI artifact.
_HOST_LOG_DROPPABLE_LEVEL = "TIMING"
_HOST_LOG_CONSOLE_RECORDS = 400


def _spool_child_output(label: str, body: str) -> str | None:
    """Write one child's captured output verbatim, and return the path, or None.

    The returned path is the console view's licence to drop anything: `None`
    means the stream exists nowhere else, and the caller must then render it
    whole. The name carries a digest of the full nodeid as well as its
    readable head, so two long nodeids that share a prefix cannot land on one
    file and the printed path is the file that was written.
    """
    if not body:
        return None
    try:
        directory = Path(tempfile.gettempdir()) / f"simpler-scene-output-{os.getpid()}"
        directory.mkdir(parents=True, exist_ok=True)
        readable = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")[:100]
        digest = hashlib.sha256(label.encode("utf-8", "replace")).hexdigest()[:16]
        target = directory / f"{readable}-{digest}.log"
        target.write_text(body)
        return str(target)
    except OSError as error:
        print(f"[OUTPUT SPOOL ERROR] {label}: {error}", flush=True)
        return None


def _bounded_child_output(body: str, spooled: str | None) -> str:
    """``body`` with its native TIMING records bounded, when they are kept elsewhere.

    A scene child whose native host log is not bound to a file writes every
    record to its stderr, and its pytest report then carries the whole stream
    under ``Captured stderr``. One case has produced a quarter of a gigabyte
    that way, which the runner has to upload before the job can finish.

    Three things are never dropped, and each is its own reason:

    - **Anything that is not a native record.** Collection output, tracebacks,
      assertion diffs, captured-section headers and the short test summary pass
      through in place and in order; they are what a reader came for.
    - **Any record above TIMING.** A single ERROR followed by a burst of spans
      would otherwise vanish, and the spool file below is in the runner's
      temporary directory, which no artifact on this workflow collects — so a
      remote reviewer could not retrieve what the console dropped.
    - **Everything, when ``spooled`` is None.** The file is what makes dropping
      a rendering choice rather than a loss; without it there is no second copy
      and the console is the only record there is.
    """
    if spooled is None:
        return body
    lines = body.splitlines()
    droppable = [
        index
        for index, line in enumerate(lines)
        if (match := _HOST_LOG_RECORD.match(line)) and match.group(1) == _HOST_LOG_DROPPABLE_LEVEL
    ]
    if len(droppable) <= _HOST_LOG_CONSOLE_RECORDS:
        return body
    dropped = set(droppable[: len(droppable) - _HOST_LOG_CONSOLE_RECORDS])
    where = f"; the whole stream is at {spooled}"
    rendered: list[str] = []
    run = 0
    for index, line in enumerate(lines):
        if index in dropped:
            run += 1
            continue
        if run:
            rendered.append(f"[{run} earlier host-log TIMING record(s) omitted from this view{where}]")
            run = 0
        rendered.append(line)
    if run:
        rendered.append(f"[{run} earlier host-log TIMING record(s) omitted from this view{where}]")
    return "\n".join(rendered) + ("\n" if body.endswith("\n") else "")


def _github_actions_escape(value: object) -> str:
    """Escape a value for the GitHub Actions workflow-command payload."""
    return str(value).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _emit_resource_failure_summary(
    results: list[_ps.JobResult],
    *,
    emit_annotations: bool = True,
    heading: str = "Resource phase failed",
) -> None:
    """Print failed Resource child jobs outside collapsible groups."""
    failed = [r for r in results if r.returncode != 0]
    if not failed:
        return

    print(f"\n*** {heading}: {len(failed)} child job(s) ***", flush=True)
    for res in failed:
        devices = ",".join(str(d) for d in res.device_ids)
        nodeid = res.nodeid or "<unknown>"
        if emit_annotations:
            message = _github_actions_escape(f"{nodeid} ({res.label}) rc={res.returncode} devices=[{devices}]")
            print(f"::error title=Resource phase failed::{message}", flush=True)

        print(
            f"- nodeid={nodeid}",
            flush=True,
        )
        print(f"  label={res.label}", flush=True)
        print(f"  rc={res.returncode} devices={res.device_ids} duration={res.duration_s:.1f}s", flush=True)
        print("  full output is in the Resource child group above", flush=True)


def _dispatch_test_phases(session, resource_specs):  # noqa: PLR0912, PLR0915
    """Run Resource → L2 → leftover phases.

    The Resource phase dispatches every item that needs a dedicated
    device-allocating subprocess — L3 ``SceneTestCase`` classes *and*
    standalone functions marked with ``@pytest.mark.device_count``. They
    share the same ``run_jobs`` bin-pack and fail-fast gate, so they are one
    phase, not two. The L2 phase then runs one subprocess per SceneTestCase
    runtime, and the leftover phase runs what neither claimed, in this
    process, so that every selected item is accounted for.

    ``resource_specs`` is pre-collected by ``pytest_runtestloop`` (which
    already has to inspect the list to decide whether to dispatch) so
    this function does not walk ``session.items`` a second time.
    """
    cfg = session.config
    device_spec = cfg.getoption("--device", default="0")
    device_ids = _parse_device_range(device_spec)
    # pytest registers -x as an alias of --exitfirst; both resolve via this name.
    fail_fast = bool(cfg.getoption("--exitfirst", default=False))
    platform = cfg.getoption("--platform")
    manual_mode = cfg.getoption("--manual", default="exclude")
    max_parallel = _resolve_max_parallel(cfg, platform or "", device_ids)

    strip_options = ["--exclude-level", "--runtime", "--level"]
    if getattr(cfg, "_environment_plan", None):
        strip_options.extend(["--junitxml", "--junit-xml", "--environment-parent-plan"])
    base_args = _base_pytest_argv(session, strip_options=strip_options)
    cwd = session.config.invocation_params.dir

    # ----- Phase 1: Resource (L3 classes + standalone resource functions) -----
    resource_failed = False
    resource_results: list[_ps.JobResult] = []
    if resource_specs:
        jobs = []
        for spec in resource_specs:
            runtime_label = spec.runtime if spec.runtime is not None else "any"
            label = f"{spec.kind} {spec.label} (rt={runtime_label}, dev={spec.device_count})"

            def _build(ids, _spec=spec):
                # Narrow the child to the specific nodeid, not the inherited
                # directory args (examples tests/st). Passing the directories
                # would re-collect every SceneTestCase and run them alongside
                # this job in the same subprocess, which has only this job's
                # allocated devices — e.g. TestL3Group (needs 2) would fail
                # inside TestL3ChildMemory's 1-device subprocess.
                return _resource_child_command(_spec, ids, platform, manual_mode, session.config)

            jobs.append(
                _ps.Job(
                    label=label,
                    device_count=spec.device_count,
                    aligned_devices=spec.aligned_devices,
                    build_cmd=_build,
                    cwd=str(cwd),
                    nodeid=spec.nodeid,
                )
            )

        def _on_done(res):
            tag = "PASS" if res.returncode == 0 else f"FAIL rc={res.returncode}"
            nodeid = res.nodeid or "<unknown>"
            header = f"{res.label} nodeid={nodeid} [{tag} {res.duration_s:.1f}s, devices={res.device_ids}]"
            if res.returncode == 0:
                print(header, flush=True)
                if platform == "wsesim":
                    for path in re.findall(r"WSE DFX: ([^\n]+)", res.output):
                        print(f"WSE DFX: {path}", flush=True)
                return
            spooled = _spool_child_output(nodeid, res.output)
            _emit_group(header, _bounded_child_output(res.output, spooled))
            # Out-of-group summary so a reviewer scanning the collapsed
            # log still sees the failure without having to expand.
            print(
                f"*** FAIL: {nodeid} ({res.label}, devices={res.device_ids}) — expand group above ***",
                flush=True,
            )

        print(
            f"\nResource phase: {len(jobs)} case(s), pool={device_ids}, max_parallel={max_parallel}",
            flush=True,
        )
        try:
            results = _ps.run_jobs(
                jobs,
                device_ids,
                max_parallel=max_parallel,
                fail_fast=fail_fast,
                on_job_done=_on_done,
            )
        except ValueError as e:
            print(f"\n*** Resource phase ABORTED: {e} ***\n", flush=True)
            session.testsfailed = 1
            return True
        resource_results = results
        resource_failed = any(r.returncode != 0 for r in results)
        if resource_failed:
            _emit_resource_failure_summary(results)
        if any(r.returncode == TIMEOUT_EXIT_CODE for r in results):
            print("\n*** Resource phase: TIMED OUT ***\n", flush=True)
            os._exit(TIMEOUT_EXIT_CODE)

        # Fail-fast: stop before L2 phase if any Resource job failed.
        if resource_failed and fail_fast:
            session.testsfailed = 1
            return True

    # ----- Phase 2: L2 per-runtime subprocess -----
    l2_runtimes = _collect_st_runtimes(session.items, level=2)
    l2_failed = False
    # An active pytest-xdist plugin spreads L2 classes across devices. Each
    # worker slices --device 0-7 down to one id in pytest_configure (above),
    # and the session pool reuses a ChipWorker while the runtime, device,
    # SDMA setting and capacity match.
    xdist_active, xdist_options, xdist_workers = _l2_xdist_options(cfg, max_parallel)
    if max_parallel > 1 and not cfg.pluginmanager.hasplugin("xdist") and not cfg.pluginmanager.is_blocked("xdist"):
        print(
            "\n[warning] --max-parallel > 1 but the pytest-xdist plugin is not active; "
            "falling back to serial L2 phase. Install or enable pytest-xdist to use L2 parallelism.\n",
            flush=True,
        )
    for rt in l2_runtimes:
        cmd = base_args + ["--resource-child", "--runtime", rt, "--level", "2"]
        members = (
            [
                item.nodeid
                for item in session.items
                if getattr(getattr(item, "cls", None), "_st_runtime", None) == rt
                and _item_scene_level(item) == SceneTestLevel.CHIP
            ]
            if getattr(cfg, "_environment_plan", None)
            else []
        )
        receipt_args = _test_environments.child_receipt_argv(cfg, members)
        cmd += receipt_args
        if xdist_active:
            cmd += xdist_options
        # Per-runtime sink for the in-process poison guards (issue #1110). Each
        # xdist worker appends the classes it poison-skips; we re-run them in a
        # fresh subprocess after this one exits so they don't silently lose
        # coverage. mkstemp gives an unpredictable, exclusively-created path
        # (this dev box is shared — a predictable /tmp name is exposed to symlink
        # / TOCTOU attacks and pid-recycle collisions); the children just append.
        sink_fd, sink_path = tempfile.mkstemp(prefix="simpler_l2_poison_", suffix=f"_{rt}.jsonl")
        os.close(sink_fd)
        run_env = {**os.environ, _L2_POISON_SINK_ENV: sink_path}
        # L2 subprocesses run serially (one runtime at a time) so we don't
        # need to buffer their stdout — we can stream it directly through
        # the group markers. ``::group::`` on its own line before the run
        # opens the fold; ``::endgroup::`` after closes it.
        label = f"L2 {rt}" + (f" [-n {xdist_workers}]" if xdist_active else "")
        start = time.monotonic()
        print(f"::group::{label}", flush=True)
        result = subprocess.run(cmd, check=False, cwd=cwd, env=run_env)
        duration = time.monotonic() - start
        tag = "PASS" if result.returncode == 0 else f"FAIL rc={result.returncode}"
        print(f"--- L2 {rt}: {tag} {duration:.1f}s ---", flush=True)
        print("::endgroup::", flush=True)

        if result.returncode == TIMEOUT_EXIT_CODE:
            print(f"*** L2 {rt}: TIMED OUT ***", flush=True)
            os._exit(TIMEOUT_EXIT_CODE)

        # Restore coverage for classes the in-process poison guard skipped: a
        # fresh subprocess gets a clean card. Collect strictly from the sink the
        # guards registered, never from "outcome == skipped", so legitimate
        # skips are untouched.
        deferred = _read_l2_poison_sink(sink_path)
        retry_base = base_args
        if deferred and receipt_args:
            retry_base = base_args + _test_environments.retry_receipt_argv(cfg, Path(sink_path), receipt_args[-1])
        try:
            os.unlink(sink_path)
        except FileNotFoundError:
            pass
        if deferred and _l2_poison_retry(retry_base, rt, deferred, cwd) != 0:
            l2_failed = True
            print(f"*** FAIL: L2 {rt} poison-retry — expand group above ***", flush=True)
            if fail_fast:
                break

        if result.returncode != 0:
            l2_failed = True
            print(f"*** FAIL: L2 {rt} — expand group above ***", flush=True)
            if fail_fast:
                break

    if resource_failed:
        _emit_resource_failure_summary(
            resource_results,
            emit_annotations=False,
            heading="Resource phase failed recap",
        )
    phases_failed = resource_failed or l2_failed

    # ----- Phase 3: everything the first two phases do not claim -----
    # Neither phase runs an item by walking ``session.items``: Resource matches
    # a device_count marker, L2 matches a SceneTestCase runtime. An item that
    # is neither — a plain ``requires_hardware`` function, say — belongs to no
    # phase, and running it here is what keeps "selected" and "run" the same
    # set. This process has only forked subprocesses up to this point, so it is
    # the clean one; anything needing its own is a Resource job by marker.
    #
    # It runs last so an earlier phase's recap is already on the log when a
    # stop or a maxfail raises out of this loop and skips everything below.
    leftover = _collect_unclaimed_items(session.items, resource_specs, l2_runtimes)
    leftover_failed = False
    if leftover and not (phases_failed and fail_fast):
        print(f"\nLeftover phase: {len(leftover)} item(s) in this process", flush=True)
        before = session.testsfailed
        try:
            for index, item in enumerate(leftover):
                nextitem = leftover[index + 1] if index + 1 < len(leftover) else None
                item.config.hook.pytest_runtest_protocol(item=item, nextitem=nextitem)
                # Both conditions raise in pytest's own loop, and the exit
                # status is the only thing that reports a stop: it leaves the
                # remaining items unrun with nothing failed to deduce it from.
                if session.shouldfail:
                    raise session.Failed(session.shouldfail)
                if session.shouldstop:
                    raise session.Interrupted(session.shouldstop)
        finally:
            leftover_failed = session.testsfailed > before

    failed = phases_failed or leftover_failed
    session.testsfailed = 1 if failed else 0
    if not failed:
        session.testscollected = sum(1 for _ in session.items)
    return True  # returning True prevents default runtestloop


def pytest_sessionstart(session):
    _test_environments.configure_result_output(session.config)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_collection_finish(session):
    if session.config.getoption("--environment-parent-plan", default=None):
        for name in ("lfplugin", "nfplugin"):
            plugin = session.config.pluginmanager.get_plugin(name)
            if plugin is not None:
                session.config.pluginmanager.unregister(plugin)
    yield
    _test_environments.prepare_session(session)


def _dispatch_direct_environment(session, devices, count):
    """Partition direct tests without changing their execution or receipt format."""
    cfg = session.config
    plan, _ = session._test_environment_receipt
    base = _base_pytest_argv(
        session,
        strip_options=[
            "--device",
            "-d",
            "--max-parallel",
            "--junitxml",
            "--junit-xml",
            "--basetemp",
            "--environment-parent-plan",
        ],
    )
    paths = []
    jobs = []
    stream_output = cfg.getoption("capture", default="fd") in {"no", "tee-sys"}
    shard_root = Path(tempfile.mkdtemp(prefix=f"{plan.stem}-shards-", dir=plan.parent))
    for index in range(count):
        members = [item.nodeid for item in session.items[index::count]]
        directory = shard_root / f"shard-{index}"
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / "results.xml"
        result.unlink(missing_ok=True)
        paths.append((result, members))
        label = f"framework shard {index} ({len(members)} cases)"

        def build(ids, *, _members=members, _directory=directory, _result=result):
            options = [
                "--device",
                str(ids[0]),
                "--max-parallel",
                "1",
                "--environment-parent-plan",
                str(plan),
                "--basetemp",
                str(_directory / "pytest"),
                "--junitxml",
                str(_result),
            ]
            options.extend(f"--environment-shard-case={nodeid}" for nodeid in _members)
            command = list(base)
            separator = command.index("--") if "--" in command else len(command)
            command[separator:separator] = options
            return command

        jobs.append(
            _ps.Job(
                label=label,
                device_count=1,
                build_cmd=build,
                cwd=str(cfg.invocation_params.dir),
                isolated_process_group=True,
                output_path=str(directory / "pytest.log"),
            )
        )

    def completed(result):
        print(f"[framework] {result.label}: rc={result.returncode}; devices={result.device_ids}", flush=True)
        if result.returncode and not stream_output:
            print(result.output, flush=True)

    session._direct_environment_results = paths
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum, _frame):
        state = _ps._active_state
        if state is not None:
            _ps._terminate_all(state)
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        results = _ps.run_jobs(jobs, devices, max_parallel=count, on_job_done=completed, stream_output=stream_output)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    session.testsfailed = sum(result.returncode != 0 for result in results)
    return True


def pytest_runtestloop(session):
    """Dispatch Resource + L2 + leftover phases unless this is a child run."""
    level_filter = session.config.getoption("--level")

    # Selection flags do not identify a child: an outer run may be narrowed to
    # the same runtime, level, or nodeid as a job it still needs to dispatch.
    if session.config.getoption("--resource-child"):
        return

    # Collect-only never executes items.
    if session.config.getoption("--collect-only", default=False):
        return

    # If there are no items, nothing to orchestrate.
    if not session.items:
        return

    if session.config.getoption("--test-environment", default="default") == "torch_npu":
        if session.config.getoption("--environment-parent-plan", default=None):
            return
        devices = _parse_device_range(session.config.getoption("--device"))
        limit = _resolve_max_parallel(session.config, session.config.getoption("--platform") or "", devices)
        logging_plugin = session.config.pluginmanager.get_plugin("logging-plugin")
        if (
            session.config.getoption("usepdb", default=False)
            or session.config.getoption("trace", default=False)
            or session.config.getoption("maxfail", default=0)
            or session.config.getoption("stepwise", default=False)
            or (logging_plugin is not None and logging_plugin.log_file_handler.baseFilename != os.devnull)
        ):
            return
        count = min(len(devices), limit, len(session.items))
        if count > 1:
            return _dispatch_direct_environment(session, devices, count)

    # If only L2 items exist in a single runtime and no resource-dispatched
    # jobs (L3 classes or standalone resource functions) are collected, the
    # dispatcher would reduce to a single L2 subprocess — not worth the
    # fork overhead vs. letting pytest run directly. Skip dispatching in
    # that trivial case. Collect the specs once and hand them to the
    # dispatcher to avoid walking ``session.items`` twice.
    level_filter_explicit = level_filter is not None
    platform = session.config.getoption("--platform")
    manual_mode = session.config.getoption("--manual", default="exclude")
    runtimes_all = _collect_st_runtimes(session.items)
    resource_specs = _collect_resource_jobs(session.items, platform, manual_mode)
    if not resource_specs and len(runtimes_all) <= 1 and not level_filter_explicit:
        return

    return _dispatch_test_phases(session, resource_specs)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    """Drop session-lifetime nanobind references before interpreter shutdown.

    ``simpler_setup.scene_test._compile_cache`` accumulates one
    ``ChipCallable`` per ``SceneTestCase`` compiled during the run. At
    interpreter exit the order in which Python clears module globals
    versus the nanobind module destructor is undefined, which on macOS
    surfaces as ``nanobind: leaked N instances of type
    _task_interface.ChipCallable`` on stderr. Clearing the cache here
    (session scope ends after every fixture teardown, including the L2
    worker pool) lets those instances die while nanobind is still
    available.
    """
    _test_environments.update_direct_cache(session)
    clear_compile_cache()
    yield
    _test_environments.finish_session(session)


# ---------------------------------------------------------------------------
# L2 worker-pool generation rotation and self-healing
#
# The L2 pool reuses a ChipWorker while the runtime, device, SDMA setting
# and capacity match. A single device-runtime error (an AICore
# op-timeout reaped by STARS, or a kernel-launch failure) poisons the shared
# ACL/device context: every later test on that worker then fails at
# ``halResMap`` (rc=62) / ``rtMalloc`` (507899) — one failure cascades into the
# whole worker's remaining tests. An a2a3 Worker that has attempted an SDMA
# dispatch has a second, non-error terminal condition for pooling:
# CANN does not expose a fence proving its remote channels fully retired, so it
# must be closed/reset before an ordinary or fault-injection class can reuse the
# physical device. The Worker records actual SDMA dispatch attempts; merely
# registering an unused SDMA callable does not rotate the pool.
#
# The driver-side guard (``DeviceRunner::run`` fail-fast on
# ``device_unusable_``) keeps that cascade from wedging. Fatal onboard teardown
# force-resets the exclusively allocated card with ``aclrtResetDeviceForce``
# and probes the new device generation before confirming recovery. A successful
# reset lets the next Worker initialize in the same process; an unconfirmed
# reset or failed rebuild marks the runtime in ``_l2_poisoned`` and falls back
# to a fresh-process retry. For runtime failures, the hook below preserves the
# setup/call exception text and the ``st_worker`` finalizer uses the retirement
# classifier below to decide whether the pooled Worker can be reused. Exception
# wording is therefore part of that decision input, not merely diagnostic.
# Golden mismatches and ordinary assertions leave a non-SDMA Worker reusable.
# ---------------------------------------------------------------------------

# Plain attribute name on the test item — NOT pytest.StashKey()/item.stash,
# which are pytest>=7.0 only; the test extra pins `pytest>=6.0`, and StashKey
# at import time would AttributeError on pytest 6.x.
_ST_CALL_EXCINFO = "_st_call_excinfo"


# hookwrapper (not the 8.0+ `wrapper=True`) so this works across the whole
# declared pytest range (test extra pins only `pytest>=6.0`). We stash
# call.excinfo before the L2 fixture finalizes.
@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    if call.when == "call":
        for index, (key, _) in enumerate(item.user_properties):
            if key == "simpler_executed":
                item.user_properties[index] = (key, "true")
    outcome = yield
    report = outcome.get_result()
    if item.config.getoption("--require-direct-mpi") and item.get_closest_marker("direct_mpi"):
        expected_failure = hasattr(report, "wasxfail")
        allowed_skip = False
        if report.skipped and not expected_failure and call.excinfo is not None:
            reason = _test_coverage.declared_skip_reason(
                item, item.config.getoption("--platform"), item.config.getoption("--test-environment")
            )
            allowed_skip = isinstance(call.excinfo.value, pytest.skip.Exception) and str(call.excinfo.value) == reason
        if (report.skipped or expected_failure) and not allowed_skip:
            reason = report.wasxfail if expected_failure else report.longrepr
            if expected_failure:
                del report.wasxfail
            report.outcome = "failed"
            report.longrepr = f"Required Direct MPI test did not run successfully: {report.nodeid}: {reason}"
    # A fixture that depends on st_worker may dispatch during setup. Preserve
    # that error before st_worker's teardown finalizer decides whether its
    # Worker can return to the session pool; its retirement decision consumes
    # this exception text through the classifier below.
    if call.when in {"setup", "call"} and call.excinfo is not None:
        setattr(item, _ST_CALL_EXCINFO, call.excinfo)


# Code-bearing native/init failures retire a Worker only when the code identifies
# a sticky device/ACL context. Matching every "<op> failed with code" message
# would also catch ordinary run failures and turn them into spurious rebuilds.
# This code allowlist is separate from the retirement markers below, which
# identify a non-reusable Worker independently of the originating status code:
#   207001 ACL_ERROR_RT_MEMORY_ALLOCATION  (the CI cascade trigger)
#   507000 ACL_ERROR_RT_INTERNAL_ERROR  (a5 op-timeout at AICPU stream sync)
#   507015 ACL_ERROR_RT_AICORE_EXCEPTION
#   507018 ACL_ERROR_RT_AICPU_EXCEPTION
#   507046 ACL_ERROR_RT_STREAM_SYNC_TIMEOUT
#   507899 sticky-error rtMalloc / rtStreamCreate on the poisoned context
#    -1000 PTO_RUNTIME_ERR_INTERNAL — the host-side generic failure, which the a5
#          DeviceRunner fail-fast ("marked unusable; refusing to run") reports and
#          which also catches a poisoned card whose CANN code an intermediate
#          layer flattened. It is the whole host band's floor, so it is the one
#          entry here that is deliberately wider than a single mechanism.
# The names above are CANN's own (acl/error_codes/rt_error_codes.h); what each one
# means and how to chase it is in docs/troubleshooting/device-error-codes.md, and the
# host log now prints that meaning next to the code. -1000 and below is the
# host-side band (PTO_RUNTIME_ERR_* in src/common/worker/runtime_c_api.h);
# -1..-999 are device-latched codes and must NOT be listed here — a latched
# SCOPE_DEADLOCK (-1) is an orchestration bug, not a poisoned device, and
# treating it as poison is exactly the spurious rebuild this filter avoids.
# Worker surfaces these as phase-specific "*_native_run failed with code <N>"
# messages or "simpler_init failed with code <N>" — never as an AssertionError,
# so golden mismatches are already excluded.
_DEVICE_POISON_CODES = frozenset({207001, 507000, 507015, 507018, 507046, 507899, -1000})
_DEVICE_ERROR_CODE_RE = re.compile(
    r"(?:(?:prepare|launch|poll|finalize)_native_run|simpler_init) failed with code (-?\d+)\b"
)
_L2_WORKER_RETIREMENT_MARKERS = (
    "device is quarantined after a prior Worker could not confirm reset",
    "device is already owned by another live ChipWorker in this process",
    "device reset was not confirmed, so this process quarantined the device",
    "cleanup could not confirm device reset, so this process quarantined the device",
    # Poll and finalize failures poison the chip run lane independently of their
    # runtime status code. A poisoned lane rejects every later submit on the same
    # Worker.
    "poll_native_run failed with code",
    "finalize_native_run failed with code",
    "chip run lane is poisoned",
)


class _L2WorkerPool(dict):
    """Reusable Workers plus closed-terminal Workers retained for safe cleanup.

    A Worker is removed from the reusable mapping before close, but a close
    failure can be the retryable active-operation drain path. Keep a strong
    reference in ``retired`` so GC cannot jump directly to the C++ destructor
    and bypass Python's drain fence; session teardown retries it once.
    """

    def __init__(self):
        super().__init__()
        self.retired: list[object] = []

    def _close_worker(self, worker):
        try:
            worker.close()
        except BaseException:  # noqa: BLE001
            self.retired.append(worker)
            raise

    def retire(self, key):
        worker = self.pop(key, None)
        if worker is not None:
            self._close_worker(worker)

    def retire_device(self, device_id, poisoned_runtimes):
        if any(getattr(worker, "_st_device_id", None) == device_id for worker in self.retired):
            raise RuntimeError(f"L2 Worker cleanup is retained for device {device_id}; refusing another initialization")
        for key in list(self):
            if key[1] != device_id:
                continue
            try:
                self.retire(key)
            except BaseException:
                poisoned_runtimes.add(key[0])
                raise

    @contextmanager
    def isolated(self, platform, runtime, device_pool, poisoned_runtimes, *, capacity=()):
        """Fresh private tables with a device lifetime that cannot overlap the pool."""
        ids = device_pool.allocate(1)
        if not ids:
            pytest.fail("no devices available for isolated L2 worker")
        try:
            self.retire_device(ids[0], poisoned_runtimes)
            from simpler.worker import Worker  # noqa: PLC0415

            from simpler_setup.scene_test import _worker_init_options  # noqa: PLC0415

            worker = Worker(level=2, device_id=ids[0], platform=platform, runtime=runtime)
            worker._st_device_id = ids[0]
            try:
                worker.init(**_worker_init_options(capacity))
                yield worker
            except BaseException as original_error:
                try:
                    self._close_worker(worker)
                except BaseException as cleanup_error:
                    raise original_error from cleanup_error
                raise
            else:
                self._close_worker(worker)
        finally:
            device_pool.release(ids)


# A final session-teardown close can still fail (for example an operation that
# never drained). Retain such terminal objects until interpreter/process exit;
# recreating or dropping them early would be less safe than an intentional
# process-lifetime leak.
_L2_TERMINAL_RETAINED_WORKERS: list[object] = []


def _requires_l2_worker_retirement_msg(msg: str) -> bool:
    match = _DEVICE_ERROR_CODE_RE.search(msg)
    return (match is not None and int(match.group(1)) in _DEVICE_POISON_CODES) or any(
        marker in msg for marker in _L2_WORKER_RETIREMENT_MARKERS
    )


def _requires_l2_worker_retirement(excinfo) -> bool:
    if excinfo is None or not issubclass(excinfo.type, RuntimeError):
        return False
    return _requires_l2_worker_retirement_msg(str(excinfo.value))


def _register_l2_pool_recycle(request, pool, key, poisoned_runtimes):
    """Drop + close a pooled L2 Worker after a terminal runtime/lane error.

    Recycling prevents a poisoned-context or poisoned-lane cascade. A passing
    test and a non-terminal failure (golden mismatch, assertion) keep the Worker
    pooled.

    NOTE: an AICore op-timeout poisons the device context. `DeviceRunner::
    finalize()` force-resets the card (`aclrtResetDeviceForce`, per-card safe
    under the exclusive task-submit lock), so the rebuilt Worker.init normally
    lands on a clean card and the next test runs. Force-reset fires when
    `device_unusable_` was set by the runner's launch/sync error paths. If the
    rebuild still fails (for example rtStreamCreate returns 507899),
    and the st_worker L2 branch falls back to skipping the rest of the runtime
    (see _l2_poisoned). The dispatcher re-runs those poison-skipped classes in a
    fresh subprocess (= clean card) so they keep coverage — see
    _register_l2_poison_skip / issue #1110. Either way one device error stops
    cascading into a worker-wide storm of confusing 507899 failures."""

    def _recycle():
        worker = pool.get(key)
        if worker is None:
            return
        retirement_required = _requires_l2_worker_retirement(getattr(request.node, _ST_CALL_EXCINFO, None))
        if not retirement_required:
            return
        try:
            pool.retire(key)
        except Exception:  # noqa: BLE001
            poisoned_runtimes.add(key[0])

    request.addfinalizer(_recycle)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def device_pool(request):
    """Session-scoped device pool parsed from --device."""
    global _device_pool  # noqa: PLW0603
    if _device_pool is None:
        raw = request.config.getoption("--device")
        _device_pool = DevicePool(_parse_device_range(raw))
    return _device_pool


@pytest.fixture(scope="session")
def st_platform(request):
    """Platform from --platform CLI flag."""
    p = request.config.getoption("--platform")
    if not p:
        pytest.skip("--platform required for ST tests")
    return p


@pytest.fixture(scope="session")
def require_mpi():
    """Return a matching launcher, with optional native and Worker.init requirements."""

    @cache
    def require(*, native: bool = False, default_mpich: bool = False) -> str:
        from simpler.mpi_direct_runtime import _import_mpi, _native_progress_type  # noqa: PLC0415
        from simpler.mpi_direct_supervisor import _detect_launcher_family, _mpi_vendor_family  # noqa: PLC0415

        launcher = shutil.which("mpirun")
        if launcher is None:
            pytest.skip("Direct MPI requires mpirun on PATH")
        assert launcher is not None
        try:
            mpi = _import_mpi()
            vendor = mpi.get_vendor()[0]
            if _detect_launcher_family(launcher) != _mpi_vendor_family(vendor):
                raise RuntimeError(f"MPI launcher does not match mpi4py vendor {vendor}")
            if default_mpich and (sys.platform != "linux" or vendor != "MPICH"):
                raise RuntimeError("The default Direct MPI launch path requires Linux with MPICH")
            if native and _native_progress_type().library_version().strip() != mpi.Get_library_version().strip():
                raise RuntimeError("Simpler and mpi4py must use the same MPI library")
        except (OSError, RuntimeError) as exc:
            pytest.skip(f"Direct MPI prerequisites unavailable: {exc}")
        return launcher

    return require


@pytest.fixture
def network1_mpi():
    local_ip = os.environ.get("NETWORK1_LOCAL_IP")
    rank_python = os.environ.get("NETWORK1_MPI_PYTHON")
    if not local_ip or not rank_python:
        pytest.skip("NETWORK1_LOCAL_IP and NETWORK1_MPI_PYTHON are required for Direct MPI Network1 tests")
    return local_ip, rank_python


@pytest.fixture(scope="session")
def st_network1_peer():
    """Network1 endpoint and remote device pool from the network1 runner environment."""
    endpoint = os.environ.get("NETWORK1_REMOTE_ENDPOINT", "")
    if not endpoint:
        pytest.skip("NETWORK1_REMOTE_ENDPOINT is required for network1 tests")
    remote_devices = os.environ.get("NETWORK1_REMOTE_DEVICES", "")
    if not remote_devices:
        pytest.skip("NETWORK1_REMOTE_DEVICES is required for network1 tests")
    try:
        session_timeout_s = float(os.environ.get("NETWORK1_L3_SESSION_TIMEOUT_S", "120"))
    except ValueError as e:
        pytest.fail(f"NETWORK1_L3_SESSION_TIMEOUT_S must be a float: {e}")
    # The remote peer connects back to the parent session runner.
    return Network1Peer(
        endpoint=endpoint,
        remote_device_ids=tuple(_parse_device_range(remote_devices)),
        session_timeout_s=session_timeout_s,
        session_listen_host=os.environ.get("NETWORK1_L3_SESSION_LISTEN_HOST", "0.0.0.0"),  # noqa: S104
    )


@pytest.fixture()
def st_network1_remote_device_ids(request, st_network1_peer):
    """Allocate remote device IDs from the network1 peer's default device pool.

    Every network1 test gets the same leading slice, so this is collision-free only
    while the network1 job serializes the sweep with ``--max-parallel 1``.
    """
    marker = request.node.get_closest_marker("network1_remote_device_count")
    n = marker.args[0] if marker else 1
    if n > len(st_network1_peer.remote_device_ids):
        available = len(st_network1_peer.remote_device_ids)
        pytest.fail(f"need {n} remote devices but NETWORK1_REMOTE_DEVICES only has {available} entries")
    return list(st_network1_peer.remote_device_ids[:n])


@pytest.fixture()
def st_network1_logs(request, monkeypatch):
    """Per-test parent log directory for network1 scene tests."""
    if _item_scene_level(request.node) != SceneTestLevel.NETWORK1:
        pytest.fail("st_network1_logs requires SceneTestLevel.NETWORK1")
    run_dir = os.environ.get("RUN_DIR", "")
    if not run_dir:
        if not os.environ.get("NETWORK1_REMOTE_ENDPOINT") or not os.environ.get("NETWORK1_REMOTE_DEVICES"):
            pytest.skip("network1 runner environment is required for network1 tests")
        pytest.fail("RUN_DIR is required for network1 tests")
    machine = os.environ.get("NETWORK1_MACHINE", "parent")
    nodeid = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)
    log_path = os.path.join(run_dir, "pytest", f"parent-{machine}", "ascend", nodeid)
    os.makedirs(log_path, exist_ok=True)
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", log_path)
    return log_path


@pytest.fixture(scope="session")
def _l2_worker_pool(request, st_platform):
    """Session-scoped L2 worker pool keyed by (runtime, device_id).

    Under xdist, each worker process owns one device (slicing done in
    pytest_configure), so this pool typically ends up with one entry per
    runtime. Tests on the same worker that share a runtime reuse the same
    ``ChipWorker`` — amortizing the init cost (three dlopens + device
    acquire) over every class on that device.
    """
    pool = _L2WorkerPool()
    yield pool
    # Session teardown: close every Worker we minted.
    workers = list(pool.values()) + pool.retired
    pool.clear()
    pool.retired.clear()
    for w in workers:
        try:
            w.close()
        except Exception:  # noqa: BLE001
            _L2_TERMINAL_RETAINED_WORKERS.append(w)


_L2_POISON_SINK_ENV = "SIMPLER_L2_POISON_SINK"


def _register_l2_poison_skip(node):
    """Record a poison-skipped L2 class so the dispatcher can re-run it in a
    fresh subprocess (= clean card), restoring coverage the in-process skip
    would otherwise drop (issue #1110).

    Called from the *two* ``st_worker`` poison guards only — legitimate skips
    (``@pytest.mark.skip``, platform-required, ``requires SceneTestCase``,
    ``No cases matched``) never reach this sink and so are never retried. The
    record is a class selector (``ClassName::``) so the dispatcher reselects
    every capacity group for that class.

    The sink is a per-runtime JSONL file shared across the xdist-worker → L2
    subprocess → dispatcher process boundaries; ``O_APPEND`` makes concurrent
    worker writes atomic. No-op when the env var is unset (a direct ``pytest``
    run not under the dispatcher) — registration is then simply skipped.

    Best-effort: this runs immediately before an intended ``pytest.skip`` in the
    poison guards, so an I/O failure here must not raise — that would convert
    the skip into a setup ERROR. A failed write only costs the coverage retry
    (the class is not re-run in a fresh process), which is no worse than the
    pre-#1110 behavior; we warn so the dropped retry is diagnosable."""
    sink = os.environ.get(_L2_POISON_SINK_ENV)
    if not sink:
        return
    cls = getattr(node, "cls", None)
    if cls is None:
        return
    record = json.dumps({"selector": f"{cls.__name__}::", "nodeid": node.nodeid})
    try:
        fd = os.open(sink, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, (record + "\n").encode())
        finally:
            os.close(fd)
    except OSError as e:
        print(
            f"*** WARN: could not register L2 poison-skip for {cls.__name__} "
            f"(sink write failed: {e}); class will not be retried ***",
            flush=True,
        )


def _read_l2_poison_sink(path):
    """Read poison-skipped class selectors from the sink, deduped and
    order-preserved (both poison guards may register the same class)."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
    except FileNotFoundError:
        return []
    selectors = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            sel = json.loads(line).get("selector")
        except json.JSONDecodeError:
            continue
        if sel:
            selectors.append(sel)
    return list(dict.fromkeys(selectors))


def _l2_poison_retry(base_args, rt, selectors, cwd):
    """Re-run poison-skipped L2 classes for ``rt`` in a fresh subprocess.

    A new process gets a clean card — the op-timeout poison does not survive a
    process exit — so classes the in-process skip dropped get real coverage
    (issue #1110), independent of whether the in-place force-reset recovery
    worked. Runs *without* the sink env so a retried class that itself
    re-poisons is not collected again: this is a single bounded pass, not a
    recursive loop. Returns the subprocess return code."""
    cmd = base_args + ["--resource-child", "--runtime", rt, "--level", "2"]
    for sel in selectors:
        cmd += ["--case", sel]
    env = {k: v for k, v in os.environ.items() if k != _L2_POISON_SINK_ENV}
    label = f"L2 {rt} poison-retry ({len(selectors)} class(es), fresh process)"
    print(f"::group::{label}", flush=True)
    result = subprocess.run(cmd, check=False, cwd=cwd, env=env)
    tag = "PASS" if result.returncode == 0 else f"FAIL rc={result.returncode}"
    print(f"--- {label}: {tag} ---", flush=True)
    print("::endgroup::", flush=True)
    return result.returncode


@pytest.fixture(scope="session")
def _l2_poisoned():
    """Runtimes whose L2 device context was poisoned by a device-runtime error
    and could not be re-initialized in this process. ``st_worker`` skips
    remaining tests for a poisoned runtime instead of letting them fail with
    confusing 507899 cascades. Lives for the xdist worker process; only a fresh
    process (process exit fully releases the device) recovers — which is exactly
    how the standalone phase + a new xdist worker get a clean device."""
    return set()


def pytest_generate_tests(metafunc):
    """Use one invocation per selected capacity when a scene mixes Worker sizes."""
    cls = metafunc.cls
    fixture = next((name for name in ("_isolated_l2_worker", "st_worker") if name in metafunc.fixturenames), None)
    if fixture is None or cls is None or not hasattr(cls, "_st_runtime"):
        return
    platform = metafunc.config.getoption("--platform")
    if not platform:
        return
    from simpler_setup.scene_test import _case_runtime_capacity  # noqa: PLC0415

    if len({_case_runtime_capacity(cls, case, platform) for case in getattr(cls, "CASES", ())}) <= 1:
        return
    request = SimpleNamespace(node=metafunc.definition, config=metafunc.config)
    selected = cls()._matching_cases(platform, request)
    capacities = list(dict.fromkeys(_case_runtime_capacity(cls, case, platform) for case in selected))
    if capacities:
        metafunc.parametrize(fixture, capacities, indirect=True)


def _scene_capacity(request, cls, platform):
    from simpler_setup.scene_test import _case_runtime_capacity  # noqa: PLC0415

    if hasattr(request, "param"):
        return request.param
    cases = getattr(cls, "CASES", ())
    return _case_runtime_capacity(cls, cases[0], platform) if cases else ()


@pytest.fixture(scope="class")
def _isolated_l2_worker(request, st_platform, device_pool, _l2_worker_pool, _l2_poisoned):
    """Class-owned L2 Worker with empty tables, disjoint from pooled lifetimes."""
    cls = request.node.cls
    if cls is None or not hasattr(cls, "_st_runtime"):
        pytest.skip("isolated st_worker requires a SceneTestCase subclass")
    with _l2_worker_pool.isolated(
        st_platform, cls._st_runtime, device_pool, _l2_poisoned, capacity=_scene_capacity(request, cls, st_platform)
    ) as worker:
        yield worker


@pytest.fixture()
def st_worker(request, st_platform, device_pool, _l2_worker_pool, _l2_poisoned):  # noqa: PLR0912
    """Per-test Worker.

    L2: session-scoped, reused for matching runtime, device, SDMA and capacity.
    L3: per-test (registers sub-callables at init, can't be reused).
    """
    cls = request.node.cls
    if cls is None or not hasattr(cls, "_st_level"):
        pytest.skip("st_worker requires SceneTestCase")

    level = cls._st_level
    runtime = cls._st_runtime
    from simpler_setup.scene_test import _class_wants_sdma, _scene_l2_transport, _worker_init_options  # noqa: PLC0415

    wants_sdma = _class_wants_sdma(cls)
    capacity = _scene_capacity(request, cls, st_platform)

    if level == 2:
        # A prior test on this runtime poisoned the device and the rebuild below
        # could not re-init it in-process (a5 op-timeout: rtStreamCreate 507899).
        # Skip the rest for this runtime so one device error stops cascading —
        # the triggering failure is already reported; a fresh worker process is
        # the only real recovery.
        if runtime in _l2_poisoned:
            _register_l2_poison_skip(request.node)
            pytest.skip(
                f"L2 device context for runtime '{runtime}' was poisoned by an earlier device-runtime error on "
                f"this worker process and cannot be re-initialized in-process; skipping to avoid a misleading "
                f"507899 cascade (a fresh worker process recovers)."
            )

        # L2 share: reuse a Worker with matching runtime and capacity in the
        # current process. Under xdist, each worker process is sliced to a
        # single device so there's at most one matching entry. On first call
        # we allocate a device from the pool and immediately release it back —
        # the pool is a process-scoped counter for other fixtures (e.g.
        # st_device_ids) that also draw from it; retaining the id would drain
        # the pool and break any non-st_worker test that runs afterward on the
        # same xdist worker.
        # The SDMA capability is part of the Worker's identity, not a per-run
        # option: an enable_sdma Worker holds 48 STARS streams for its whole
        # life, so it must never be handed to a test that did not ask for them,
        # nor a plain Worker to one that did. It therefore takes a slot in the
        # pool key and gates reuse. Ordering puts every sdma test after the
        # rest, so the swap happens once, at the end.
        for (rt, dev_id, pooled_sdma), existing in _l2_worker_pool.items():
            if rt == runtime and pooled_sdma == wants_sdma and existing._st_runtime_capacity == capacity:
                _register_l2_pool_recycle(request, _l2_worker_pool, (rt, dev_id, pooled_sdma), _l2_poisoned)
                yield existing
                return

        ids = device_pool.allocate(1)
        if not ids:
            pytest.fail(f"no devices available in --device pool (requested 1, pool has {len(device_pool._available)})")
        dev_id = ids[0]
        device_pool.release(ids)
        key = (runtime, dev_id, wants_sdma)

        # A dedicated scene fixture can have used the same physical device.
        # Both fixture paths retire through the pool's existing close authority.
        _l2_worker_pool.retire_device(dev_id, _l2_poisoned)

        from simpler.worker import Worker  # noqa: PLC0415

        w = Worker(level=2, device_id=dev_id, platform=st_platform, runtime=runtime, enable_sdma=wants_sdma)
        w._st_device_id = dev_id
        w._st_runtime_capacity = capacity
        # First rebuild after a poison-and-heal lands here. On arches where the
        # device re-inits cleanly this just works; on a5 the op-timeout poison
        # survives close()+reset, so Worker.init raises a device-runtime error —
        # mark the runtime poisoned and skip (this test and every later one for
        # the runtime) instead of surfacing a raw 507899 setup ERROR.
        try:
            w.init(**_worker_init_options(capacity))
        except RuntimeError as e:
            if _requires_l2_worker_retirement_msg(str(e)):
                _l2_poisoned.add(runtime)
                _register_l2_poison_skip(request.node)
                try:
                    w.close()
                except Exception:  # noqa: BLE001
                    pass
                pytest.skip(
                    f"L2 Worker.init for runtime '{runtime}' failed with a device-runtime error ({e}); the device "
                    f"context is not recoverable in-process after an earlier AICore error — skipping remaining "
                    f"'{runtime}' L2 tests (a fresh worker process recovers)."
                )
            raise
        _l2_worker_pool[key] = w
        _register_l2_pool_recycle(request, _l2_worker_pool, key, _l2_poisoned)
        yield w
        # No close here on success — the pool handles teardown at session end.
        # On a device-runtime failure, the finalizer registered above closes
        # this Worker and drops it from the pool so the next test rebuilds.

    elif level == 3:
        transport = _scene_l2_transport(cls, st_platform)
        if transport is None:
            request.getfixturevalue("require_mpi")(native=True, default_mpich=True)
        max_devices = max((c.get("config", {}).get("device_count", 1) for c in cls.CASES), default=1)
        max_subs = max((c.get("config", {}).get("num_sub_workers", 0) for c in cls.CASES), default=0)
        ids = device_pool.allocate(max_devices)
        if not ids:
            pytest.fail(
                f"need {max_devices} devices but --device pool has {len(device_pool._available)}; widen --device range"
            )
        from simpler.worker import Worker  # noqa: PLC0415

        # Cross-run retention is opt-in per class, because it changes when a
        # diagnostic file exists: with it on, `run()` returning no longer
        # implies the artifact is written and `flush_diagnostics()` is the
        # barrier. Default False leaves every existing case unchanged.
        with ExitStack() as cleanup:
            cleanup.callback(device_pool.release, ids)
            w = Worker(
                level=3,
                l2_transport=transport,
                device_ids=ids,
                num_sub_workers=max_subs,
                platform=st_platform,
                runtime=runtime,
                enable_sdma=wants_sdma,
                collect_across_runs=getattr(cls, "_st_collect_across_runs", False),
            )
            cleanup.callback(w.close)
            w._st_device_id = ids[0]  # expose primary device to test_run for profiling snapshots

            # Register SubCallable entries from cls.CALLABLE
            sub_handles = {}
            chip_handles = {}
            for entry in cls.CALLABLE.get("callables", []):
                if "callable" in entry:
                    handle = w.register(entry["callable"])
                    sub_handles[entry["name"]] = handle
                elif "orchestration" in entry:
                    name = entry["name"]
                    chip = cls._compile_l3_chip_callable(st_platform, entry)
                    handle = w.register(chip)
                    chip_handles[name] = handle
                    chip_handles[f"{name}_sig"] = entry["orchestration"].get("signature", [])
            cls._st_sub_handles = sub_handles
            cls._st_chip_handles = chip_handles

            w.init(**_worker_init_options(capacity))
            yield w


@pytest.fixture()
def st_device_ids(request, device_pool, _l2_worker_pool):
    """Allocate device IDs. Use @pytest.mark.device_count(n) to request multiple."""
    marker = request.node.get_closest_marker("device_count")
    n = int(marker.args[0]) if marker and marker.args else 1
    aligned = marker.kwargs.get("aligned", False) if marker else False
    ids = device_pool.allocate(n, aligned=aligned)
    if not ids:
        pytest.fail(f"need {n} aligned devices" if aligned else f"need {n} devices")
    # Standalone/manual Worker tests can be selected into the same direct
    # pytest process as SceneTestCase classes. A pooled ChipWorker owns the
    # physical device, so retire it before handing that id to an independent
    # fixture (normal CI dispatch already separates these phases/processes).
    try:
        for key in list(_l2_worker_pool):
            if key[1] in ids:
                _l2_worker_pool.retire(key)
        yield ids
    finally:
        device_pool.release(ids)
