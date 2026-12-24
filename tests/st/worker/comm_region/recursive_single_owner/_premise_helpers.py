# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Readers and record lines for one zombie-window observation.

The chip pid is observed through /proc/<pid>/status. A missing path is reported
as gone and is not treated as a successful exit. Window counters use notify
and test. Release, close, and data-plane results are printed, not asserted.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from simpler.comm_provider import _posix_token_from_descriptor
from simpler.comm_region import NotifyOp, WaitCmp

from tests.st.worker.comm_region.recursive_single_owner._cross_run_helpers import _PAYLOAD_BYTES
from tests.st.worker.comm_region.recursive_single_owner._helpers import LOGGER

_PROC_STATE_GONE = "gone"
_PROC_STATE_UNREADABLE = "unreadable"
_PROC_STATE_POLL_LIMIT = 1800
_PROC_STATE_POLL_INTERVAL_S = 0.1

_HBM_STABLE_LIMIT_S = 120.0
_HBM_POLL_INTERVAL_S = 1.0
_HBM_COMMAND_TIMEOUT_S = 30.0

# Keep the probe beyond the channel header and both tensor buffers.
_PATTERN_OFFSET = _PAYLOAD_BYTES
_PATTERN_P1 = b"premise-pattern-p1-0123456789abcdef"
_PATTERN_P2 = b"premise-pattern-p2-fedcba9876543210"
_PREMISE_PAYLOAD_BYTES = _PATTERN_OFFSET + max(len(_PATTERN_P1), len(_PATTERN_P2))
_COUNTER_OFFSET = 0
_COUNTER_VALUE = 91

_EXIT_STATUS_RE = re.compile(r"exit_status=\d+")
_SIGNAL_RE = re.compile(r"signal=\d+")
_DEVICE_HEADER_RE = re.compile(r"^\|\s*(\d+)\s+\|")
_USAGE_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

_RECORD_FIELDS = (
    "platform",
    "mechanism",
    "chip_pid",
    "state_first",
    "state_polls",
    "state_poll_limit",
    "verdict",
    "verdict_reason",
    "region_state",
    "close_called_before_readings",
    "provider_resource_id",
    "shm_payload_name",
    "shm_payload_in_window",
    "shm_counter_name",
    "shm_counter_in_window",
    "teardown_exit",
    "scope_entered",
    "state_on_scope_entry",
    "q12_started",
    "q12_completed",
    "q12_skip_reason",
    "payload_read",
    "payload_write",
    "counter",
    "state_after_window",
    "hbm_mid_immediate",
    "hbm_mid",
    "hbm_poll_rounds",
    "state_after_hbm_poll",
    "close_result",
)


def _field_token(value: Any) -> str:
    text = "_".join(str(value).split())
    if not text:
        return "n/a"
    return text


def read_proc_state(pid: int) -> str:
    """Return the first State: field, or gone when /proc/<pid>/status is missing."""
    path = f"/proc/{int(pid)}/status"
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except FileNotFoundError:
        return _PROC_STATE_GONE
    except OSError:
        return _PROC_STATE_UNREADABLE
    for line in text.splitlines():
        if not line.startswith("State:"):
            continue
        fields = line[len("State:") :].split()
        if not fields:
            return _PROC_STATE_UNREADABLE
        return fields[0]
    return _PROC_STATE_UNREADABLE


def poll_proc_state_until_zombie(pid: int) -> tuple[str, int, int]:
    """Poll until State: is Z or the path is gone. Returns (state, polls, limit)."""
    LOGGER.info(
        "proc-state-poll pid=%s limit=%s interval_s=%s", int(pid), _PROC_STATE_POLL_LIMIT, _PROC_STATE_POLL_INTERVAL_S
    )
    previous = ""
    current = _PROC_STATE_UNREADABLE
    for attempt in range(1, _PROC_STATE_POLL_LIMIT + 1):
        current = read_proc_state(pid)
        if current != previous:
            LOGGER.info("proc-state-poll pid=%s poll=%s state=%s", int(pid), attempt, current)
            previous = current
        if current in {"Z", _PROC_STATE_GONE}:
            return current, attempt, _PROC_STATE_POLL_LIMIT
        if attempt < _PROC_STATE_POLL_LIMIT:
            time.sleep(_PROC_STATE_POLL_INTERVAL_S)
    return current, _PROC_STATE_POLL_LIMIT, _PROC_STATE_POLL_LIMIT


def part_segment_names(region: Any) -> tuple[str, str]:
    """POSIX shm token for the payload part, then the counter part."""
    instance = region._instance
    payload = instance._payload_attachment
    counter = instance._counter_attachment
    if payload is None or counter is None:
        raise RuntimeError("region part attachment is missing")
    return (
        _posix_token_from_descriptor(payload.descriptor),
        _posix_token_from_descriptor(counter.descriptor),
    )


def shm_name_status(name: str) -> str:
    """present or absent for one known /dev/shm name. Does not list the directory."""
    token = name[1:] if name.startswith("/") else name
    if not token or "/" in token:
        return "absent"
    path = os.path.join("/dev/shm", token)
    if os.path.exists(path):
        return "present"
    return "absent"


def signal_chip_kill(pid: int) -> None:
    """SIGKILL one pid. The caller selects a single chip pid."""
    os.kill(int(pid), signal.SIGKILL)


def parse_hbm_used_mb(text: str, device_id: int) -> int | None:
    """Used HBM-Usage(MB) from one npu-smi info transcript, or None."""
    wanted = str(int(device_id))
    block: list[str] = []
    capturing = False
    for line in text.splitlines():
        header = _DEVICE_HEADER_RE.match(line)
        if header is not None:
            if capturing:
                break
            capturing = header.group(1) == wanted
            if capturing:
                block.append(line)
            continue
        if capturing and line.startswith("|"):
            block.append(line)
            continue
        if capturing and line.strip():
            break
    pairs = _USAGE_PAIR_RE.findall("\n".join(block))
    if not pairs:
        return None
    return int(pairs[-1][0])


def run_npu_smi() -> subprocess.CompletedProcess[str]:
    """Query the installed driver without searching the caller's PATH."""
    executable = shutil.which("npu-smi", path="/usr/local/bin:/usr/bin:/usr/local/Ascend/driver/tools")
    if not executable or not os.path.isabs(executable):
        raise FileNotFoundError("npu-smi not found in the driver or system binary directories")
    return subprocess.run(
        [executable, "info"],
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_HBM_COMMAND_TIMEOUT_S,
    )


def read_hbm_used_mb(device_id: int) -> int | None:
    """Run npu-smi info and parse HBM-Usage(MB) for device_id."""
    try:
        completed = run_npu_smi()
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return parse_hbm_used_mb(completed.stdout, device_id)


def poll_hbm_until_stable(
    device_id: int,
) -> tuple[int | None, int | None, list[int | None], int]:
    """Return (immediate, stable or None, readings, rounds). Stable means two equal reads."""
    readings: list[int | None] = []
    deadline = time.monotonic() + _HBM_STABLE_LIMIT_S
    rounds = 0
    while True:
        rounds += 1
        used = read_hbm_used_mb(device_id)
        readings.append(used)
        shown = "n/a" if used is None else str(used)
        LOGGER.info("hbm-sample device=%s round=%s used=%s", int(device_id), rounds, shown)
        if len(readings) >= 2 and used is not None and used == readings[-2]:
            return readings[0], used, readings, rounds
        if time.monotonic() >= deadline:
            return readings[0], None, readings, rounds
        time.sleep(_HBM_POLL_INTERVAL_S)


def judge_premise(*, region_is_live: bool, proc_state: str, close_called: bool) -> tuple[str, str]:
    """hold only when the region is live, State: is Z, and close has not run."""
    reasons = []
    if not region_is_live:
        reasons.append("region-not-live")
    if proc_state != "Z":
        reasons.append("state-not-z")
    if close_called:
        reasons.append("close-already-called")
    if reasons:
        return "broken", "+".join(reasons)
    return "hold", "region-live-state-z-close-not-called"


def region_state_name(region: Any) -> str:
    try:
        state = region._instance.state
    except (AttributeError, RuntimeError):
        return "n/a"
    value = getattr(state, "value", "")
    if isinstance(value, str) and value:
        return value
    return "n/a"


@dataclass
class PremiseRecord:
    platform: str = "n/a"
    mechanism: str = "n/a"
    chip_pid: str = "n/a"
    state_first: str = "n/a"
    state_polls: str = "n/a"
    state_poll_limit: str = "n/a"
    verdict: str = "n/a"
    verdict_reason: str = "n/a"
    region_state: str = "n/a"
    close_called_before_readings: str = "n/a"
    provider_resource_id: str = "n/a"
    shm_payload_name: str = "n/a"
    shm_payload_in_window: str = "n/a"
    shm_counter_name: str = "n/a"
    shm_counter_in_window: str = "n/a"
    teardown_exit: str = "n/a"
    scope_entered: str = "n/a"
    state_on_scope_entry: str = "n/a"
    q12_started: str = "n/a"
    q12_completed: str = "n/a"
    q12_skip_reason: str = "n/a"
    payload_read: str = "n/a"
    payload_write: str = "n/a"
    counter: str = "n/a"
    state_after_window: str = "n/a"
    hbm_mid_immediate: str = "n/a"
    hbm_mid: str = "n/a"
    hbm_poll_rounds: str = "n/a"
    state_after_hbm_poll: str = "n/a"
    close_result: str = "n/a"

    def render(self) -> str:
        values = {name: getattr(self, name) for name in _RECORD_FIELDS}
        parts = ["premise-record"]
        for name in _RECORD_FIELDS:
            parts.append(f"{name}={_field_token(values[name])}")
        return " ".join(parts)


def print_premise_point(record: PremiseRecord) -> None:
    print(
        "premise-point"
        f" platform={_field_token(record.platform)}"
        f" mechanism={_field_token(record.mechanism)}"
        f" chip_pid={_field_token(record.chip_pid)}"
        f" state={_field_token(record.state_first)}"
        f" polls={_field_token(record.state_polls)}"
        f" poll_limit={_field_token(record.state_poll_limit)}"
        f" verdict={_field_token(record.verdict)}"
        f" verdict_reason={_field_token(record.verdict_reason)}"
        f" region_state={_field_token(record.region_state)}"
        f" close_called_before_readings={_field_token(record.close_called_before_readings)}",
        flush=True,
    )


def print_q12_scope(phase: str) -> None:
    print(f"q12-scope phase={_field_token(phase)}", flush=True)


def print_q12_skipped(state: str) -> None:
    print(f"q12-skipped reason=state-not-z state={_field_token(state)}", flush=True)


def print_q12_start(*, mechanism: str, chip_pid: str, state: str) -> None:
    print(
        f"q12-start mechanism={_field_token(mechanism)} chip_pid={_field_token(chip_pid)} state={_field_token(state)}",
        flush=True,
    )


def print_premise_step(*, op: str, phase: str, state: str, result: str = "n/a") -> None:
    print(
        "premise-step"
        f" op={_field_token(op)} phase={_field_token(phase)}"
        f" state={_field_token(state)} result={_field_token(result)}",
        flush=True,
    )


def print_q12_complete(*, mechanism: str, chip_pid: str) -> None:
    print(
        f"q12-complete mechanism={_field_token(mechanism)} chip_pid={_field_token(chip_pid)}",
        flush=True,
    )


def print_premise_record(record: PremiseRecord) -> None:
    print(record.render(), flush=True)


def _copied(payload: bytes) -> ctypes.Array:
    buf = (ctypes.c_uint8 * len(payload))()
    ctypes.memmove(buf, payload, len(payload))
    return buf


def _read_payload(region: Any, offset: int, nbytes: int) -> bytes:
    buf = (ctypes.c_uint8 * int(nbytes))()
    region.payload_read(int(offset), buf)
    return bytes(buf)


def _print_raised(label: str) -> None:
    LOGGER.exception("%s raised:", label)


def write_and_read_baseline(worker: Any, region: Any, pattern: bytes) -> str:
    """Write pattern and read it back while the chip child is still alive."""
    LOGGER.info("baseline-pattern phase=before")
    try:
        with worker._worker_chip_region_host_access():
            region.payload_write(_PATTERN_OFFSET, _copied(pattern))
            got = _read_payload(region, _PATTERN_OFFSET, len(pattern))
    except (OSError, RuntimeError, ValueError):
        _print_raised("baseline-pattern")
        LOGGER.info("baseline-pattern phase=after result=raised")
        return "raised"
    result = "matched" if got == pattern else "mismatched"
    LOGGER.info("baseline-pattern phase=after result=%s nbytes=%s", result, len(pattern))
    return result


def payload_read_result(region: Any, pattern: bytes) -> str:
    try:
        got = _read_payload(region, _PATTERN_OFFSET, len(pattern))
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised("payload-read")
        return f"raised:{type(exc).__name__}"
    if got == pattern:
        return "matched"
    return "mismatched"


def payload_write_result(region: Any, pattern: bytes) -> str:
    try:
        region.payload_write(_PATTERN_OFFSET, _copied(pattern))
        got = _read_payload(region, _PATTERN_OFFSET, len(pattern))
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised("payload-write")
        return f"raised:{type(exc).__name__}"
    if got == pattern:
        return "matched"
    return "mismatched"


def counter_probe_result(region: Any) -> str:
    try:
        region.counter(_COUNTER_OFFSET).notify(_COUNTER_VALUE, NotifyOp.Set)
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised("counter-notify")
        return f"raised:{type(exc).__name__}:notify"
    try:
        result = region.counter(_COUNTER_OFFSET).test(_COUNTER_VALUE, WaitCmp.EQ)
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised("counter-test")
        return f"raised:{type(exc).__name__}:test"
    compared = "matched" if result.matched else "mismatched"
    return f"ok:{compared}:observed={int(result.observed)}"


def _run_step(chip_pid: int, op: str, action: Callable[[], str]) -> str:
    state_before = read_proc_state(chip_pid)
    print_premise_step(op=op, phase="before", state=state_before, result="n/a")
    try:
        result = action()
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised(f"window-step op={op}")
        result = f"raised:{type(exc).__name__}"
    state_after = read_proc_state(chip_pid)
    print_premise_step(op=op, phase="after", state=state_after, result=result)
    return result


@dataclass
class Q12Observation:
    scope_entered: str = "no"
    state_on_scope_entry: str = "n/a"
    q12_started: str = "no"
    q12_completed: str = "no"
    q12_skip_reason: str = "none"
    payload_read: str = "n/a"
    payload_write: str = "n/a"
    counter: str = "n/a"


def _inside_host_access(obs: Q12Observation, region: Any, chip_pid: int, mechanism: str) -> None:
    state = read_proc_state(chip_pid)
    obs.state_on_scope_entry = state
    LOGGER.info("proc-state where=scope-entry state=%s", state)
    if state != "Z":
        print_q12_skipped(state)
        obs.q12_skip_reason = "state-not-z"
        return
    print_q12_start(mechanism=mechanism, chip_pid=str(chip_pid), state=state)
    obs.q12_started = "yes"
    obs.payload_read = _run_step(chip_pid, "payload_read", lambda: payload_read_result(region, _PATTERN_P1))
    obs.payload_write = _run_step(chip_pid, "payload_write", lambda: payload_write_result(region, _PATTERN_P2))
    obs.counter = _run_step(chip_pid, "counter", lambda: counter_probe_result(region))
    print_q12_complete(mechanism=mechanism, chip_pid=str(chip_pid))
    obs.q12_completed = "yes"


def observe_q12_window(worker: Any, region: Any, chip_pid: int, *, mechanism: str) -> Q12Observation:
    """Enter host access, re-read State:, and run the three window ops only while it is Z."""
    obs = Q12Observation()
    print_q12_scope("before")
    try:
        with worker._worker_chip_region_host_access():
            obs.scope_entered = "yes"
            print_q12_scope("after")
            _inside_host_access(obs, region, chip_pid, mechanism)
    except (OSError, RuntimeError, ValueError):
        _print_raised("host-access-scope")
        if obs.scope_entered != "yes":
            obs.scope_entered = "no"
    return obs


def close_worker(worker: Any) -> tuple[str, str]:
    """Return (close_result, teardown_exit). exit_status= and signal= are kept."""
    try:
        worker.close()
    except (OSError, RuntimeError, ValueError) as exc:
        _print_raised("worker.close()")
        text = f"{type(exc).__name__}: {exc}"
        close_result = "raised:" + _field_token(text)
        exit_match = _EXIT_STATUS_RE.search(text)
        signal_match = _SIGNAL_RE.search(text)
        if exit_match is not None:
            return close_result, exit_match.group(0)
        if signal_match is not None:
            return close_result, signal_match.group(0)
        return close_result, "unknown"
    LOGGER.info("worker.close() returned")
    return "returned", "unknown"
