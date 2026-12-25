#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""On-device records for a live worker-owned region after the chip child stops.

One test sends SIGKILL to the single recorded chip pid, samples device memory
while that pid is still a zombie, then runs the window observations. The other
parks the channel, attempts a restart, and polls the chip process state until
it reaches Z, the process disappears, or the poll limit is reached. The only
assertions are that the region was live and that at least one chip pid was
recorded.
"""

from __future__ import annotations

import ctypes
import time

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp

from tests.st.worker.comm_region.recursive_single_owner._cross_run_helpers import (
    _ARMED_COUNTER,
    _CHANNEL_DATA,
    _CHANNEL_STOP,
    _COMPLETION_COUNTER,
    _COUNTER_BYTES,
    _DATA_READY_COUNTER,
    _HEADER_BYTES,
    _INPUT_OFFSET,
    _NBYTES,
    _OUTPUT_OFFSET,
    _RUNTIME,
    _stream_config,
    build_cross_run_chip_callable,
    cross_run_task_args,
    host_bytes,
    input_bytes,
    write_header,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import LOGGER
from tests.st.worker.comm_region.recursive_single_owner._premise_helpers import (
    _PATTERN_P1,
    _PREMISE_PAYLOAD_BYTES,
    _PROC_STATE_POLL_LIMIT,
    PremiseRecord,
    close_worker,
    judge_premise,
    observe_q12_window,
    part_segment_names,
    poll_hbm_until_stable,
    poll_proc_state_until_zombie,
    print_premise_point,
    print_premise_record,
    read_proc_state,
    region_state_name,
    shm_name_status,
    signal_chip_kill,
    write_and_read_baseline,
)

_DATA_SEQUENCE = 1
_STOP_SEQUENCE = 2
_COUNTER_OBSERVE_TIMEOUT_S = 5.0
_COUNTER_OBSERVE_INTERVAL_S = 0.01
_PREVIEW_BYTES = 8


def _make_worker(st_platform, st_device_ids) -> Worker:
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )


def _create_region(worker: Worker):
    return worker._create_owned_worker_chip_region(
        worker_id=0,
        payload_bytes=_PREMISE_PAYLOAD_BYTES,
        counter_bytes=_COUNTER_BYTES,
    )


def _copied_bytes(payload: bytes):
    copied = host_bytes(len(payload))
    ctypes.memmove(copied, payload, len(payload))
    return copied


def _publish_header(region, sequence: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, sequence, opcode)
    region.payload_write(0, header)


def _submit_chip(orch_handle, chip_handle, region, cfg, start_seq: int) -> None:
    orch_handle.submit_next_level(
        chip_handle,
        cross_run_task_args(
            region,
            input_offset=_INPUT_OFFSET,
            output_offset=_OUTPUT_OFFSET,
            start_seq=int(start_seq),
        ),
        cfg,
        worker=0,
    )


def _observe_completion(region) -> None:
    """Watch the completion counter with test until it matches or the bound is hit."""
    deadline = time.monotonic() + _COUNTER_OBSERVE_TIMEOUT_S
    matched = False
    observed = 0
    while True:
        result = region.counter(_COMPLETION_COUNTER).test(_DATA_SEQUENCE, WaitCmp.GE)
        matched = bool(result.matched)
        observed = int(result.observed)
        if matched or time.monotonic() >= deadline:
            break
        time.sleep(_COUNTER_OBSERVE_INTERVAL_S)
    LOGGER.info("first-run completion matched=%s observed=%s", matched, observed)
    if not matched:
        raise TimeoutError(f"completion counter not matched; observed={observed}")


def _drive_first_run(orch_handle, chip_handle, region, cfg) -> None:
    _submit_chip(orch_handle, chip_handle, region, cfg, _DATA_SEQUENCE)
    region.payload_write(_INPUT_OFFSET, _copied_bytes(input_bytes(_DATA_SEQUENCE)))
    _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
    region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)
    _observe_completion(region)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    LOGGER.info("first-run output prefix=%r", bytes(output)[:_PREVIEW_BYTES])
    _publish_header(region, _STOP_SEQUENCE, _CHANNEL_STOP)
    region.counter(_DATA_READY_COUNTER).notify(_STOP_SEQUENCE, NotifyOp.Set)


def _submit_naive_start(orch_handle, chip_handle, region, cfg) -> None:
    _submit_chip(orch_handle, chip_handle, region, cfg, _DATA_SEQUENCE)


def _run_and_print(worker: Worker, callback, label: str) -> bool:
    try:
        worker.run(worker.register(callback, kind="orch"), args=None, config=_stream_config())
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("%s raised:", label)
        return False
    LOGGER.info("%s returned", label)
    return True


def _read_parked_counters(worker: Worker, region) -> None:
    with worker._worker_chip_region_host_access():
        ready = region.counter(_DATA_READY_COUNTER).test(_STOP_SEQUENCE, WaitCmp.EQ)
        done = region.counter(_COMPLETION_COUNTER).test(_DATA_SEQUENCE, WaitCmp.EQ)
        armed = region.counter(_ARMED_COUNTER).test(_STOP_SEQUENCE, WaitCmp.EQ)
    LOGGER.info(
        "between-runs data_ready_matched=%s data_ready_observed=%s completion_matched=%s "
        "completion_observed=%s armed_matched=%s armed_observed=%s",
        ready.matched,
        ready.observed,
        done.matched,
        done.observed,
        armed.matched,
        armed.observed,
    )


def _exercise_naive_restart(worker: Worker, chip_handle, region) -> None:
    def orch_first(orch_handle, _args, cfg):
        _drive_first_run(orch_handle, chip_handle, region, cfg)

    if not _run_and_print(worker, orch_first, "first-run"):
        LOGGER.info("naive-start-run not started because the first run raised")
        return

    try:
        _read_parked_counters(worker, region)
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("between-run counter read raised:")

    def orch_naive(orch_handle, _args, cfg):
        _submit_naive_start(orch_handle, chip_handle, region, cfg)

    _run_and_print(worker, orch_naive, "naive-start-run")


def _prepare(worker: Worker, st_platform, mechanism: str):
    chip_handle = None
    if mechanism == "R":
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
    worker.init()
    region = _create_region(worker)
    assert region._instance.state is RegionInstanceState.LIVE
    resource_id = int(region._instance.provider_resource_id)
    LOGGER.info("worker-owned region id=%s state=%s", resource_id, region._instance.state)
    pids = [int(pid) for pid in worker._chip_pids]
    LOGGER.info("chip pids=%s", pids)
    assert pids
    return region, pids[0], chip_handle


def _capture_names(region, record: PremiseRecord) -> None:
    try:
        payload_name, counter_name = part_segment_names(region)
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("segment-names raised:")
        return
    record.shm_payload_name = payload_name
    record.shm_counter_name = counter_name
    LOGGER.info("segment-names payload=%s counter=%s", payload_name, counter_name)


def _record_window_shm(record: PremiseRecord) -> None:
    if record.shm_payload_name == "n/a" or record.shm_counter_name == "n/a":
        LOGGER.info("window-shm status=not-read")
        return
    record.shm_payload_in_window = shm_name_status(record.shm_payload_name)
    record.shm_counter_in_window = shm_name_status(record.shm_counter_name)
    LOGGER.info(
        "window-shm payload=%s payload_status=%s counter=%s counter_status=%s",
        record.shm_payload_name,
        record.shm_payload_in_window,
        record.shm_counter_name,
        record.shm_counter_in_window,
    )


def _disturb(worker: Worker, region, mechanism: str, chip_pid: int, chip_handle) -> None:
    if mechanism == "R":
        _exercise_naive_restart(worker, chip_handle, region)
        return
    try:
        signal_chip_kill(chip_pid)
    except OSError:
        LOGGER.exception("signal raised:")
        return
    LOGGER.info("signal delivered pid=%s name=SIGKILL", chip_pid)


def _mb_token(value: int | None) -> str:
    if value is None:
        return "n/a"
    return str(int(value))


def _sample_hbm(record: PremiseRecord, device_id: int, chip_pid: int) -> None:
    """Store the first sample, then the first repeated sample, then re-read State:.

    The helper's first sample is the immediate reading. Later samples stop when
    two in a row match. If none match before the helper stops, every sample is
    printed and the stable field stays n/a. A State: other than Z is printed as
    a window broken during the poll; the numeric samples stay on the record.
    """
    immediate, stable, readings, rounds = poll_hbm_until_stable(int(device_id))
    record.hbm_mid_immediate = _mb_token(immediate)
    record.hbm_mid = _mb_token(stable)
    record.hbm_poll_rounds = str(int(rounds))
    if stable is None:
        shown = ",".join(_mb_token(item) for item in readings)
        LOGGER.info("hbm-readings rounds=%s values=%s", rounds, shown)
    state = read_proc_state(chip_pid)
    record.state_after_hbm_poll = state
    LOGGER.info("proc-state where=after-hbm-poll state=%s", state)
    if state == "Z":
        LOGGER.info("hbm-window status=accepted state=%s", state)
        return
    LOGGER.info("hbm-window status=broken-during-poll state=%s", state)


def _copy_window(record: PremiseRecord, obs) -> None:
    record.scope_entered = obs.scope_entered
    record.state_on_scope_entry = obs.state_on_scope_entry
    record.q12_started = obs.q12_started
    record.q12_completed = obs.q12_completed
    record.q12_skip_reason = obs.q12_skip_reason
    record.payload_read = obs.payload_read
    record.payload_write = obs.payload_write
    record.counter = obs.counter


def _reach_premise_point(worker: Worker, st_platform, mechanism: str, record: PremiseRecord):
    region, chip_pid, chip_handle = _prepare(worker, st_platform, mechanism)
    record.chip_pid = str(chip_pid)
    record.provider_resource_id = str(int(region._instance.provider_resource_id))
    record.region_state = region_state_name(region)
    _capture_names(region, record)
    write_and_read_baseline(worker, region, _PATTERN_P1)
    _disturb(worker, region, mechanism, chip_pid, chip_handle)
    state, polls, limit = poll_proc_state_until_zombie(chip_pid)
    record.state_first = state
    record.state_polls = str(polls)
    record.state_poll_limit = str(limit)
    try:
        live = region._instance.state is RegionInstanceState.LIVE
    except (AttributeError, RuntimeError):
        LOGGER.exception("region-state read raised:")
        live = False
    verdict, reason = judge_premise(region_is_live=live, proc_state=state, close_called=False)
    record.verdict = verdict
    record.verdict_reason = reason
    record.region_state = region_state_name(region)
    record.close_called_before_readings = "no"
    print_premise_point(record)
    return region, chip_pid


def _finish(worker: Worker, record: PremiseRecord) -> None:
    close_result, teardown_exit = close_worker(worker)
    record.close_result = close_result
    record.teardown_exit = teardown_exit
    if record.verdict == "n/a":
        record.verdict = "invalid"
        record.verdict_reason = "judgment-not-reached"
    print_premise_record(record)


def _run_signal(st_platform, st_device_ids) -> None:
    LOGGER.info("premise-attempt mechanism=S device=%s", int(st_device_ids[0]))
    worker = _make_worker(st_platform, st_device_ids)
    record = PremiseRecord(
        platform=str(st_platform),
        mechanism="S",
        close_called_before_readings="no",
        state_poll_limit=str(_PROC_STATE_POLL_LIMIT),
    )
    try:
        region, chip_pid = _reach_premise_point(worker, st_platform, "S", record)
        _sample_hbm(record, int(st_device_ids[0]), chip_pid)
        _record_window_shm(record)
        obs = observe_q12_window(worker, region, chip_pid, mechanism="S")
        _copy_window(record, obs)
        record.state_after_window = read_proc_state(chip_pid)
        LOGGER.info("proc-state where=after-window state=%s", record.state_after_window)
    finally:
        _finish(worker, record)


def _run_diagnostic(st_platform, st_device_ids) -> None:
    LOGGER.info("premise-attempt mechanism=R device=%s", int(st_device_ids[0]))
    worker = _make_worker(st_platform, st_device_ids)
    record = PremiseRecord(
        platform=str(st_platform),
        mechanism="R",
        close_called_before_readings="no",
        state_poll_limit=str(_PROC_STATE_POLL_LIMIT),
    )
    try:
        _reach_premise_point(worker, st_platform, "R", record)
    finally:
        _finish(worker, record)


@pytest.mark.manual
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_premise_via_signal(st_platform, st_device_ids):
    """Send SIGKILL, sample device memory, then record the zombie window."""
    _run_signal(st_platform, st_device_ids)


@pytest.mark.manual
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_premise_via_failed_run_diagnostic(st_platform, st_device_ids):
    """Park the channel, submit start sequence 1, and poll the chip process state.

    Stops at the premise-point line. Does not read device-memory usage and does
    not run the window payload or counter operations.
    """
    _run_diagnostic(st_platform, st_device_ids)
