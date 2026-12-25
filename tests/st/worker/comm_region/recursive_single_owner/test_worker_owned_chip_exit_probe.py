#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Record a chip child exit while a worker-owned region is still live.

The first run parks the channel on its stop sequence. The next run submits
that same channel again with start sequence 1. run() returning is not treated
as proof that the chip child has exited: /proc is polled until the pid is
gone. The run error, npu-smi, and close() are printed. Their outcomes are not
asserted.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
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
    _PAYLOAD_BYTES,
    _RUNTIME,
    _stream_config,
    build_cross_run_chip_callable,
    cross_run_task_args,
    host_bytes,
    input_bytes,
    write_header,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import LOGGER
from tests.st.worker.comm_region.recursive_single_owner._premise_helpers import run_npu_smi

# One data record uses sequence 1. The stop opcode that lets the orchestration
# loop return uses sequence 2.
_DATA_SEQUENCE = 1
_STOP_SEQUENCE = 2
# Upper bound for a signal the device task is required to publish.
_COUNTER_WAIT_TIMEOUT_S = 5.0
_PREVIEW_BYTES = 8
# run() can return while the chip child is still alive. Poll /proc until the pid is gone.
_PROC_POLL_LIMIT = 1800
_PROC_POLL_INTERVAL_S = 0.1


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
        payload_bytes=_PAYLOAD_BYTES,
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


def _drive_first_run(orch_handle, chip_handle, region, cfg) -> None:
    _submit_chip(orch_handle, chip_handle, region, cfg, _DATA_SEQUENCE)
    region.payload_write(_INPUT_OFFSET, _copied_bytes(input_bytes(_DATA_SEQUENCE)))
    _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
    region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)
    region.counter(_COMPLETION_COUNTER).wait(_DATA_SEQUENCE, WaitCmp.GE, timeout=_COUNTER_WAIT_TIMEOUT_S)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    LOGGER.info("first-run output prefix=%r", bytes(output)[:_PREVIEW_BYTES])
    _publish_header(region, _STOP_SEQUENCE, _CHANNEL_STOP)
    region.counter(_DATA_READY_COUNTER).notify(_STOP_SEQUENCE, NotifyOp.Set)


def _submit_naive_start(orch_handle, chip_handle, region, cfg) -> None:
    # Same start sequence as the first run. The channel is already parked on
    # the stop sequence, so this submit does not continue from there.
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
        "between runs data_ready_matched=%s data_ready_observed=%s completion_matched=%s "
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

    if not _run_and_print(worker, orch_first, "first run"):
        LOGGER.info("naive start run not started because the first run raised")
        return

    try:
        _read_parked_counters(worker, region)
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("between-run counter read raised:")

    def orch_naive(orch_handle, _args, cfg):
        _submit_naive_start(orch_handle, chip_handle, region, cfg)

    _run_and_print(worker, orch_naive, "naive start run")


def _poll_proc_absent(pid: int) -> tuple[bool, int]:
    proc_path = f"/proc/{pid}"
    for attempt in range(1, _PROC_POLL_LIMIT + 1):
        if not os.path.exists(proc_path):
            return True, attempt
        if attempt < _PROC_POLL_LIMIT:
            time.sleep(_PROC_POLL_INTERVAL_S)
    return False, _PROC_POLL_LIMIT


def _confirm_children_exited(pids: list[int]) -> tuple[bool, str]:
    notes: list[str] = []
    confirmed = True
    for pid in pids:
        gone, attempts = _poll_proc_absent(pid)
        notes.append(f"pid={pid} polls={attempts} absent={gone}")
        if gone:
            LOGGER.info("chip child pid %s absent from /proc/%s after %s polls", pid, pid, attempts)
            assert not os.path.exists(f"/proc/{pid}")
        else:
            confirmed = False
            LOGGER.info(
                "chip child pid %s still present after %s polls (%ss apart) of /proc/%s; the child-exit premise "
                "does not hold",
                pid,
                attempts,
                _PROC_POLL_INTERVAL_S,
                pid,
            )
    return confirmed, "; ".join(notes)


def _print_npu_smi() -> None:
    try:
        completed = run_npu_smi()
    except (OSError, subprocess.TimeoutExpired):
        LOGGER.exception("npu-smi unavailable:")
        return
    LOGGER.info("npu-smi returncode=%s", completed.returncode)
    LOGGER.info("npu-smi stdout:")
    LOGGER.info("%s", completed.stdout)
    LOGGER.info("npu-smi stderr:")
    LOGGER.info("%s", completed.stderr)


def _close_and_describe(worker: Worker) -> str:
    try:
        worker.close()
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.exception("worker.close() raised:")
        message = f"{type(exc).__name__}: {exc}".replace("\n", " ")
        return f"raised {message}"
    LOGGER.info("worker.close() returned")
    return "returned"


@pytest.mark.manual
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_chip_child_exit_with_a_live_worker_owned_region_probe(st_platform, st_device_ids):
    """Park one worker-owned region, then submit a run that restarts at sequence 1.

    Prints the run error, waits until each recorded chip pid leaves /proc,
    prints npu-smi once those pids are gone, and prints the close() result.
    """
    worker = _make_worker(st_platform, st_device_ids)
    resource_id = None
    pids: list[int] = []
    poll_note = "not polled"
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = _create_region(worker)
        resource_id = int(region._instance.provider_resource_id)
        assert region._instance.state is RegionInstanceState.LIVE
        LOGGER.info("worker-owned region id=%s state=%s", resource_id, region._instance.state)

        pids = [int(pid) for pid in worker._chip_pids]
        LOGGER.info("chip pids=%s", pids)
        assert pids

        _exercise_naive_restart(worker, chip_handle, region)
        confirmed, poll_note = _confirm_children_exited(pids)
        if confirmed:
            _print_npu_smi()
        else:
            LOGGER.info("npu-smi not read because a recorded chip child is still present")
    finally:
        close_note = _close_and_describe(worker)
        LOGGER.info(
            "chip-exit summary region_id=%s pids=%s polls=%s close=%s", resource_id, pids, poll_note, close_note
        )
