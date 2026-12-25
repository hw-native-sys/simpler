#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A failed run refuses the first data-plane use of a worker-owned region.

One case fails a run on the card with an endpoint fatal. The chip child is
still in its terminal wait when the host next touches the region, so the
first read and the next run's descriptor use each refuse with the
previous-run-failed message. The other case fails a run during graph
construction, which never reaches the chip child: the region stays live,
refuses its first read, is released exactly once, and a replacement region
on the same Worker completes a round.
"""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp, WorkerOwnedRegionReason

from tests.st.worker.comm_region.recursive_single_owner._cross_run_helpers import (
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
    DEVICE_FATAL,
    _stream_config,
    assert_payload_bytes_equal,
    build_cross_run_chip_callable,
    close_owned_workers,
    cross_run_task_args,
    expected_output_bytes,
    host_bytes,
    input_bytes,
    write_header,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import FAULT_PLATFORMS, LOGGER
from tests.st.worker.comm_region.recursive_single_owner._premise_helpers import read_proc_state

_DATA_SEQUENCE = 1
_STOP_SEQUENCE = 2
_ROUND = 1
_WAIT_TIMEOUT_S = 5.0
# Starts past the end of the payload, so the device input read fails at once.
_OUT_OF_RANGE_INPUT_OFFSET = _PAYLOAD_BYTES + 4096
_PROBE_BYTES = 32
_DEAD = frozenset({"Z", "gone", "unreadable"})


def _message_run_failed(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the previous run failed; "
        "release it and create another"
    )


def _byte_buffer(payload: bytes):
    buf = host_bytes(len(payload))
    ctypes.memmove(buf, payload, len(payload))
    return buf


def _publish_header(region, sequence: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, sequence, opcode)
    region.payload_write(0, header)


def _exception_lines(exc: BaseException) -> list[str]:
    lines: list[str] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        lines.append(f"{type(current).__name__}: {current}")
        for note in getattr(current, "__notes__", ()):
            lines.append(str(note))
        cause = current.__cause__
        context = current.__context__
        if cause is not None:
            pending.append(cause)
        if context is not None and context is not cause:
            pending.append(context)
    return lines


def _assert_alive(state: str, *, when: str) -> None:
    assert state not in _DEAD, f"{when}: proc state {state!r}"


def _sentinel_buffer():
    storage = (ctypes.c_uint8 * _PROBE_BYTES)(*range(1, _PROBE_BYTES + 1))
    return storage


def _assert_first_read_refuses_run_failed(worker: Worker, region) -> None:
    buffer = _sentinel_buffer()
    before = bytes(buffer)
    with pytest.raises(RuntimeError) as caught:
        with worker._worker_chip_region_host_access():
            region.payload_read(0, buffer, nbytes=_PROBE_BYTES)
    assert str(caught.value) == _message_run_failed(region.region_id)
    assert bytes(buffer) == before


def _drive_one_round(worker: Worker, chip_handle, region) -> None:
    def orch(orch_handle, _args, cfg) -> None:
        orch_handle.submit_next_level(
            chip_handle,
            cross_run_task_args(
                region,
                input_offset=_INPUT_OFFSET,
                output_offset=_OUTPUT_OFFSET,
                start_seq=_DATA_SEQUENCE,
            ),
            cfg,
            worker=0,
        )
        region.payload_write(_INPUT_OFFSET, _byte_buffer(input_bytes(_ROUND)))
        _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
        region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)
        region.counter(_COMPLETION_COUNTER).wait(_DATA_SEQUENCE, WaitCmp.GE, timeout=_WAIT_TIMEOUT_S)
        output = host_bytes(_NBYTES)
        region.payload_read(_OUTPUT_OFFSET, output)
        assert_payload_bytes_equal(output, expected_output_bytes(_ROUND))
        _publish_header(region, _STOP_SEQUENCE, _CHANNEL_STOP)
        region.counter(_DATA_READY_COUNTER).notify(_STOP_SEQUENCE, NotifyOp.Set)

    worker.run(worker.register(orch, kind="orch"), args=None, config=_stream_config())


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_endpoint_fatal_refuses_first_read_and_next_descriptor_use(st_platform, st_device_ids) -> None:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    closed = False
    primary: BaseException | None = None
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        other = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        chip_pid = int(worker._chip_pids[0])

        def orch_fault(orch_handle, _args, cfg) -> None:
            orch_handle.submit_next_level(
                chip_handle,
                cross_run_task_args(
                    region,
                    input_offset=_OUT_OF_RANGE_INPUT_OFFSET,
                    output_offset=_OUTPUT_OFFSET,
                    start_seq=_DATA_SEQUENCE,
                ),
                cfg,
                worker=0,
            )
            _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
            region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)

        entry = worker.register(orch_fault, kind="orch")
        with pytest.raises(RuntimeError, match=DEVICE_FATAL):
            worker.run(entry, args=None, config=_stream_config())

        # The premise for the previous-run-failed message, read once: the chip
        # child is still in its terminal wait, not a zombie. A Z here means
        # the shutdown wait does not cover this path.
        state = read_proc_state(chip_pid)
        _assert_alive(state, when="after endpoint fatal run")
        LOGGER.info("after_fault proc_state=%s", state)

        registry = worker._region_instance_registry
        assert region._instance.state is RegionInstanceState.LIVE
        assert id(region._instance) in registry._instances
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
        assert other._instance.unusable_reason is None
        assert other._instance.data_plane_error is None

        _assert_first_read_refuses_run_failed(worker, region)

        def orch_descriptor(orch_handle, _args, cfg) -> None:
            # No device work is submitted: the descriptor refusal happens while
            # the parent builds this run's graph.
            region.descriptor_scalars()

        with pytest.raises(RuntimeError) as caught:
            worker.run(worker.register(orch_descriptor, kind="orch"), args=None, config=_stream_config())
        lines = _exception_lines(caught.value)
        expected = _message_run_failed(region.region_id)
        assert any(line == expected or line.endswith(": " + expected) for line in lines), lines
        LOGGER.info("run_failed_lines=%r", lines)

        worker.close()
        closed = True
        assert region._instance.state is RegionInstanceState.CLOSED
        assert other._instance.state is RegionInstanceState.CLOSED
        assert registry._instances == {}
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if not closed:
            close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_build_failure_marks_region_releases_once_and_replacement_runs(st_platform, st_device_ids) -> None:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    closed = False
    primary: BaseException | None = None
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        chip_pid = int(worker._chip_pids[0])
        _drive_one_round(worker, chip_handle, region)
        assert read_proc_state(chip_pid) not in _DEAD

        def orch_broken(orch_handle, _args, cfg) -> None:
            # Touches the region, then fails graph construction. No device work
            # is submitted, so the chip child never sees this run.
            region.descriptor_scalars()
            raise RuntimeError("injected graph build failure")

        with pytest.raises(RuntimeError) as caught:
            worker.run(worker.register(orch_broken, kind="orch"), args=None, config=_stream_config())
        assert str(caught.value) == "injected graph build failure"

        # The failure returned without exiting the chip child.
        state = read_proc_state(chip_pid)
        _assert_alive(state, when="after build failure")
        LOGGER.info("after_build_failure proc_state=%s", state)

        registry = worker._region_instance_registry
        assert region._instance.state is RegionInstanceState.LIVE
        assert id(region._instance) in registry._instances
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED

        _assert_first_read_refuses_run_failed(worker, region)

        releases: list[object] = []
        original_release = worker._dispatch_delegated_release

        def _count_release(**kwargs):
            releases.append(kwargs)
            return original_release(**kwargs)

        worker._dispatch_delegated_release = _count_release
        worker._release_owned_worker_chip_region(region)
        assert len(releases) == 1
        assert region._instance.state is RegionInstanceState.CLOSED
        assert id(region._instance) not in registry._instances

        replacement = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        _drive_one_round(worker, chip_handle, replacement)
        assert replacement._instance.state is RegionInstanceState.LIVE
        assert replacement._instance.unusable_reason is None
        assert len(releases) == 1

        worker.close()
        closed = True
        assert replacement._instance.state is RegionInstanceState.CLOSED
        assert registry._instances == {}
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if not closed:
            close_owned_workers(primary, worker)
