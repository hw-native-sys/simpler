#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two runs share one worker-owned region and continue its counter sequence."""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_provider import RegionPartKind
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
    DEVICE_FATAL,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    _stream_config,
    assert_payload_bytes_equal,
    build_cross_run_chip_callable,
    close_owned_workers,
    cross_run_task_args,
    expected_output_bytes,
    host_bytes,
    input_bytes,
    install_allocate_probe,
    install_lifecycle_recorder,
    write_header,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import LOGGER

# One data record uses sequence 1. The stop opcode that lets the orchestration
# loop return uses sequence 2, and that is where data_ready stays. Completion
# stays at the data sequence because stop does not publish it.
_DATA_SEQUENCE = 1
_STOP_SEQUENCE = 2
_SECOND_ROUND = 2
# Upper bound for a signal the device task is required to publish.
_COUNTER_WAIT_TIMEOUT_S = 5.0
_PREVIEW_BYTES = 8


def _make_worker(st_platform, st_device_ids) -> Worker:
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )


def _create_region(worker: Worker):
    # Worker rejects this call inside an orchestration callback. Callbacks use
    # Orchestrator.create_worker_chip_region() to create a run-owned region.
    return worker._create_owned_worker_chip_region(
        worker_id=0,
        payload_bytes=_PAYLOAD_BYTES,
        counter_bytes=_COUNTER_BYTES,
    )


def _event(kind: _LifecycleEventKind, resource_id: int, part: RegionPartKind) -> tuple[int, int, int]:
    return (int(kind), int(resource_id), int(part))


def _import_events(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        _event(_LifecycleEventKind.IMPORT_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.IMPORT_COUNTER, resource_id, RegionPartKind.COUNTER),
    ]


def _events_through_close(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        *_import_events(resource_id),
        _event(_LifecycleEventKind.CLOSE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.CLOSE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_DISPATCH, resource_id, RegionPartKind.INVALID),
        _event(_LifecycleEventKind.RELEASE_ONCE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.RELEASE_ONCE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_RESULT, resource_id, RegionPartKind.INVALID),
    ]


def _assert_live_imports(worker: Worker, region, resource_id: int, events: list[tuple[int, int, int]]) -> None:
    instance = region._instance
    registry = worker._region_instance_registry
    # Exactly the two import records: no close and no delegated release.
    assert events == _import_events(resource_id)
    assert instance.state is RegionInstanceState.LIVE
    assert id(instance) in registry._instances
    assert registry._run_scopes[id(instance)] is registry.worker_scope


def _byte_buffer(payload: bytes):
    buf = host_bytes(len(payload))
    ctypes.memmove(buf, payload, len(payload))
    return buf


def _publish_header(region, sequence: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, sequence, opcode)
    region.payload_write(0, header)


def _publish_stop(region, sequence: int) -> None:
    # The orchestration loop returns only after it observes a stop opcode.
    _publish_header(region, sequence, _CHANNEL_STOP)
    region.counter(_DATA_READY_COUNTER).notify(sequence, NotifyOp.Set)


def _exchange_data_round(region, round_idx: int):
    region.payload_write(_INPUT_OFFSET, _byte_buffer(input_bytes(round_idx)))
    _publish_header(region, round_idx, _CHANNEL_DATA)
    region.counter(_DATA_READY_COUNTER).notify(round_idx, NotifyOp.Set)
    region.counter(_COMPLETION_COUNTER).wait(round_idx, WaitCmp.GE, timeout=_COUNTER_WAIT_TIMEOUT_S)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    assert_payload_bytes_equal(output, expected_output_bytes(round_idx))
    return output


def _submit_chip(orch_handle, chip_handle, region, cfg, start_seq: int) -> list[int]:
    scalars = [int(value) for value in region.descriptor_scalars()]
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
    return scalars


def _drive_first_run(orch_handle, chip_handle, region, cfg):
    _submit_chip(orch_handle, chip_handle, region, cfg, _DATA_SEQUENCE)
    output = _exchange_data_round(region, _DATA_SEQUENCE)
    _publish_stop(region, _STOP_SEQUENCE)
    return output


def _assert_counters_parked(region, data_ready_value: int, completion_value: int) -> None:
    # Reads only. The values are the counter state with no task in flight.
    assert data_ready_value != 0
    data_ready = region.counter(_DATA_READY_COUNTER).test(data_ready_value, WaitCmp.EQ)
    completion = region.counter(_COMPLETION_COUNTER).test(completion_value, WaitCmp.EQ)
    armed = region.counter(_ARMED_COUNTER).test(data_ready_value, WaitCmp.EQ)
    assert data_ready.matched is True
    assert data_ready.observed == data_ready_value
    assert completion.matched is True
    assert completion.observed == completion_value
    assert armed.matched is True
    assert armed.observed == data_ready_value


def _write_second_round_during_gap(region) -> bytes:
    _assert_counters_parked(region, _STOP_SEQUENCE, _DATA_SEQUENCE)
    payload = input_bytes(_SECOND_ROUND)
    # Payload only. Counters, including data_ready, stay at the parked values.
    region.payload_write(_INPUT_OFFSET, _byte_buffer(payload))
    prefix = payload[:_PREVIEW_BYTES]
    LOGGER.info("cross-run gap data_ready=%s completion=%s input_prefix=%r", _STOP_SEQUENCE, _DATA_SEQUENCE, prefix)
    return payload


def _exchange_parked_round(region, prior_data_ready: int, prior_completion: int, round_idx: int):
    """Continue one data round whose input is already stored in the payload.

    The device task sets the armed counter and then waits. The host reads the
    counters before it publishes this round's header or data-ready value.
    """
    sequence = prior_data_ready + 1
    armed = region.counter(_ARMED_COUNTER)
    data_ready = region.counter(_DATA_READY_COUNTER)
    completion = region.counter(_COMPLETION_COUNTER)
    armed.wait(sequence, WaitCmp.GE, timeout=_COUNTER_WAIT_TIMEOUT_S)
    ready_now = data_ready.test(prior_data_ready, WaitCmp.EQ)
    assert ready_now.matched is True
    assert ready_now.observed == prior_data_ready
    completion_now = completion.test(sequence, WaitCmp.GE)
    assert completion_now.matched is False
    assert completion_now.observed == prior_completion
    _publish_header(region, sequence, _CHANNEL_DATA)
    data_ready.notify(sequence, NotifyOp.Set)
    completion.wait(sequence, WaitCmp.GE, timeout=_COUNTER_WAIT_TIMEOUT_S)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    assert_payload_bytes_equal(output, expected_output_bytes(round_idx))
    assert bytes(output) != expected_output_bytes(_DATA_SEQUENCE)
    return output


def _drive_second_run(orch_handle, chip_handle, region, cfg, desc0: list[int]):
    scalars = _submit_chip(orch_handle, chip_handle, region, cfg, _STOP_SEQUENCE + 1)
    assert scalars == desc0
    output = _exchange_parked_round(region, _STOP_SEQUENCE, _DATA_SEQUENCE, _SECOND_ROUND)
    _publish_stop(region, _STOP_SEQUENCE + 2)
    return output


def _format_exception(exc: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return " | ".join(parts)


def _log_cross_run_evidence(
    desc0: list[int],
    allocate_after_create: int,
    allocate_after_run1: int,
    allocate_after_run2: int,
    created: list[tuple[int, int, int]],
    after_run1: list[tuple[int, int, int]],
    after_run2: list[tuple[int, int, int]],
    after_close: list[tuple[int, int, int]],
    run1_output,
    run2_output,
) -> None:
    LOGGER.info(
        "cross-run evidence desc0=%r data_ready=%s completion=%s allocate_after_create=%s "
        "allocate_after_run1=%s allocate_after_run2=%s run1_output_prefix=%r run2_output_prefix=%r "
        "events_created=%r events_after_run1=%r events_after_run2=%r events_after_close=%r",
        desc0,
        _STOP_SEQUENCE,
        _DATA_SEQUENCE,
        allocate_after_create,
        allocate_after_run1,
        allocate_after_run2,
        bytes(run1_output)[:_PREVIEW_BYTES],
        bytes(run2_output)[:_PREVIEW_BYTES],
        created,
        after_run1,
        after_run2,
        after_close,
    )


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_region_crosses_two_runs(st_platform, st_device_ids):
    worker = _make_worker(st_platform, st_device_ids)
    recorder = None
    primary = None
    try:
        recorder = install_lifecycle_recorder(worker)
        allocations = install_allocate_probe(worker)
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = _create_region(worker)
        resource_id = int(region._instance.provider_resource_id)
        assert resource_id != 0
        desc0 = [int(value) for value in region.descriptor_scalars()]
        created = recorder.events()
        allocate_after_create = len(allocations)
        assert allocate_after_create == 1
        _assert_live_imports(worker, region, resource_id, created)

        run1_output: list = []

        def orch_run1(orch_handle, _args, cfg):
            run1_output.append(_drive_first_run(orch_handle, chip_handle, region, cfg))

        worker.run(worker.register(orch_run1, kind="orch"), args=None, config=_stream_config())
        after_run1 = recorder.events()
        allocate_after_run1 = len(allocations)
        _assert_live_imports(worker, region, resource_id, after_run1)

        with worker._worker_chip_region_host_access():
            _write_second_round_during_gap(region)

        run2_output: list = []

        def orch_run2(orch_handle, _args, cfg):
            run2_output.append(_drive_second_run(orch_handle, chip_handle, region, cfg, desc0))

        worker.run(worker.register(orch_run2, kind="orch"), args=None, config=_stream_config())
        after_run2 = recorder.events()
        allocate_after_run2 = len(allocations)
        assert allocate_after_run2 == 1
        _assert_live_imports(worker, region, resource_id, after_run2)

        close_owned_workers(None, worker)
        after_close = recorder.events()
        _log_cross_run_evidence(
            desc0,
            allocate_after_create,
            allocate_after_run1,
            allocate_after_run2,
            created,
            after_run1,
            after_run2,
            after_close,
            run1_output[0],
            run2_output[0],
        )
        assert after_close == _events_through_close(resource_id)
        assert len(after_close) == len(after_run2) + 6
        assert worker._region_instance_registry._instances == {}
        assert region._instance.state is RegionInstanceState.CLOSED
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_cross_run_from_sequence_one_is_rejected(st_platform, st_device_ids):
    """A second run that restarts the channel sequence at 1 is rejected.

    The next run continues from the sequence where the previous run stopped.
    Restarting at sequence 1 is a channel-header sequence mismatch and is rejected.

    The failed run leaves the worker-owned region live in the registry.
    close() returns and reclaims it.
    """
    # A rejected run leaves the worker unable to accept more work, so this
    # case builds its own worker.
    worker = _make_worker(st_platform, st_device_ids)
    closed = False
    primary: BaseException | None = None
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = _create_region(worker)
        registry = worker._region_instance_registry

        def orch_run1(orch_handle, _args, cfg):
            _drive_first_run(orch_handle, chip_handle, region, cfg)

        worker.run(worker.register(orch_run1, kind="orch"), args=None, config=_stream_config())
        with worker._worker_chip_region_host_access():
            _assert_counters_parked(region, _STOP_SEQUENCE, _DATA_SEQUENCE)

        def orch_run2(orch_handle, _args, cfg):
            _submit_chip(orch_handle, chip_handle, region, cfg, _DATA_SEQUENCE)

        entry = worker.register(orch_run2, kind="orch")
        with pytest.raises(RuntimeError, match=DEVICE_FATAL) as caught:
            worker.run(entry, args=None, config=_stream_config())
        LOGGER.info(
            "naive start sequence rejected data_ready=%s completion=%s error=%s",
            _STOP_SEQUENCE,
            _DATA_SEQUENCE,
            _format_exception(caught.value),
        )
        worker.close()
        closed = True
        assert region._instance.state is RegionInstanceState.CLOSED
        assert registry._instances == {}
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if not closed:
            close_owned_workers(primary, worker)
