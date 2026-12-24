#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""An on-card endpoint fatal routes by identity to one worker-owned region.

A successful round parks the channel on region A. The next run reads past
the payload on the card; the bypass identity lands on A only, the user
exception carries no formatted endpoint sentence, and the first host read
refuses with the message selected by one /proc reading. Region B is
observed at identity landing time. The stream example also exercises a
subsequent run on B and a separate fatal without a resource identity.
"""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp, WorkerOwnedRegionReason

from examples.workers.l3.worker_chip_orch_comm_stream import test_worker_chip_orch_comm_stream as stream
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

# Bounds the wait for a completion value the device task publishes after a data round.
_COMPLETION_WAIT_S = 5.0
# One data round at sequence 1, then STOP at sequence 2, leaves data_ready at 2.
_RUN1_START_SEQ = 1
_RUN1_STOP_SEQ = 2
# The faulting task waits for the next sequence, then reads past the payload.
_FAULT_SEQ = _RUN1_STOP_SEQ + 1
# Starts past the end of the payload, so the device input read fails immediately.
_OUT_OF_RANGE_INPUT_OFFSET = _PAYLOAD_BYTES + 4096
_DATA_ROUND = 1
_PROBE_BYTES = 32


def _exception_text(exc: BaseException) -> str:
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
    return "\n".join(lines)


def _message_run_failed(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the previous run failed; "
        "release it and create another"
    )


def _message_fate_unknown(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable; the fate of its device memory "
        "is unknown; you can rebuild the Worker"
    )


def _submit_chip(orch_handle, chip_handle, region, cfg, *, input_offset: int, start_seq: int) -> None:
    orch_handle.submit_next_level(
        chip_handle,
        cross_run_task_args(
            region,
            input_offset=int(input_offset),
            output_offset=_OUTPUT_OFFSET,
            start_seq=int(start_seq),
        ),
        cfg,
        worker=0,
    )


def _write_header(region, seq: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, seq, opcode)
    region.payload_write(0, header)


def _finish_data_round(region, seq: int, round_idx: int) -> bytes:
    region.payload_write(_INPUT_OFFSET, input_bytes(round_idx))
    _write_header(region, seq, _CHANNEL_DATA)
    region.counter(_DATA_READY_COUNTER).notify(seq, NotifyOp.Set)
    region.counter(_COMPLETION_COUNTER).wait(seq, WaitCmp.GE, timeout=_COMPLETION_WAIT_S)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    assert_payload_bytes_equal(output, expected_output_bytes(round_idx))
    return bytes(output)


def _send_stop(region, stop_seq: int) -> None:
    _write_header(region, stop_seq, _CHANNEL_STOP)
    region.counter(_DATA_READY_COUNTER).notify(stop_seq, NotifyOp.Set)


def _run_one_round(worker: Worker, chip_handle, region, *, start_seq: int, round_idx: int) -> bytes:
    captured: dict[str, bytes] = {}

    def orch(orch_handle, _args, cfg) -> None:
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_INPUT_OFFSET,
            start_seq=start_seq,
        )
        captured["output"] = _finish_data_round(region, start_seq, round_idx)
        _send_stop(region, start_seq + 1)

    worker.run(worker.register(orch, kind="orch"), args=None, config=_stream_config())
    return captured["output"]


def _run_out_of_range(worker: Worker, chip_handle, region, *, start_seq: int) -> BaseException:
    def orch(orch_handle, _args, cfg) -> None:
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_OUT_OF_RANGE_INPUT_OFFSET,
            start_seq=start_seq,
        )
        _write_header(region, start_seq, _CHANNEL_DATA)
        region.counter(_DATA_READY_COUNTER).notify(start_seq, NotifyOp.Set)

    entry = worker.register(orch, kind="orch")
    with pytest.raises(RuntimeError, match=DEVICE_FATAL) as caught:
        worker.run(entry, args=None, config=_stream_config())
    return caught.value


def _assert_first_read_refuses(worker: Worker, region, expected: str) -> None:
    buffer = (ctypes.c_uint8 * _PROBE_BYTES)(*range(1, _PROBE_BYTES + 1))
    before = bytes(buffer)
    with pytest.raises(RuntimeError) as caught:
        with worker._worker_chip_region_host_access():
            region.payload_read(0, buffer, nbytes=_PROBE_BYTES)
    assert str(caught.value) == expected
    assert bytes(buffer) == before


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_endpoint_error_keeps_the_worker_usable(st_platform, st_device_ids):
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
        region_a = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        region_b = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        id_a = int(region_a._instance.provider_resource_id)
        id_b = int(region_b._instance.provider_resource_id)
        assert id_a != id_b
        chip_pid = int(worker._chip_pids[0])

        # Capture the bypass identity at landing time: the dict the routing
        # step consumes, plus region B's untouched fields at that instant.
        consumed: list[dict[str, int]] = []
        landing_b_reasons: list[WorkerOwnedRegionReason | None] = []
        landing_b_errors: list[BaseException | None] = []
        original_consume = worker._orch._take_endpoint_failures

        def _capture_consume(run_id: int):
            result = original_consume(run_id)
            for identity, _message in result:
                if identity is None:
                    continue
                consumed.append(dict(identity))
                landing_b_reasons.append(region_b._instance.unusable_reason)
                landing_b_errors.append(region_b._instance.data_plane_error)
            return result

        worker._orch._take_endpoint_failures = _capture_consume

        _run_one_round(worker, chip_handle, region_a, start_seq=_RUN1_START_SEQ, round_idx=_DATA_ROUND)

        exc = _run_out_of_range(worker, chip_handle, region_a, start_seq=_FAULT_SEQ)
        fault_text = _exception_text(exc)
        LOGGER.info("%s", fault_text)

        assert len(consumed) == 1
        identity = consumed[0]
        assert identity["provider_resource_id"] == id_a
        assert identity["provider_resource_id"] != id_b
        # A5 carries no explicit-fatal detail text, so the formatted endpoint
        # sentence must not appear in the exception. A2/A3 TMR carries the first
        # explicit fatal prefix in the run's terminal snapshot (its own detail
        # carries op/kind/region, never the bypass identity), so only the
        # identity-routing assertions apply there.
        if st_platform == "a5sim":
            assert "L3-L2 endpoint error" not in str(exc)
            assert f"region={id_a}" not in str(exc)
            assert "L3-L2 endpoint error" not in fault_text

        assert region_a._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
        assert region_a._instance.data_plane_error is not None
        assert landing_b_reasons == [None]
        assert landing_b_errors == [None]
        assert region_b._instance.unusable_reason is None
        assert region_b._instance.data_plane_error is None
        assert worker._ordered_cleanup_error is None

        # One /proc reading selects the exact refusal: a zombie or gone peer
        # is fate-unknown, a still-living peer is previous-run-failed.
        state = read_proc_state(chip_pid)
        expected = _message_fate_unknown(id_a) if state in {"Z", "gone"} else _message_run_failed(id_a)
        _assert_first_read_refuses(worker, region_a, expected)
        LOGGER.info("endpoint identity=%r proc_state=%s refusal=%r", identity, state, expected)

        worker.close()
        closed = True
        assert worker._region_instance_registry._instances == {}
        assert region_a._instance.state is RegionInstanceState.CLOSED
        assert region_b._instance.state is RegionInstanceState.CLOSED
    except BaseException as exc2:
        primary = exc2
        raise
    finally:
        if not closed:
            close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(2)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize("identified", [True, False], ids=["payload_bounds", "unattributed_header"])
def test_stream_example_fault_isolation(st_platform, st_device_ids, identified):
    """Use the example's real L2 task to distinguish a bad region from an unattributed fatal."""
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(device)) for device in st_device_ids[:2]]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    ) as worker:
        chip = worker.register(stream._build_chip_callable(st_platform))
        worker.init()
        region_a, sibling, region_b = (
            worker._create_owned_worker_chip_region(
                worker_id=target, payload_bytes=stream._PAYLOAD_BYTES, counter_bytes=stream._COUNTER_BYTES
            )
            for target in (0, 0, 1)
        )

        # Both providers issue their first allocation locally. The device ID
        # must disambiguate these otherwise identical resource IDs.
        assert region_a.region_id == region_b.region_id

        def fail(orch, _args, cfg):
            offset = stream._PAYLOAD_BYTES if identified else stream._INPUT_OFFSET
            task = stream._stream_task_args(region_a, _RUN1_START_SEQ, input_offset=offset)
            orch.submit_next_level(chip, task, cfg, worker=0)
            # A sequence mismatch is a channel fatal with no endpoint identity.
            _write_header(region_a, _RUN1_START_SEQ if identified else _FAULT_SEQ, _CHANNEL_DATA)
            region_a.counter(_DATA_READY_COUNTER).notify(_RUN1_START_SEQ, NotifyOp.Set)

        with pytest.raises(RuntimeError, match=DEVICE_FATAL):
            worker.run(worker.register(fail, kind="orch"), config=_stream_config())
        assert region_a._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
        with pytest.raises(RuntimeError, match="previous run failed"):
            region_a.descriptor_scalars()
        if not identified:
            assert sibling._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
            assert region_b._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
            return
        assert region_b._instance.unusable_reason is None

        def reuse(orch, _args, cfg):
            # The fatal retires the failed chip lane. Its other region is
            # still Host-accessible, and the healthy chip can execute B.
            data = b"still live"
            result = bytearray(len(data))
            sibling.payload_write(0, data)
            sibling.payload_read(0, result)
            assert result == data
            sibling.counter(0).notify(1, NotifyOp.Set)
            assert sibling.counter(0).test(1, WaitCmp.EQ).matched
            stream._exchange(orch, chip, region_b, cfg, _RUN1_START_SEQ, worker_id=1)

        worker.run(worker.register(reuse, kind="orch"), config=_stream_config())
