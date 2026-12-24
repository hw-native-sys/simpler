#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A live worker-owned region does not block the close and recovery path.

One successful round leaves the region parked across the run fence. The
predicate observable from the host — the instance is still live in the
registry and the counters sit at their parked values — is checked, then
``close()`` must return with the region released exactly once.
"""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp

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
_DEAD = frozenset({"Z", "gone", "unreadable"})


def _byte_buffer(payload: bytes):
    buf = host_bytes(len(payload))
    ctypes.memmove(buf, payload, len(payload))
    return buf


def _publish_header(region, sequence: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, sequence, opcode)
    region.payload_write(0, header)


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
def test_close_returns_with_a_live_worker_owned_region(st_platform, st_device_ids) -> None:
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

        # The predicate, checked before the closing call: the run fence has
        # returned, the instance is still live in the registry, the counters
        # are parked, and the chip child has not exited.
        registry = worker._region_instance_registry
        assert region._instance.state is RegionInstanceState.LIVE
        assert id(region._instance) in registry._instances
        assert registry._run_scopes[id(region._instance)] is registry.worker_scope
        with worker._worker_chip_region_host_access():
            parked = region.counter(_DATA_READY_COUNTER).test(_STOP_SEQUENCE, WaitCmp.EQ)
            done = region.counter(_COMPLETION_COUNTER).test(_DATA_SEQUENCE, WaitCmp.EQ)
        assert parked.matched is True and parked.observed == _STOP_SEQUENCE
        assert done.matched is True and done.observed == _DATA_SEQUENCE
        assert read_proc_state(chip_pid) not in _DEAD

        releases: list[object] = []
        original_release = worker._dispatch_delegated_release

        def _count_release(**kwargs):
            releases.append(kwargs)
            return original_release(**kwargs)

        worker._dispatch_delegated_release = _count_release
        assert releases == []
        worker.close()
        closed = True

        assert len(releases) == 1
        assert region._instance.state is RegionInstanceState.CLOSED
        assert registry._instances == {}
        LOGGER.info(
            "quiesce_close releases=%s state=%s registry=%s",
            len(releases),
            region._instance.state.value,
            len(registry._instances),
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if not closed:
            close_owned_workers(primary, worker)
