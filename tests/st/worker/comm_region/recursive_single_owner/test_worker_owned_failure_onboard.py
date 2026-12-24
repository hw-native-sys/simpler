#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Manual onboard carrier for worker-owned endpoint-failure routing.

The resource scheduler starts each parameter set in a fresh process.
One case faults a single Worker-owned Region and records its release
on the same clock as the native reset log. Its control checks the exact
per-orchestration exception without forking from an ACL-initialized Host.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler import worker as worker_module
from simpler.comm_region import NotifyOp, RegionInstanceState, WorkerOwnedRegionReason
from simpler.task_interface import _native_host_log_directory

from tests.st.worker.comm_region.recursive_single_owner._cross_run_helpers import (
    _CHANNEL_DATA,
    _COUNTER_BYTES,
    _DATA_READY_COUNTER,
    _HEADER_BYTES,
    _OUTPUT_OFFSET,
    _PAYLOAD_BYTES,
    _RUNTIME,
    DEVICE_FATAL,
    _stream_config,
    build_cross_run_chip_callable,
    close_owned_workers,
    cross_run_task_args,
    host_bytes,
    write_header,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import LOGGER

_DATA_SEQUENCE = 1
# Starts past the end of the payload, so the device input read fails at once.
_OUT_OF_RANGE_INPUT_OFFSET = _PAYLOAD_BYTES + 4096
# The unchanged per-orchestration failure for a fresh worker's first run.
_PER_ORCH_FATAL = (
    "LocalMailboxEndpoint child failed (worker_id=0, code=1): "
    "chip_process dev={device_id}: chip run: RuntimeError: "
    "chip run lane is poisoned: finalize_native_run failed with code 507018 "
    "(run_id=1 slot=0 generation=1 dispatch_id=1)"
)


def _make_worker(platform: str, device_id: int) -> Worker:
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(device_id))]),
        platform=platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )


def _create_region(worker: Worker):
    return worker._create_owned_worker_chip_region(
        worker_id=0,
        payload_bytes=_PAYLOAD_BYTES,
        counter_bytes=_COUNTER_BYTES,
    )


def _publish_header(region, sequence: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, sequence, opcode)
    region.payload_write(0, header)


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


def _run_endpoint_fatal(worker: Worker, chip_handle, region) -> BaseException:
    def orch(orch_handle, _args, cfg) -> None:
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_OUT_OF_RANGE_INPUT_OFFSET,
            start_seq=_DATA_SEQUENCE,
        )
        _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
        region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)

    entry = worker.register(orch, kind="orch")
    with pytest.raises(RuntimeError, match=DEVICE_FATAL) as caught:
        worker.run(entry, args=None, config=_stream_config())
    return caught.value


def _run_per_orch_control(worker: Worker, chip_handle, device_id: int) -> None:
    def orch(orch_handle, _args, cfg) -> None:
        region = orch_handle.create_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_OUT_OF_RANGE_INPUT_OFFSET,
            start_seq=_DATA_SEQUENCE,
        )
        _publish_header(region, _DATA_SEQUENCE, _CHANNEL_DATA)
        region.counter(_DATA_READY_COUNTER).notify(_DATA_SEQUENCE, NotifyOp.Set)

    entry = worker.register(orch, kind="orch")
    with pytest.raises(RuntimeError, match=DEVICE_FATAL) as caught:
        worker.run(entry, args=None, config=_stream_config())
    assert type(caught.value).__name__ == "RuntimeError"
    assert str(caught.value) == _PER_ORCH_FATAL.format(device_id=device_id)
    LOGGER.info("per-orch fatal exact: %s", caught.value)


def _check_worker_owned(worker: Worker, chip_handle, mechanism: str):
    target = _create_region(worker)
    other = _create_region(worker)
    id_target = int(target._instance.provider_resource_id)
    id_other = int(other._instance.provider_resource_id)
    assert id_target != id_other
    chip_pid = int(worker._chip_pids[0])
    LOGGER.info(
        "onboard-failure mechanism=%s exec_chip=%s chip_pid=%s id_target=%s id_other=%s",
        mechanism,
        worker._exec_chip,
        chip_pid,
        id_target,
        id_other,
    )

    consumed: list[dict[str, int]] = []
    original_consume = worker._orch._take_endpoint_failures

    def _capture_consume(run_id: int):
        result = original_consume(run_id)
        for identity, _message in result:
            if identity is None:
                continue
            consumed.append(dict(identity))
        return result

    worker._orch._take_endpoint_failures = _capture_consume

    # Timestamps use the same monotonic clock as native reset diagnostics.
    original_release = worker._dispatch_delegated_release

    def _probe_release(**kwargs):
        result = original_release(**kwargs)
        LOGGER.info(
            "[mono_ns=%s] host release observed transaction_id=%s target_state=%s",
            time.monotonic_ns(),
            kwargs.get("transaction_id"),
            target._instance.state,
        )
        return result

    worker._dispatch_delegated_release = _probe_release

    exc = _run_endpoint_fatal(worker, chip_handle, target)
    LOGGER.info("worker-owned fatal: %s: %s", type(exc).__name__, exc)
    assert len(consumed) == 1
    assert consumed[0]["provider_resource_id"] == id_target
    assert "L3-L2 endpoint error" not in type(exc).__name__
    assert "L3-L2 endpoint error" not in str(exc)
    assert f"region={id_target}" not in str(exc)
    assert target._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
    assert other._instance.unusable_reason is None
    assert worker._ordered_cleanup_error is None
    LOGGER.info("identity=%r target_reason=run_failed other_reason=None", consumed[0])

    return target, other


@pytest.mark.manual
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize("mechanism", ["fork", "posix_spawn"])
@pytest.mark.parametrize("lifetime", ["worker", "orch"])
def test_worker_owned_failure_onboard(st_platform, st_device_ids, lifetime, mechanism):
    device_id = int(st_device_ids[0])
    if mechanism == "posix_spawn":
        with Worker(WorkerSpec(2, device_id=device_id), platform=st_platform, runtime=_RUNTIME) as primer:
            primer.init()
    assert worker_module._a5_l2_initialized is (mechanism == "posix_spawn")

    worker = _make_worker(st_platform, device_id)
    primary = None
    regions = ()
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        assert worker._exec_chip is (mechanism == "posix_spawn")
        chip_pid = int(worker._chip_pids[0])
        if lifetime == "orch":
            _run_per_orch_control(worker, chip_handle, device_id)
        else:
            regions = _check_worker_owned(worker, chip_handle, mechanism)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)
    for region in regions:
        assert region._instance.state is RegionInstanceState.CLOSED
    # An exec child logs to a private file that disappears at process exit.
    if regions and mechanism == "posix_spawn":
        log = Path(_native_host_log_directory()) / f"host.{chip_pid}.log"
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "force_reset_device:" in line or "retired the suspect generation" in line:
                LOGGER.info("%s", line)
