#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host data-plane access between runs round-trips and emits no lifecycle event."""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_provider import RegionPartKind
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp

from tests.st.worker.comm_region.recursive_single_owner._helpers import (
    _RUNTIME,
    LOGGER,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    close_owned_workers,
    install_lifecycle_recorder,
)

_PAYLOAD_BYTES = 64
_COUNTER_BYTES = 128
_COUNTER_VALUE = 0x13572468


def _event(kind: _LifecycleEventKind, resource_id: int, part: RegionPartKind) -> tuple[int, int, int]:
    return (int(kind), int(resource_id), int(part))


def _import_events(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        _event(_LifecycleEventKind.IMPORT_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.IMPORT_COUNTER, resource_id, RegionPartKind.COUNTER),
    ]


def _released_events(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        *_import_events(resource_id),
        _event(_LifecycleEventKind.CLOSE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.CLOSE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_DISPATCH, resource_id, RegionPartKind.INVALID),
        _event(_LifecycleEventKind.RELEASE_ONCE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.RELEASE_ONCE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_RESULT, resource_id, RegionPartKind.INVALID),
    ]


def _assert_owned_region_live(worker: Worker, region, resource_id: int, events: list[tuple[int, int, int]]) -> None:
    instance = region._instance
    registry = worker._region_instance_registry
    assert events == _import_events(resource_id)
    assert instance.state is RegionInstanceState.LIVE
    assert region.expired is False
    assert id(instance) in registry._instances
    assert registry._run_scopes[id(instance)] is registry.worker_scope


def _recognizable_payload(nbytes: int) -> ctypes.Array:
    # Index-derived non-zero bytes. An all-zero pattern would match an unread buffer.
    return (ctypes.c_uint8 * nbytes)(*(index + 1 for index in range(nbytes)))


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_host_access_between_runs_emits_no_lifecycle_event(st_platform, st_device_ids):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    recorder = None
    primary = None
    try:
        recorder = install_lifecycle_recorder(worker)
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        resource_id = int(region._instance.provider_resource_id)
        assert resource_id != 0
        created = recorder.events()
        _assert_owned_region_live(worker, region, resource_id, created)

        completed_runs = 0

        def orch(_handle, _args, _cfg):
            nonlocal completed_runs
            completed_runs += 1

        root_entry = worker.register(orch, kind="orch")
        worker.run(root_entry)
        assert completed_runs == 1
        after_first_run = recorder.events()
        _assert_owned_region_live(worker, region, resource_id, after_first_run)

        pattern = _recognizable_payload(_PAYLOAD_BYTES)
        read_back = (ctypes.c_uint8 * _PAYLOAD_BYTES)()
        with worker._worker_chip_region_host_access():
            region.payload_write(0, pattern)
            region.payload_read(0, read_back)
            written_payload = bytes(pattern)
            observed_payload = bytes(read_back)
            assert written_payload != b"\x00" * _PAYLOAD_BYTES
            assert observed_payload == written_payload
            region.counter(0).notify(_COUNTER_VALUE, NotifyOp.Set)
            counter_result = region.counter(0).test(_COUNTER_VALUE, WaitCmp.EQ)
            assert counter_result.matched is True
            assert counter_result.observed == _COUNTER_VALUE
        after_access = recorder.events()
        assert after_access == after_first_run

        worker.run(root_entry)
        assert completed_runs == 2
        after_second_run = recorder.events()
        _assert_owned_region_live(worker, region, resource_id, after_second_run)

        close_owned_workers(None, worker)
        after_close = recorder.events()
        assert after_close == _released_events(resource_id)
        assert len(after_close) == len(after_second_run) + 6
        assert worker._region_instance_registry._instances == {}
        assert region._instance.state is RegionInstanceState.CLOSED
        LOGGER.info(
            "host-access evidence payload_written=%r payload_read=%r counter_written=%s counter_observed=%s "
            "counter_matched=%s events_created=%r events_after_first_run=%r events_after_access=%r "
            "events_after_second_run=%r events_after_close=%r",
            written_payload,
            observed_payload,
            _COUNTER_VALUE,
            counter_result.observed,
            counter_result.matched,
            created,
            after_first_run,
            after_access,
            after_second_run,
            after_close,
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()
