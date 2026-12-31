# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Session boundaries for a worker-owned queue backed by simulated counters."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec, comm_region
from simpler.worker import RunHandle, _RunResources

from test_worker.test_worker_chip_message_queue import _close, _make_orchestrator, _publish_output

_CONFIG = dict(worker_id=0, depth=4, input_arena_bytes=128, output_arena_bytes=128)


@pytest.fixture
def queue_owner():
    orch, worker, shm, client = _make_orchestrator()
    try:
        yield orch, worker, client
    finally:
        _close(worker, shm)


def _leave_host_access(worker):
    worker._worker_chip_test_reservation.__exit__(None, None, None)
    worker._worker_chip_test_reservation = None


def test_reopen_requires_consumed_stop_and_released_outputs(queue_owner):
    _, worker, client = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    binding = queue.chip_task_arg_scalars()
    with pytest.raises(RuntimeError, match="STOP"):
        queue._reopen()
    assert queue.input.try_enqueue(b"old", 3)
    assert queue.try_request_stop()
    assert not queue.input.try_enqueue(b"blocked", 7)
    with pytest.raises(RuntimeError, match="stopped"):
        queue.chip_task_arg_scalars()
    with pytest.raises(RuntimeError, match="consumed"):
        queue._reopen()

    client.counters[queue.layout.input_desc_head_offset] = 2
    _publish_output(client, queue, payload=b"result")
    before = dict(client.counters)
    with pytest.raises(RuntimeError, match="output"):
        queue._reopen()
    msg = queue.output.try_peek()
    assert msg is not None
    with pytest.raises(RuntimeError, match="output"):
        queue._reopen()
    assert client.counters == before
    output = bytearray(6)
    queue.output.read_into(msg, output)
    queue.output.release(msg)
    assert output == b"result"

    queue._reopen()
    assert queue.chip_task_arg_scalars() == binding
    assert all(value == 0 for value in client.counters.values())
    assert queue.output.try_peek() is None
    assert queue.input.try_enqueue(b"new", 3)
    assert client.counters[queue.layout.input_desc_tail_offset] == 1
    assert client.payload[queue.layout.input_arena_offset : queue.layout.input_arena_offset + 3] == b"new"


@pytest.mark.parametrize("free_first", [False, True])
def test_release_reclaims_queue_once_and_prevents_reuse(queue_owner, monkeypatch, free_first):
    _, worker, client = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    _leave_host_access(worker)
    release = Mock(wraps=worker._dispatch_delegated_release)
    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
    if free_first:
        queue.free()
        release.assert_not_called()
        assert not queue.region.expired
    worker._release_owned_worker_chip_queue(queue)
    assert queue.region.expired
    release.assert_called_once()
    client.requests.clear()
    for operation in (
        queue.chip_task_arg_scalars,
        lambda: queue.input.try_enqueue(None, 0),
        queue.output.try_peek,
        queue._reopen,
    ):
        with pytest.raises(RuntimeError, match="released|expired"):
            operation()
    assert not client.requests
    worker._release_owned_worker_chip_queue(queue)
    worker._close_worker_chip_orch_comm()
    release.assert_called_once()


def test_release_rejections_preserve_queue(queue_owner):
    _, worker, _ = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    binding = queue.chip_task_arg_scalars()
    with Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])) as other:
        with pytest.raises(RuntimeError, match="belongs to another Worker"):
            other._release_owned_worker_chip_queue(queue)
    with pytest.raises(RuntimeError, match="leave the active control or Host access scope"):
        worker._release_owned_worker_chip_queue(queue)
    _leave_host_access(worker)
    handle = RunHandle(worker, 1, ())
    worker._accepted_run_handles.add(handle)
    try:
        with pytest.raises(RuntimeError, match="still in flight"):
            worker._release_owned_worker_chip_queue(queue)
    finally:
        worker._accepted_run_handles.remove(handle)
    assert queue.chip_task_arg_scalars() == binding
    worker._release_owned_worker_chip_queue(queue)


def test_failed_queue_release_replays_error_without_retry(queue_owner, monkeypatch):
    _, worker, _ = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    _leave_host_access(worker)
    release = Mock(side_effect=RuntimeError("injected release failure"))
    monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
    with pytest.raises(RuntimeError) as first:
        worker._release_owned_worker_chip_queue(queue)
    with pytest.raises(RuntimeError) as second:
        worker._release_owned_worker_chip_queue(queue)
    assert first.value is second.value
    worker._close_worker_chip_orch_comm()
    release.assert_called_once()


def test_per_orch_queue_cannot_reopen_or_be_released_by_worker(queue_owner):
    orch, worker, _ = queue_owner
    queue = orch.create_worker_chip_queue(**_CONFIG)
    with pytest.raises(RuntimeError, match="not worker-owned"):
        worker._release_owned_worker_chip_queue(queue)
    assert queue.try_request_stop()
    with pytest.raises(RuntimeError, match="worker-owned"):
        queue._reopen()
    assert not queue.input.try_enqueue(None, 0)


def test_partial_cursor_reset_is_terminal(queue_owner, monkeypatch):
    _, worker, client = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    assert queue.try_request_stop()
    client.counters[queue.layout.input_desc_head_offset] = 1

    def fail_reset(handle, offset, value, op):
        if offset == queue.layout.input_desc_tail_offset and value == 0:
            raise RuntimeError("cursor reset failed")
        client.counter_notify(handle, offset, value, op)

    monkeypatch.setattr(comm_region, "_region_counter_notify", fail_reset)
    with pytest.raises(RuntimeError, match="cursor reset failed"):
        queue._reopen()
    assert client.counters[queue.layout.initiator_abort_offset] == 1
    with pytest.raises(RuntimeError, match="cursor reset failed"):
        queue.chip_task_arg_scalars()


def test_failed_run_rejects_queue_without_touching_memory(queue_owner):
    _, worker, client = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    instance = queue.region._instance
    session, transaction = instance._allocation_identity
    error = RuntimeError(
        f"SPSC queue endpoint error [session=0x{int.from_bytes(session, 'little'):016x} transaction={transaction}]"
    )
    assert worker._poison_spsc_queue_from_endpoint_error(error, _RunResources())
    assert instance.data_plane_error is error
    assert worker._ordered_cleanup_error is None
    client.requests.clear()
    with pytest.raises(RuntimeError, match="previous run failed"):
        queue.chip_task_arg_scalars()
    with pytest.raises(RuntimeError, match="previous run failed"):
        queue.output.try_peek()
    assert not client.requests


def test_worker_buffer_is_visible_to_queue_inside_a_later_run(queue_owner):
    _, worker, _ = queue_owner
    queue = worker._create_owned_worker_chip_queue(**_CONFIG)
    host = worker.create_buffer(8)
    try:
        worker._register_worker_chip_orch_comm_host_buffer(host)
        worker._building_run_resources = _RunResources()
        with pytest.raises(ValueError, match="not registered"):
            queue.input.try_enqueue(replace(host), 8)
        assert queue.input.try_enqueue(host, 8)
        assert not worker._building_run_resources.worker_chip_orch_comm_host_buffers
        worker._building_run_resources = None
        worker._close_worker_chip_orch_comm()
        with pytest.raises(ValueError, match="not registered"):
            worker._validate_worker_chip_orch_comm_host_buffer(host)
    finally:
        worker._building_run_resources = None
        host.close()
