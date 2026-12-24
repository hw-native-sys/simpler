# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""An L3 queue and a registered host buffer serve two distinct chip tasks."""

import pytest
from simpler.worker_chip_message_queue import WorkerChipQueueOpcode

from tests.st.worker.comm_region.templates.spsc_queue._helpers import (
    _INPUT_ARENA_BYTES,
    _OUTPUT_ARENA_BYTES,
    _POST_STOP_MARKER,
    _QUEUE_DEPTH,
    _TIMEOUT_S,
    SUCCESS_PLATFORMS,
    close_owned_workers,
    drain_message,
    echo_payload,
    make_l3_worker,
    submit_queue,
)


@pytest.mark.manual(["a5", "a2a3"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_queue_reopens_after_drain(st_platform, st_device_ids):
    worker, chip = make_l3_worker(st_platform, int(st_device_ids[0]), transport="mailbox")
    primary = None
    try:
        queue = worker._create_owned_worker_chip_queue(
            worker_id=0,
            depth=_QUEUE_DEPTH,
            input_arena_bytes=_INPUT_ARENA_BYTES,
            output_arena_bytes=_OUTPUT_ARENA_BYTES,
        )
        binding = queue.chip_task_arg_scalars()
        host = worker.create_buffer(64)
        worker._register_worker_chip_orch_comm_host_buffer(host)

        def exchange(orch, payload, cfg):
            with pytest.raises(RuntimeError, match="callback"):
                worker._release_owned_worker_chip_queue(queue)
            assert queue.chip_task_arg_scalars() == binding
            submit_queue(orch, chip, queue, cfg)
            with host.host_view() as data:
                data[: len(payload)] = payload
                queue.input.enqueue(host, len(payload), timeout=_TIMEOUT_S)
                data[: len(payload)] = bytes(len(payload))
                message = queue.output.dequeue_into(host, timeout=_TIMEOUT_S)
                assert message.opcode is WorkerChipQueueOpcode.DATA
                assert message.seq == 1
                assert data[: message.payload_nbytes] == payload
            queue.request_stop(timeout=_TIMEOUT_S)
            assert not queue.input.try_enqueue(host, len(payload))
            with pytest.raises(RuntimeError, match="callback"):
                queue._reopen()

        def make_exchange(content):
            message_bytes = echo_payload(content)

            def run_exchange(orch, _args, cfg):
                exchange(orch, message_bytes, cfg)

            return run_exchange

        for body in (b"first", b"second"):
            worker.run(worker.register(make_exchange(body), kind="orch"))
            with pytest.raises(RuntimeError, match="output"):
                queue._reopen()
            with worker._worker_chip_region_host_access():
                opcode, response, _ = drain_message(queue)
                assert opcode is WorkerChipQueueOpcode.DATA
                assert response == _POST_STOP_MARKER
            if body == b"first":
                queue._reopen()
        worker._release_owned_worker_chip_queue(queue)
        assert queue.region.expired
        with pytest.raises(RuntimeError, match="expired|released"):
            queue.output.try_peek()
        worker._release_owned_worker_chip_queue(queue)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)
    assert not worker._worker_chip_orch_comm_host_buffers
    assert queue.region.expired
