# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse one SRAM slot per direction for 40 two-stage layers in one grouped launch."""

from enum import IntEnum
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.urma.program import make_worker, read_words, register_group

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(2),
]

CAPACITY = 260 * 1024
ROUNDS = 40 * 2
GUARD = 0xFFFFFFFF
CONTROL_WORDS = 6


class Mode(IntEnum):
    WRITE = 0
    READ = 1


def _run(program, devices, mode):
    participants = [1, 0]
    bindings, buffers = [], []

    with make_worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        for child in participants:
            memory = worker.device_memory(worker_id=child)
            src, dst = memory.get_base_addr(coreid=2), memory.get_base_addr(coreid=8)
            ack, ready = src + CAPACITY, dst + CAPACITY
            history = ready + 64
            buffers.append((src, dst, ack, ready, history))
            upload(worker, dst, np.full(CAPACITY // 4, GUARD, dtype="<u4"))
            for control in (ack, ready):
                upload(worker, control, np.zeros(CONTROL_WORDS, dtype="<u4"))
            upload(worker, history, np.full(ROUNDS, GUARD, dtype="<u4"))

        for rank, local in enumerate(buffers):
            peer_rank = 1 - rank
            args = TaskArgs()
            extents = (CAPACITY // 4, CAPACITY // 4, CONTROL_WORDS, CONTROL_WORDS, ROUNDS)
            for address, words in zip(local, extents, strict=True):
                args.add_tensor(address.tensor((words,), DataType.UINT32), TensorArgType.INOUT)
            for scalar in (peer_rank, int(mode), ROUNDS):
                args.add_scalar(scalar)
            for address in (*local[:4], *buffers[peer_rank][:4]):
                args.add_scalar(address.l2_addr)
            bindings.append(args)

        handle = register_group(worker, entry, bindings, participants)
        worker.submit(handle).wait(timeout=90)
        for rank, (_, _, ack, ready, history) in enumerate(buffers):
            sizes = np.tile(np.array([240, 256, 260, 240], dtype="<u4"), ROUNDS // 4)
            if rank == 1:
                sizes[3::4] = 0
            # Epoch, gate, their byte counters, outgoing epoch, received payload bytes.
            for address, gated, payload in ((ack, rank == 0, 0), (ready, rank == 1, int(sizes.sum()) * 1024)):
                gate = ROUNDS if gated else 0
                np.testing.assert_array_equal(
                    read_words(worker, address, CONTROL_WORDS), [ROUNDS, gate, ROUNDS * 4, gate * 4, ROUNDS, payload]
                )
            expected = np.arange(1, ROUNDS + 1, dtype="<u4") * 1000000
            expected += (1 - rank) * 100000 + sizes * 256 - 1
            expected[sizes == 0] = 0
            np.testing.assert_array_equal(read_words(worker, history, ROUNDS), expected)


@pytest.mark.parametrize("mode", [Mode.WRITE, Mode.READ], ids=["write", "read"])
def test_urma_sram_reuse(st_platform, st_device_ids, mode):
    signature = [D.INOUT] * 5 + [D.SCALAR] * 11
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "reuse_orchestration.cpp",
        signature,
        [("reuse_exchange.cpp", signature)],
    )
    _run(program, st_device_ids, mode)
