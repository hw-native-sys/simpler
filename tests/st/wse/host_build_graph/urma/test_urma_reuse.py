# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse one SRAM slot per direction for 40 two-stage layers in one grouped launch."""

import contextlib
from enum import IntEnum
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.urma.test_urma import GUARD, _read, _worker

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(2),
]

CAPACITY = 260 * 1024
ROUNDS = 40 * 2


class Mode(IntEnum):
    WRITE = 0
    OVERSIZE = 1
    READ = 2


def _run(program, devices, mode):
    worker = _worker(devices)
    entry = worker.register(program)
    participants = [1, 0]
    bindings, buffers = [], []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=participants)

    try:
        worker.init()
        for child in participants:
            memory = worker.device_memory(worker_id=child)
            src, dst = memory.get_base_addr(coreid=2), memory.get_base_addr(coreid=8)
            ack, ready = src + CAPACITY, dst + CAPACITY
            history = ready + 64
            buffers.append((src, dst, ack, ready, history))
            upload(worker, dst, np.full(CAPACITY // 4, GUARD, dtype="<u4"))
            upload(worker, ack, np.zeros(2, dtype="<u4"))
            upload(worker, ready, np.zeros(2, dtype="<u4"))
            upload(worker, history, np.full(ROUNDS, GUARD, dtype="<u4"))

        for rank, local in enumerate(buffers):
            peer_rank = 1 - rank
            args = TaskArgs()
            for address, words in zip(local, (CAPACITY // 4, CAPACITY // 4, 2, 2, ROUNDS)):
                args.add_tensor(address.tensor((words,), DataType.UINT32), TensorArgType.INOUT)
            for scalar in (peer_rank, int(mode), ROUNDS):
                args.add_scalar(scalar)
            for address in (*local[:4], *buffers[peer_rank][:4]):
                args.add_scalar(address.l2_addr)
            bindings.append(args)

        handle = worker.register(launch, kind="orch")
        if mode == Mode.OVERSIZE:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=90)
            return

        worker.submit(handle).wait(timeout=90)
        for rank, (_, _, ack, ready, history) in enumerate(buffers):
            np.testing.assert_array_equal(_read(worker, ack, 2), [ROUNDS, ROUNDS if rank == 0 else 0])
            np.testing.assert_array_equal(_read(worker, ready, 2), [ROUNDS, ROUNDS if rank == 1 else 0])
            expected = np.arange(1, ROUNDS + 1, dtype="<u4") * 1000000
            expected += np.tile(np.array([240, 256, 260, 240], dtype="<u4") * 256 - 1, ROUNDS // 4)
            if rank == 0:
                expected += 100000
            else:
                expected[3::4] = 0
            np.testing.assert_array_equal(_read(worker, history, ROUNDS), expected)
    finally:
        with contextlib.suppress(RuntimeError) if mode == Mode.OVERSIZE else contextlib.nullcontext():
            worker.close()


@pytest.mark.parametrize("mode", [Mode.WRITE, Mode.READ], ids=["write", "read"])
def test_urma_sram_reuse(st_platform, st_device_ids, capfd, mode):
    signature = [D.INOUT] * 5 + [D.SCALAR] * 11
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "reuse_orchestration.cpp",
        signature,
        [("reuse_exchange.cpp", signature)],
    )
    if mode == Mode.WRITE:
        # The rejected single request poisons the lane. Reopen for the legal three-part transfer.
        _run(program, st_device_ids, Mode.OVERSIZE)
        assert "invalid WSE URMA transfer" in capfd.readouterr().err
    _run(program, st_device_ids, mode)
