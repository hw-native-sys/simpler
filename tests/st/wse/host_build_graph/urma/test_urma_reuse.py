# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One grouped launch across two default single-Device domains, reusing SRAM for 40 two-stage layers."""

import contextlib
import re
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
    bindings, windows = [], []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=[0, 1])

    try:
        worker.init()
        for child in range(2):
            memory = worker.device_memory(worker_id=child)
            src, dst = memory.get_base_addr(coreid=2), memory.get_base_addr(coreid=8)
            ack, ready = src + CAPACITY, dst + CAPACITY
            history = ready + 64
            args = TaskArgs()
            for window, words in ((src, CAPACITY // 4), (dst, CAPACITY // 4), (ack, 2), (ready, 2), (history, ROUNDS)):
                args.add_tensor(window.tensor(shapes=(words,), dtype=DataType.UINT32), TensorArgType.INOUT)
            upload(worker, dst, np.full(CAPACITY // 4, GUARD, dtype="<u4"))
            upload(worker, ack, np.zeros(2, dtype="<u4"))
            upload(worker, ready, np.zeros(2, dtype="<u4"))
            upload(worker, history, np.full(ROUNDS, GUARD, dtype="<u4"))
            args.add_scalar(devices[1 - child])
            args.add_scalar(int(mode))
            bindings.append(args)
            windows.append((ack, ready, history))
        handle = worker.register(launch, kind="orch")
        if mode == Mode.OVERSIZE:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=90)
            return

        worker.submit(handle).wait(timeout=90)
        for child, (ack, ready, history) in enumerate(windows):
            # Only the higher Device pauses; the lower Device releases it each round.
            np.testing.assert_array_equal(_read(worker, ack, 2), [ROUNDS, ROUNDS if child == 0 else 0])
            np.testing.assert_array_equal(_read(worker, ready, 2), [ROUNDS, ROUNDS if child == 1 else 0])
            expected = np.arange(1, ROUNDS + 1, dtype="<u4") * 1000000
            # Each consumer records its last valid word, or zero if no row was consumed.
            expected += np.tile(np.array([240, 256, 260, 240], dtype="<u4") * 256 - 1, ROUNDS // 4)
            if child == 0:
                expected += 100000
            else:
                expected[3::4] = 0
            np.testing.assert_array_equal(_read(worker, history, ROUNDS), expected)
    finally:
        with contextlib.suppress(RuntimeError) if mode == Mode.OVERSIZE else contextlib.nullcontext():
            worker.close()


@pytest.mark.parametrize("mode", [Mode.WRITE, Mode.READ], ids=["write", "read"])
def test_urma_sram_reuse(st_platform, st_device_ids, capfd, mode):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "reuse_orchestration.cpp",
        [D.INOUT] * 5 + [D.SCALAR] * 2,
        [("reuse_exchange.cpp", [D.INOUT] * 5 + [D.SCALAR] * 3)],
    )
    devices = sorted(st_device_ids)
    if mode == Mode.WRITE:
        # A rejected request can poison the lane. Reopen before running the legal split transfers.
        _run(program, devices, Mode.OVERSIZE)
        error = capfd.readouterr().err
        assert re.search(r"URMA.*(?:256|262144|payload|too large|size limit)", error, re.IGNORECASE), error
    _run(program, devices, mode)
