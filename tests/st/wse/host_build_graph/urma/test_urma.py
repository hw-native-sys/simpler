# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cross-Device URMA with raw addresses and registered Batcher GM windows."""

from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dma.test_dma_lifetime import upload
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.urma.program import init_windows, make_worker, read_words, register_group

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]

WORDS = 20481
NBYTES = WORDS * 4
GUARD = 0xFFFFFFFF
KERNELS = Path(__file__).parent / "kernels"


def _exchange(program, devices, members, *, invalid=False):
    # Only the first and last group ranks exchange data.
    peers = {0: len(members) - 1, len(members) - 1: 0}
    with make_worker(devices) as worker:
        entry = worker.register(program)
        windows = init_windows(worker, 4 * WORDS, participants={members[0], members[-1]})
        bindings, regions = [], []
        for rank, child in enumerate(members):
            mem = worker.device_memory(worker_id=child)
            sram, gm, window = mem.get_base_addr(coreid=2), mem.get_base_addr("global"), windows[child]
            regions.append((sram, gm, window))
            args = TaskArgs()
            for addr, words in ((sram, 2 * WORDS), (gm, 2 * WORDS), (window, 4 * WORDS)):
                args.add_tensor(addr.tensor((words,), DataType.UINT32), TensorArgType.INOUT)
            mirror = gm if invalid and rank == 0 else window
            for value in (peers.get(rank, -1), sram.base, gm.base, mirror.base, NBYTES):
                args.add_scalar(value)
            bindings.append(args)

        handle = register_group(worker, entry, bindings, members)
        for epoch in range(2):
            payloads = []
            for rank, (sram, gm, window) in enumerate(regions):
                data = np.arange(4 * WORDS, dtype=np.uint32).reshape(2, 2, WORDS) + epoch * 1000000 + rank * 100000
                payloads.append(data)
                local, remote = data.copy(), data.copy()
                local[:, 1] = GUARD
                remote[:, 0] = GUARD
                upload(worker, sram, local[0])
                upload(worker, gm, local[1])
                upload(worker, window, remote)

            worker.submit(handle).wait(timeout=60)
            for rank, (sram, gm, window) in enumerate(regions):
                local, remote = payloads[rank].copy(), payloads[rank].copy()
                local[:, 1] = payloads[peers[rank]][:, 1] if rank in peers else GUARD
                remote[:, 0] = payloads[peers[rank]][:, 0] if rank in peers else GUARD
                np.testing.assert_array_equal(read_words(worker, sram, 2 * WORDS), local[0].ravel())
                np.testing.assert_array_equal(read_words(worker, gm, 2 * WORDS), local[1].ravel())
                np.testing.assert_array_equal(read_words(worker, window, 4 * WORDS), remote.ravel())


@pytest.fixture
def exchange_program(st_platform):
    signature = [D.INOUT] * 3 + [D.SCALAR] * 5
    return build_callable(st_platform, KERNELS, "orchestration.cpp", signature, [("exchange.cpp", signature)])


@pytest.mark.device_count(3)
def test_urma_rank_order_and_sparse_subgroup(exchange_program):
    """Two PEs on each chip address group ranks distinct from physical IDs and worker indices."""
    _exchange(exchange_program, [32768, 17, 70001], [2, 0])


@pytest.mark.device_count(3)
def test_urma_abort_then_reopen(exchange_program, st_device_ids, capfd):
    """Reject a GM mirror, then reuse the devices with an unregistered idle group member."""
    with pytest.raises(RuntimeError):
        _exchange(exchange_program, st_device_ids, [0, 1, 2], invalid=True)
    assert "WSE URMA mirror exceeds win_buffer" in capfd.readouterr().err
    _exchange(exchange_program, st_device_ids, [0, 1, 2])
