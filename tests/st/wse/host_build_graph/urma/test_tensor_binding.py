# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Ordinary and replayed Graph tasks bind peer Tensors from their owning Device."""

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
]

KERNELS = Path(__file__).parent / "kernels"
# Rank, operation, byte count, 2D data view and 1D counter view.
SCALARS = [D.SCALAR] * (3 + 4 + 3)


@pytest.mark.device_count(2)
@pytest.mark.parametrize("graph", [False, True], ids=["ordinary", "graph-replay"])
@pytest.mark.parametrize("read", [False, True], ids=["write", "read"])
def test_tensor_peer_binding(st_platform, st_device_ids, graph, read):
    """Copy pitched views or run a Graph, its replay and an independent ordinary copy."""
    sizes = (32, 64, 48) if graph else (48,)
    program = build_callable(
        st_platform,
        KERNELS,
        "orchestration.cpp",
        [D.INOUT] * (2 * len(sizes)) + SCALARS * len(sizes),
        [("tensor_binding.cpp", [D.INOUT, D.INOUT, *SCALARS])],
        entry_prefix="tensor_graph" if graph else "tensor_binding",
    )
    with make_worker(reversed(st_device_ids)) as worker:
        entry = worker.register(program)
        worker.init()
        memories = [worker.device_memory(worker_id=rank) for rank in range(2)]
        initial = np.full(24, 0xDEADBEEF, dtype=np.uint32)
        bindings = [TaskArgs(), TaskArgs()]
        outputs = []
        for i, size in enumerate(sizes):
            source = np.arange(24, dtype=np.uint32) + 100 * (i + 1)
            if graph:
                data = [m.get_base_addr(coreid=2) + 1024 + i * 256 for m in memories]
                counters = [addr + 1024 for addr in data]
            else:
                counters = [m.urma_alloc("local", coreid=2, shape=(1,), dtype=DataType.UINT32) for m in memories]
                data = [
                    memories[0].get_base_addr(memory="global") + 1024,
                    memories[1].urma_alloc("local", coreid=2, shape=(24,), dtype=DataType.UINT32),
                ]
            for rank, args in enumerate(bindings):
                upload(worker, data[rank], initial if rank else source)
                upload(worker, counters[rank], np.zeros(1, dtype=np.uint32))
                view = (
                    data[rank].tensor((2, 12), DataType.UINT32)
                    if graph
                    else data[rank].tensor((3, 4), DataType.UINT32, strides=(6 - rank, 1))
                )
                args.add_tensor(view, TensorArgType.INOUT)
                args.add_tensor(counters[rank].tensor((1,), DataType.UINT32), TensorArgType.INOUT)
            expected = initial.copy()
            if graph:
                src, dst = (2, 0) if read else (0, 2)
                expected[dst : dst + size // 4] = source[src : src + size // 4]
            else:
                for row in range(3):
                    expected[row * 5 : row * 5 + 4] = source[row * 6 : row * 6 + 4]
            outputs.append((data[1], counters[1], expected, size))

        for rank, args in enumerate(bindings):
            peer = bindings[1 - rank]
            for i, size in enumerate(sizes):
                args.add_scalar(rank)
                args.add_scalar(int(read))
                args.add_scalar(size)
                args.add_peer_tensor(peer.tensor(2 * i), TensorArgType.INPUT if read else TensorArgType.OUTPUT)
                args.add_peer_tensor(peer.tensor(2 * i + 1), TensorArgType.OUTPUT)

        if graph:
            bindings = [args.snapshot_for_replay() for args in bindings]
        worker.submit(register_group(worker, entry, bindings)).wait(timeout=60)
        for address, counter, expected, size in outputs:
            np.testing.assert_array_equal(read_words(worker, address, 24), expected)
            np.testing.assert_array_equal(read_words(worker, counter, 1), [size])
        if not graph:
            memories[1].urma_free(data[1])
            for memory, counter in zip(memories, counters, strict=True):
                memory.urma_free(counter)
