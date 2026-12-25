# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve registered peer Tensor views in ordinary and replayed Graph tasks."""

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

KERNELS = Path(__file__).parent / "kernels"
SIGNATURE = [D.INOUT] * 2 + [D.SCALAR] * 3


@pytest.mark.device_count(2)
@pytest.mark.parametrize("graph", [False, True], ids=["ordinary", "graph-replay"])
@pytest.mark.parametrize("operation", ["write", "read", "read-in-window", "read-outside-window"])
def test_tensor_peer_binding(st_platform, st_device_ids, graph, operation):
    """Copy pitched views or replay a Graph with new data and window slices."""
    read = operation != "write"
    counts = (8, 16) if graph else (12,)
    program = build_callable(
        st_platform,
        KERNELS,
        "orchestration.cpp",
        [D.INOUT] * (2 * len(counts)) + [D.SCALAR] * (3 * len(counts)),
        [("tensor_binding.cpp", SIGNATURE)],
        entry_prefix="tensor_graph" if graph else "single",
    )
    with make_worker(reversed(st_device_ids)) as worker:
        entry = worker.register(program)
        # Byte 256 is inside a 512-byte window and just outside a 256-byte window.
        windows = init_windows(worker, 128 if operation == "read-in-window" else 64)
        if operation in ("read-in-window", "read-outside-window"):
            local = [window + 256 for window in windows]
        else:
            memories = [worker.device_memory(worker_id=i) for i in range(2)]
            local = [mem.get_base_addr(coreid=2) if graph else mem.get_base_addr("global") for mem in memories]
        sources, targets = (windows, local) if read else (local, windows)
        initial = np.full(24, 0xDEADBEEF, dtype=np.uint32)
        bindings = [TaskArgs(), TaskArgs()]
        transfers = []
        for i, count in enumerate(counts):
            offset = i * 128
            source = np.arange(24, dtype=np.uint32) + 100 * (i + 1)
            for rank, args in enumerate(bindings):
                src, dst = sources[rank] + offset, targets[rank] + offset
                upload(worker, src, source if rank == 0 else initial)
                upload(worker, dst, initial)
                for addr, stride in ((src, 6), (dst, 5)):
                    view = (
                        addr.tensor((2, 12), DataType.UINT32)
                        if graph
                        else addr.tensor((3, 4), DataType.UINT32, strides=(stride, 1))
                    )
                    args.add_tensor(view, TensorArgType.INOUT)
            expected = initial.copy()
            if graph:
                src_start, dst_start = (2, 0) if read else (0, 2)
                expected[dst_start : dst_start + count] = source[src_start : src_start + count]
            else:
                for row in range(3):
                    expected[row * 5 : row * 5 + 4] = source[row * 6 : row * 6 + 4]
            transfers.append((targets[1] + offset, expected))

        for rank, args in enumerate(bindings):
            for count in counts:
                for value in (rank, int(read), count):
                    args.add_scalar(value)

        worker.submit(register_group(worker, entry, bindings)).wait(timeout=60)
        for address, expected in transfers:
            np.testing.assert_array_equal(read_words(worker, address, 24), expected)


@pytest.mark.device_count(3)
def test_reuse_peer_views(st_platform, st_device_ids):
    """Write from unregistered Batcher GM to two peers using one mirror Tensor."""
    signature = [D.INOUT] * 2 + [D.SCALAR]
    program = build_callable(
        st_platform, KERNELS, "orchestration.cpp", signature, [("tensor_reuse.cpp", signature)], entry_prefix="single"
    )
    with make_worker(reversed(st_device_ids)) as worker:
        entry = worker.register(program)
        windows = init_windows(worker, 4)
        bindings = []
        for rank, window in enumerate(windows):
            source = worker.device_memory(worker_id=rank).get_base_addr("batcher_gm") + 4096
            upload(worker, source, np.array([10 + rank, 20 + rank], dtype=np.uint32))
            upload(worker, window, np.zeros(4, dtype=np.uint32))
            args = TaskArgs()
            args.add_tensor(source.tensor((2,), DataType.UINT32), TensorArgType.INOUT)
            args.add_tensor(window.tensor((4,), DataType.UINT32), TensorArgType.INOUT)
            args.add_scalar(rank)
            bindings.append(args)
        worker.submit(register_group(worker, entry, bindings)).wait(timeout=60)
        np.testing.assert_array_equal(read_words(worker, windows[0], 4), [0, 0, 0, 0])
        for window in windows[1:]:
            np.testing.assert_array_equal(read_words(worker, window, 4), [0, 10, 20, 0])
