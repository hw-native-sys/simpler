# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""URMA uses fixed GM views and ordinary managed SRAM, with L2 addresses on both ends."""

from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]

WORDS = 16


@pytest.mark.device_count(2)
def test_fixed_gm_and_managed_sram_urma_roundtrip(st_platform, st_device_ids):
    """Read and Write use actual distinct logical offsets without a new GM allocator."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "allocated_exchange_orchestration.cpp",
        [D.INOUT, *([D.SCALAR] * 4)],
        [("independent_gm_exchange.cpp", [D.INOUT, *([D.SCALAR] * 4)])],
    )
    devices = list(st_device_ids)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    with worker:
        entry = worker.register(program)
        worker.init()
        gm, sram = [worker.device_memory(worker_id=rank) for rank in (0, 1)]
        # GM retains the application-planned fixed offset; SRAM uses its original allocator.
        (sram_prefix,) = sram.alloc_local([2], shape=(385,), dtype=DataType.UINT8)
        left = gm.urma_alloc("global", offset=256, shape=(WORDS,), dtype=DataType.UINT32)
        right = sram.urma_alloc("local", coreid=2, shape=(WORDS,), dtype=DataType.UINT32)
        assert left.identity == gm.get_base_addr(memory="global").identity
        assert left.l2_addr == gm.get_l2_addr(memory="global") + 256
        assert right.l2_addr == sram.get_l2_addr(coreid=2) + 512
        addresses = [left, right]
        bindings = []

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, CallConfig(), workers=[0, 1])

        handle = worker.register(launch, kind="orch")
        for source, read in ((0, False), (0, True), (1, False), (1, True)):
            expected = np.arange(WORDS, dtype=np.uint32) + 100 * (1 + source) + int(read) * 1000
            bindings.clear()
            for rank, address in enumerate(addresses):
                upload(worker, address, expected if rank == source else np.zeros(WORDS, dtype=np.uint32))
                args = TaskArgs()
                args.add_tensor(address.tensor((WORDS,), DataType.UINT32), TensorArgType.INOUT)
                action = (2 if rank != source else 0) if read else (1 if rank == source else 0)
                for scalar in (addresses[1 - rank].l2_addr, 1 - rank, action, address.l2_addr):
                    args.add_scalar(scalar)
                bindings.append(args)
            worker.submit(handle).wait(timeout=60)
            buffer = worker.create_buffer(WORDS * 4)
            try:
                worker.copy_from(buffer, addresses[1 - source])
                np.testing.assert_array_equal(np.frombuffer(bytes(buffer.host_view()), dtype=np.uint32), expected)
            finally:
                worker.release_buffer(buffer)

        bases, identities = [address.base for address in addresses], [address.identity for address in addresses]
        gm.urma_free(left)
        sram.free_local((right,))
        new_left = gm.urma_alloc("global", offset=256, shape=(WORDS,), dtype=DataType.UINT32)
        (new_right,) = sram.alloc_local([2], shape=(WORDS,), dtype=DataType.UINT32)
        assert [new_left.base, new_right.base] == bases
        assert new_left.identity == identities[0]  # raw GM view; no allocation to revoke
        assert new_right.identity != identities[1]  # actual SRAM allocation, fresh identity
        gm.urma_free(new_left)
        sram.urma_free(new_right)
        sram.urma_free(sram_prefix)
