# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Ordinary local DMA uses a fixed GM view and managed SRAM without URMA requests."""

from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_managed_gm_to_sram_dma(st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "managed_alloc_orchestration.cpp",
        [D.IN, D.INOUT],
        [("managed_alloc_copy.cpp", [D.IN, D.INOUT])],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        entry = worker.register(program)
        worker.init()
        memory = worker.device_memory()
        (dst_prefix,) = memory.alloc_local([6], shape=(257,), dtype=DataType.UINT8)
        source = memory.urma_alloc("global", offset=128, shape=(16,), dtype=DataType.UINT32)
        assert source.identity == memory.get_base_addr(memory="global").identity
        target = memory.urma_alloc("local", coreid=6, shape=(20,), dtype=DataType.UINT32)
        assert source.base == memory.get_base_addr(memory="global").base + 128
        assert target.base == memory.get_base_addr(coreid=6).base + 384

        source_data = array("I", range(100, 116))
        guard = 0xFFFFFFFF
        expected = array("I", [guard]) * 20
        for row in range(3):
            expected[row * 7 : row * 7 + 4] = source_data[row * 6 : row * 6 + 4]
        worker.copy_to(source, source_data)
        worker.copy_to(target, array("I", [guard]) * 20)

        args = TaskArgs()
        args.add_tensor(source.tensor((16,), DataType.UINT32), TensorArgType.INPUT)
        args.add_tensor(target.tensor((20,), DataType.UINT32), TensorArgType.INOUT)
        worker.submit(entry, args).wait(timeout=30)
        actual = array("I", [0]) * 20
        worker.copy_from(actual, target)
        assert actual == expected
        original = array("I", [0]) * 16
        worker.copy_from(original, source)
        assert original == source_data

        memory.urma_free(source)
        memory.free_local((target,))
        memory.urma_free(dst_prefix)
