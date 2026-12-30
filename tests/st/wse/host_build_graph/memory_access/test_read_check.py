# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check actual SRAM reads even when an operand can legally receive remote stores."""

from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.parametrize(
    "mode",
    range(16),
    ids=[
        "tload",
        "scalar",
        "memcpy",
        "gather",
        "store",
        "before-dma",
        "before-sa",
        "before-tstore",
        "subbyte-store",
        "before-sa-tstore",
        "before-sa-init",
        "unaligned",
        "atomic",
        "dynamic-memcpy",
        "dynamic-memmove",
        "memmove-store",
    ],
)
def test_sram_read_direction(st_platform, st_device_ids, capfd, mode):
    signature = [D.INOUT, D.INOUT, D.SCALAR]
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "read_check_orch.cpp",
        signature,
        [("read_check.cpp", signature)],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        peer, local = worker.device_memory().alloc_local([6, 2], shape=(8,), dtype=DataType.INT32)
        data = array("i", range(0, 32, 4))
        worker.copy_to(local, data)
        sentinel = array("i", [17] * 8)
        worker.copy_to(peer, sentinel)
        args = TaskArgs()
        args.add_tensor(peer.tensor(shapes=(8,), dtype=DataType.INT32), TensorArgType.INOUT)
        args.add_tensor(local.tensor(shapes=(8,), dtype=DataType.INT32), TensorArgType.INOUT)
        args.add_scalar(mode)
        store = mode in (4, 15)
        if not store:
            with pytest.raises(RuntimeError):
                worker.run(handle, args)
            expected = "whole-byte" if mode == 8 else "WSE remote SRAM read"
            error = capfd.readouterr().err
            assert expected in error
        else:
            worker.run(handle, args)
        actual = array("i", [0] * 8)
        worker.copy_from(actual, peer)
        assert actual == (data if store else sentinel)
