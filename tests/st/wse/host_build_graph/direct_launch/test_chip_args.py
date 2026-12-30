# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise every WSE entry argument across direct and local mailbox submissions."""

import struct
from pathlib import Path

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, GroupTaskArgs, TaskArgs, TensorArgType, TensorTransfer
from simpler.wse import chip_arg_limits as limits

from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.parametrize(
    ("route", "tensors", "scalars"),
    [
        pytest.param("direct", limits.MAX_TENSOR_ARGS, 0, id="tensors-only"),
        pytest.param("direct", 512, 512, id="balanced"),
        pytest.param("direct", limits.MAX_TENSOR_ARGS, limits.MAX_SCALAR_ARGS, id="direct"),
        pytest.param("mailbox", limits.MAX_TENSOR_ARGS, limits.MAX_SCALAR_ARGS, id="mailbox"),
        pytest.param("group", limits.MAX_TENSOR_ARGS, limits.MAX_SCALAR_ARGS, id="group"),
    ],
)
def test_full_chip_signature(st_platform, st_device_ids, route, tensors, scalars):
    signature = [D.IN] * (tensors - 1) + [D.OUT] + [D.SCALAR] * scalars
    program = build_callable(st_platform, Path(__file__).parent / "kernels", "chip_args.cpp", signature, [])
    chip = WorkerSpec(2, device_id=st_device_ids[0])
    spec = chip if route == "direct" else WorkerSpec(3, children=[chip])
    with Worker(spec, platform=st_platform, runtime="host_build_graph") as worker:
        entry = worker.register(program)
        worker.init()
        # Distinct views share one mapping. Only the last tensor is writable.
        storage = worker.create_buffer(4 * tensors)
        storage.shm.buf[:] = struct.pack(f"={tensors}I", *range(1, tensors), 0)
        args = GroupTaskArgs() if route == "group" else TaskArgs()
        for i in range(tensors):
            view = storage.tensor((1,), DataType.UINT32, byte_offset=4 * i)
            tag = TensorArgType.OUTPUT_EXISTING if i == tensors - 1 else TensorArgType.INPUT
            args.add_tensor(view, tag, transfer=TensorTransfer.NONE)
        for value in range(1, scalars + 1):
            args.add_scalar(value)

        def dispatch(orch, _args, config):
            if route == "group":
                orch.submit_next_level_group(entry, args, config, workers=[0])
            else:
                orch.submit_next_level(entry, args, config, worker=0)

        if route == "direct":
            worker.run(entry, args)
        else:
            worker.run(worker.register(dispatch, kind="orch"))
        expected = sum(i * i for i in range(1, tensors)) + sum(i * i for i in range(1, scalars + 1))
        expected &= 0xFFFF_FFFF
        assert struct.unpack_from("=I", storage.shm.buf, 4 * (tensors - 1))[0] == expected
        worker.release_buffer(storage)


def test_fixed_sram_arguments_above_common_limit(st_platform, st_device_ids):
    count = limits.MAX_TENSOR_ARGS
    root = Path(__file__).resolve().parents[1]
    program = build_callable(
        st_platform,
        root,
        "direct_launch/kernels/chip_args.cpp",
        [D.IN] * (count - 1) + [D.OUT],
        [("vector_example/kernels/aiv/kernel_add.cpp", [D.IN, D.IN, D.OUT])],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        entry = worker.register(program)
        values = [torch.full((128 * 128,), v) for v in (0.0, 2.0, 3.0, -1.0)]
        windows = [layout_view(worker, value.nbytes, core=i) for i, value in enumerate(values)]
        try:
            for window, value in zip(windows, values, strict=True):
                copy_to(worker, window, value)
            args = TaskArgs()
            # A zero input fills unused slots. The kernel reads the first slot
            # beyond the default capacity and the last input, then writes the last slot.
            slots = {256: 1, count - 2: 2, count - 1: 3}
            for i in range(count):
                tensor = windows[slots.get(i, 0)].tensor(shapes=(values[0].numel(),), dtype=DataType.FLOAT32)
                args.add_tensor(tensor, TensorArgType.OUTPUT_EXISTING if i == count - 1 else TensorArgType.INPUT)
            worker.run(entry, args)
            copy_from(worker, values[3], windows[3])
            torch.testing.assert_close(values[3], values[1] + values[2], rtol=0, atol=0)
        finally:
            for window in windows:
                release_view(worker, window)
