# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run four WSE Sync Agent examples and check what each receiver actually loaded."""

import argparse
from pathlib import Path

import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

KERNELS = Path(__file__).parent / "kernels"
CORES = 4
GATHER_ROUNDS = 2


def build(platform):
    compiler = KernelCompiler(platform)
    signature = [D.IN, *([D.INOUT] * CORES), D.OUT, D.SCALAR]

    def kernel(name, operands):
        image = compiler.compile_incore(
            str(KERNELS / name),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        )
        return CoreCallable.build(signature=operands, binary=image)

    return ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(KERNELS / "orchestration.cpp")),
        children=[(0, kernel("setup.cpp", [D.SCALAR])), (1, kernel("collectives.cpp", signature))],
    )


def cases(tiles):
    yield "two_producers", tiles[:2] + tiles[2:4]
    rounds = tiles[: GATHER_ROUNDS * CORES].reshape(GATHER_ROUNDS, CORES, 32, 32)
    yield "all_gather", rounds[:, None].expand(-1, CORES, -1, -1, -1)
    yield "reduce_sum", tiles[:CORES].sum(dim=0)
    yield "all_to_all", tiles.reshape(CORES, CORES, 32, 32).transpose(0, 1)


def run(platform, device, output):
    program = build(platform)
    with Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        # Small integers keep every FP32 sum exact. Each 32 x 32 Tile has distinct contents.
        tiles = torch.arange(CORES * CORES * 32 * 32, dtype=torch.float32).reshape(-1, 32, 32)
        memory = worker.device_memory()
        source = memory.get_base_addr(memory="global")
        result = source + tiles.nbytes
        empty = torch.full((GATHER_ROUNDS * CORES * 32 * 32,), torch.nan, dtype=torch.float32)
        inboxes = memory.alloc_local(list(range(CORES)), shape=empty.shape, dtype=DataType.FLOAT32)
        worker.copy_to(source, tiles)
        for operation, (name, expected) in enumerate(cases(tiles)):
            actual = torch.full(expected.shape, torch.nan, dtype=expected.dtype)
            for inbox in inboxes:
                worker.copy_to(inbox, empty)
            worker.copy_to(result, actual)
            args = TaskArgs()
            args.add_tensor(source.tensor(shapes=(tiles.numel(),), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            for inbox in inboxes:
                args.add_tensor(inbox.tensor(shapes=empty.shape, dtype=DataType.FLOAT32), TensorArgType.INOUT)
            args.add_tensor(
                result.tensor(shapes=(actual.numel(),), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING
            )
            args.add_scalar(operation)
            config = CallConfig()
            config.output_prefix = str(output / name)
            config.enable_chip_swimlane = 1
            worker.run(handle, args, config)
            worker.copy_from(actual, result)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print(f"{name}  elements={actual.numel()}  max_abs_error={(actual - expected).abs().max().item():g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/sa_collectives"))
    options = parser.parse_args()
    run("wsesim", options.device, options.output)
