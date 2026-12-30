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


def build(platform):
    compiler = KernelCompiler(platform)
    signature = [D.IN, D.INOUT, D.OUT, D.SCALAR]
    image = compiler.compile_incore(
        str(KERNELS / "collectives.cpp"),
        core_type="",
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
    )
    return ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(KERNELS / "orchestration.cpp")),
        children=[(0, CoreCallable.build(signature=signature, binary=image))],
    )


def cases(tiles):
    yield "two_producers", tiles[:2] + tiles[2:4]
    rounds = tiles[:8].reshape(2, CORES, 32, 32)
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
        source = worker.device_memory().get_base_addr(memory="global")
        shared = source + tiles.nbytes
        result = shared + tiles.nbytes
        worker.copy_to(source, tiles)
        for operation, (name, expected) in enumerate(cases(tiles)):
            actual = torch.full(expected.shape, torch.nan, dtype=expected.dtype)
            worker.copy_to(shared, torch.full_like(tiles, torch.nan))
            worker.copy_to(result, actual)
            args = TaskArgs()
            for address, value, role in (
                (source, tiles, TensorArgType.INPUT),
                (shared, tiles, TensorArgType.INOUT),
                (result, actual, TensorArgType.OUTPUT_EXISTING),
            ):
                args.add_tensor(address.tensor(shapes=(value.numel(),), dtype=DataType.FLOAT32), role)
            args.add_scalar(operation)
            config = CallConfig()
            config.output_prefix = str(output / name)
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
