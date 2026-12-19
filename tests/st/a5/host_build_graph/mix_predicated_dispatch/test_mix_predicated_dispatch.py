#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate a shared predicate verdict and completion for every MIX role."""

import functools
import os

import pytest
import torch
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import Worker

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = "host_build_graph"
ORCHESTRATION_SOURCE = os.path.join(HERE, "kernels", "orchestration", "mix_predicated_dispatch_orch.cpp")
AIC_SOURCE = os.path.join(HERE, "kernels", "aic", "mix_sentinel_aic.cpp")
AIV0_SOURCE = os.path.join(HERE, "kernels", "aiv", "mix_sentinel_aiv0.cpp")
AIV1_SOURCE = os.path.join(HERE, "kernels", "aiv", "mix_sentinel_aiv1.cpp")
GATE_SOURCE = os.path.join(HERE, "..", "predicated_dispatch", "kernels", "aic", "kernel_write_gate.cpp")
WITNESS_SOURCE = os.path.join(HERE, "kernels", "aic", "mix_witness_aic.cpp")

FLOATS_PER_CACHE_LINE = 16
MIX_MASKS = (3, 5, 6, 7)
SHAPES = [(mask, 1) for mask in MIX_MASKS] + [(mask, 2) for mask in (1, 2, 4, *MIX_MASKS)] + [(7, 32)]
_SIM_SHAPES = frozenset({(7, 1), (1, 2)})
_PER_PR_SHAPES = frozenset({(7, 1), (6, 1), (1, 2)})

pytestmark = [pytest.mark.platforms(["a5sim", "a5"])]


def _shape_params():
    for mask, blocks in SHAPES:
        marks = [] if (mask, blocks) in _SIM_SHAPES else [pytest.mark.platforms(["a5"])]
        if (mask, blocks) not in _PER_PR_SHAPES:
            marks.append(pytest.mark.manual(["a5"]))
        yield pytest.param(mask, blocks, marks=marks)


@functools.cache
def _build_callable(platform: str) -> ChipCallable:
    compiler = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = list(compiler.get_orchestration_include_dirs(RUNTIME)) + [
        str(compiler.project_root / "src" / "common")
    ]

    def incore(source, core_type, signature):
        binary = compiler.compile_incore(
            source_path=source,
            core_type=core_type,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=include_dirs,
        )
        # Onboard loads raw code, so the ELF wrapper must come off first;
        # sim consumes the ELF as-is. scene_test.py:1852 makes the same split.
        if not platform.endswith("sim"):
            binary = extract_text_section(binary)
        return CoreCallable.build(signature=signature, binary=binary)

    three_inout = [ArgDirection.INOUT] * 3
    witness_sig = [ArgDirection.IN] * 3 + [ArgDirection.INOUT] + [ArgDirection.IN] * 3
    orchestration = compiler.compile_orchestration(runtime_name=RUNTIME, source_path=ORCHESTRATION_SOURCE)
    return ChipCallable.build(
        signature=[ArgDirection.INOUT] * 5 + [ArgDirection.IN] * 3,
        func_name="aicpu_orchestration_entry",
        binary=orchestration,
        children=[
            (0, incore(AIC_SOURCE, "aic", three_inout)),
            (1, incore(AIV0_SOURCE, "aiv", three_inout)),
            (2, incore(AIV1_SOURCE, "aiv", three_inout)),
            (3, incore(GATE_SOURCE, "aic", [ArgDirection.INOUT, ArgDirection.IN])),
            (4, incore(WITNESS_SOURCE, "aic", witness_sig)),
        ],
    )


def run_counts(worker, handle, mask, blocks, counts, config_for_count, before_run=None):
    elements = blocks * FLOATS_PER_CACHE_LINE
    roles = [torch.full((elements,), -1.0, dtype=torch.float32) for _ in range(3)]
    status = [torch.full((1,), -1, dtype=torch.int32) for _ in range(2)]
    values = (*roles, *status)
    sentinels = (11, 22, 33)
    assert len(roles) == len(sentinels)
    memory = worker.device_memory()
    storage = []
    receipts = []
    try:
        for value in values:
            storage.append(memory.malloc(value.nbytes))
        assert len(storage) == len(values)
        buffers = tuple(zip(storage, values))
        for ordinal, count in enumerate(counts):
            args = TaskArgs()
            for buffer, value in buffers:
                value.fill_(-1)
                worker.copy_to(buffer, value)
                dtype = DataType.INT32 if value.dtype == torch.int32 else DataType.FLOAT32
                args.add_tensor(buffer.tensor(shapes=tuple(value.shape), dtype=dtype), TensorArgType.INOUT)
            for scalar in (count, mask, blocks):
                args.add_scalar(scalar)
            config = config_for_count(ordinal, count)
            if before_run is not None:
                before_run(ordinal, count)
            worker.run(handle, args, config)
            assert worker.scheduler_runtime_mode == 5
            for buffer, value in buffers:
                worker.copy_from(value, buffer)
            for role, (value, sentinel) in enumerate(zip(roles, sentinels)):
                expected = torch.full_like(value, -1)
                if count > 0 and mask & (1 << role):
                    rows = expected.view(blocks, FLOATS_PER_CACHE_LINE)
                    rows[:, 0] = sentinel
                    rows[:, 1] = torch.arange(blocks, dtype=torch.float32)
                    rows[:, 2] = blocks
                assert torch.equal(value.view(torch.int32), expected.view(torch.int32)), (ordinal, count, role)
            assert status[0].item() == count
            assert status[1].item() == count + 101
            receipts.append(
                {
                    "count": count,
                    "written_roles": (bin(mask).count("1") * blocks if count else 0),
                    "retired": status[1].item(),
                }
            )
        return receipts
    finally:
        for buffer in storage:
            memory.free(buffer)


def _call_config(mask: int, blocks: int) -> CallConfig:
    config = CallConfig()
    config.outer_calendar_hash = (blocks << 3) | mask
    return config


@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.parametrize("mask,blocks", list(_shape_params()))
def test_predicated_cooperative_task_retires(st_platform, st_device_ids, mask, blocks):
    worker = Worker(level=2, platform=st_platform, runtime=RUNTIME, device_id=int(st_device_ids[0]))
    try:
        handle = worker.register(_build_callable(st_platform))
        worker.init()
        run_counts(worker, handle, mask, blocks, (0, blocks, 0, blocks), lambda *_: _call_config(mask, blocks))
    finally:
        worker.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *os.sys.argv[1:]]))
