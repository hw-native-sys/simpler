# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, pack_core_list
from ...common.host_binding import preparation
from ...common.tensor_transfer import Endpoint
from ..wo_input import program as input_program
from .kernels.orchestration import deploy as N


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None, compensated_wo_a=False):
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 8 + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore" / ("compensated.cpp" if compensated_wo_a else "standard.cpp")),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def signature():
    return [D.INOUT] * 20 + [D.IN] * (20 + 16 * 6 + 30) + [D.SCALAR] * (9 + 4 * CORE_LIST_WORDS)


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None, pending=None, batch=None):
    """Pack NZ weights by projection rank and join the producer's SRAM plan."""
    raw = {name: np.asarray(inputs[name], dtype="u1") for name in ("wa", "sa", "wb", "sb")}
    weights = dict(
        wa=raw["wa"].reshape(64, 4, 4096, 32).transpose(0, 2, 1, 3),
        sa=raw["sa"].transpose(0, 2, 1, 3).reshape(64, 128, 128),
        wb=raw["wb"].transpose(1, 0, 2).reshape(64, 128, 5120),
        sb=raw["sb"].reshape(64, 2, 5120, 2).transpose(0, 2, 1, 3),
    )
    sources = activations = None
    if pending is not None:
        if pending["worker"] is not worker or tuple(device_ids) != pending["device_ids"]:
            raise ValueError("WO producer mapping mismatch")
        sources = (
            input_program.resident_outputs(pending)
            if pending["batch"] is batch
            else {
                name: dict(endpoints=values) for name, values in input_program.output_bindings(worker, pending).items()
            }
        )
    elif isinstance(inputs["codes"], dict):
        sources = inputs
    elif isinstance(inputs["codes"], (list, tuple)) and isinstance(inputs["codes"][0], Endpoint):
        sources = {name: dict(endpoints=inputs[name]) for name in ("codes", "scales")}
    else:
        activations = tuple(
            np.asarray(inputs[name], dtype="u1").reshape(8, 8, width).transpose(1, 0, 2)
            for name, width in (("codes", 4096), ("scales", 128))
        )
    with preparation(worker, batch, pending) as active:
        return N.prepare(active, weights, activations, device_ids=device_ids, placement=placement, sources=sources)


def arguments(binding, *, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO projection requires its 80-owner Group ID")
    if len(binding["projections"]) != 80 or sorted(r for r in binding["projections"] if r is not None) != list(
        range(64)
    ):
        raise ValueError("WO requires each ordered projection shard exactly once")
    result = []
    for child in range(4):
        args = TaskArgs()
        for tensor in binding["arenas"][child::4]:
            args.add_tensor(tensor, TensorArgType.INOUT)
        for tensor in binding["tables"][child::4]:
            args.add_tensor(tensor, TensorArgType.INPUT)
        mask, ranks = 0, []
        for block, (rank, fields) in enumerate(
            zip(binding["projections"][child::4], binding["operands"][child::4], strict=True)
        ):
            if (rank is None) != (fields is None):
                raise ValueError("WO projection and operand roles differ")
            if rank is None:
                continue
            mask |= 1 << block
            ranks.append(rank)
            for tensor in fields:
                args.add_tensor(tensor, TensorArgType.INPUT)
        for plan in binding["plans"][child]:
            args.add_tensor(plan, TensorArgType.INPUT)
        if len(ranks) != 16 or mask >> 20:
            raise ValueError("WO requires sixteen projection Blocks per Device")
        for value in (child, *binding["device_ids"], group_id):
            args.add_scalar(value)
        for start in (0, 8):
            args.add_scalar(sum(rank << (6 * i) for i, rank in enumerate(ranks[start : start + 8])))
        args.add_scalar((mask << 1) | int(binding["exchange"]))
        for row in binding["cores"]:
            for word in pack_core_list(row):
                args.add_scalar(word)
        result.append(args)
    return result


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Compile the public callable deployment with the existing source computation."""

    root = Path(build_dir)
    compiler = KernelCompiler(platform)
    core = build_core(platform, build_dir=root / "compute", pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        signature=signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=root,
        ),
        children=[(101, core)],
    )


def output_bindings(worker, binding):
    if worker is not binding["worker"]:
        raise ValueError("WO outputs belong to another Worker")
    return {
        "attention_out": tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in binding["outputs"])
    }


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, operands=tuple(binding["outputs"]), completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }


def launch(worker, program, binding, config=None, *, group_id):
    from ...common.host_binding import launch_grouped  # noqa: PLC0415

    calls = arguments(binding, group_id=group_id)
    return launch_grouped(worker, binding["batch"], lambda: worker.register(program), calls, config)
