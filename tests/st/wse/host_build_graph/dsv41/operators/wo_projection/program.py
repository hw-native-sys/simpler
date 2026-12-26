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

from ...common.host_binding import physical_core_words, preparation
from ...common.tensor_transfer import Endpoint
from ...common.topology import device_id, placement_override
from ..wo_input import program as input_program
from .kernels.orchestration import deploy as N

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None, compensated_wo_a=False):
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 7 + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore" / ("compensated.cpp" if compensated_wo_a else "standard.cpp")),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def prepare(worker, inputs, *, device_ids=None, placement=None, pending=None, batch=None, group_id=0):
    """Pack NZ weights by projection rank and join the producer's SRAM plan."""
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    raw = {name: np.asarray(inputs[name], dtype="u1") for name in ("wa", "sa", "wb", "sb")}
    weights = dict(
        wa=raw["wa"].reshape(64, 4, 4096, 32).transpose(0, 2, 1, 3),
        sa=raw["sa"].transpose(0, 2, 1, 3).reshape(64, 128, 128),
        wb=raw["wb"].transpose(1, 0, 2).reshape(64, 128, 5120),
        sb=raw["sb"].reshape(64, 2, 5120, 2).transpose(0, 2, 1, 3),
    )
    sources = activations = None
    if pending is not None:
        if pending["worker"] is not worker or (device,) != pending["device_ids"]:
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
        binding = N.prepare(active, weights, activations, device_ids=device, placement=placement, sources=sources)
        if batch is None:
            binding["root_args"] = (arguments(binding, group_id=group_id),)
        return binding


def arguments(binding, *, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO projection requires its 80-owner Group ID")
    if len(binding["projections"]) != 80 or sorted(r for r in binding["projections"] if r is not None) != list(
        range(64)
    ):
        raise ValueError("WO requires each ordered projection shard exactly once")
    args = TaskArgs()
    for tensor in binding["arenas"]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for tensor in binding["tables"]:
        args.add_tensor(tensor, TensorArgType.INPUT)
    mask_lo = mask_hi = 0
    ranks = []
    for slot, (rank, fields) in enumerate(zip(binding["projections"], binding["operands"], strict=True)):
        if (rank is None) != (fields is None):
            raise ValueError("WO projection and operand roles differ")
        if rank is None:
            continue
        if slot < 64:
            mask_lo |= 1 << slot
        else:
            mask_hi |= 1 << (slot - 64)
        ranks.append(rank)
        for tensor in fields:
            args.add_tensor(tensor, TensorArgType.INPUT)
    cores = tuple(binding["cores"][slot % 4][slot // 4] for slot in range(80))
    for scalar in (
        group_id,
        int(binding["exchange"]),
        mask_lo,
        mask_hi,
        *physical_core_words(ranks),
        *physical_core_words(cores),
    ):
        args.add_scalar(scalar)
    return args


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform=platform,
        signature=[D.INOUT] * 80 + [D.IN] * 464 + [D.SCALAR] * 22,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(_ORCHESTRATION), build_dir=build_dir
        ),
        children=[(101, build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))],
    )


def launch(worker, handle, binding, config=None):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(handle, binding["root_args"][0], config)


def output_bindings(worker, binding):
    if worker is not binding["worker"]:
        raise ValueError("WO outputs belong to a different Worker")
    return {
        "attention_out": tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in binding["outputs"])
    }


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, operands=tuple(binding["outputs"]), completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
