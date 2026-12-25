# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reusable compilation/registration interface; Worker ownership stays with the caller."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import EXPERT_UP
from ...common.host_binding import encode_bf16, launch_registered, preparation
from ...common.orchestration.native_arguments import StageViews
from ...common.role_frames import root_arguments
from ...common.tensor_transfer import Endpoint
from ...common.topology import device_id, placement_override
from .kernels.orchestration.deploy import prepare as bind


class Compiler(KernelCompiler):
    def __init__(self, platform, *, recipes_dispatch):
        super().__init__(platform)
        self.recipes_dispatch = recipes_dispatch

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            *(["-DDSV41_GATE_RECIPES_DISPATCH"] if self.recipes_dispatch else []),
        ]


@dataclass
class Program:
    core: object

    orchestration: bytes | None = None

    def register(self, worker, args=None):
        signature = [D.INOUT] * 120 + [D.SCALAR] * 64
        if args is not None:
            signature = [D.INOUT] * 120 + [D.IN] * (args.tensor_count() - 120) + [D.SCALAR] * args.scalar_count()
        return worker.register(
            ChipCallable.build(
                signature=signature,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )

    @property
    def children(self):
        return [(238, self.core)]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, recipes_dispatch=True, standalone=True):
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = Compiler(platform, recipes_dispatch=recipes_dispatch)
    core = CoreCallable.build(
        signature=[D.INOUT] + [D.SCALAR] * 5,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    program = Program(core)
    if standalone:
        source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
        program.orchestration = compiler.compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return program


def prepare(worker, inputs, *, device_ids=None, placement=None, batch=None):
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    producer = inputs.get("hc_binding")
    local = inputs.get("xffn", inputs.get("local"))
    if producer is not None:
        local = producer["outputs"]["xffn"]
    if isinstance(local, dict):
        local = local["endpoints"]
    if isinstance(local, (tuple, list)) and local and isinstance(local[0], Endpoint):
        local = tuple(local)
    else:
        local = np.frombuffer(encode_bf16(local), "<u2").reshape(8, 5120)
    values = dict(
        inputs,
        xffn=local,
        weights=np.frombuffer(encode_bf16(np.asarray(inputs["weights"]).T), "<u2").reshape(5120, 384),
        bias=np.asarray(inputs["bias"], "<f4").reshape(384).tobytes(),
    )
    with preparation(worker, batch, producer) as active:
        result = bind(active, values, device, placement, batch is not None)
        return result


def _header(binding, *, group_ids):
    if len(group_ids) != 2 or len(set(group_ids)) != 2 or any(g not in range(8) for g in group_ids):
        raise ValueError("Gate requires two distinct groups")
    rows = binding.get("slot_rows", ())
    if len(rows) != 3 or any(type(row) is not int or not 0 <= row < (1 << 16) for row in rows):
        raise ValueError("Gate requires three bounded routed slot lengths")
    return (
        group_ids[0] + 256 * group_ids[1],
        binding["capacity"],
        binding["external_rows"],
        rows[0] | rows[1] << 16 | rows[2] << 32,
    )


def stage_views(binding, *, group_ids):
    """Build one flat L2 stage view blueprint matching the standalone Gate Root."""
    from simpler.task_interface import TensorArgType  # noqa: PLC0415

    args = StageViews()
    for frame in binding["frames"]:
        args.add_tensor(frame, TensorArgType.INOUT)
    for scalar in _header(binding, group_ids=group_ids):
        args.add_scalar(scalar)
    words = binding["words"]
    if len(words) != 120 or any(type(word) is not int or not 0 <= word < (1 << 32) for word in words):
        raise ValueError("Gate rank words must use the single 32-bit encoding")
    for lo, hi in zip(words[::2], words[1::2], strict=True):
        args.add_scalar(lo | (hi << 32))
    return args


def arguments(binding, *, group_ids):
    header = _header(binding, group_ids=group_ids)
    return root_arguments(binding, header, binding["sources"])


def launch(worker, program, binding, *, group_ids, config=None):
    args = arguments(binding, group_ids=group_ids)
    return launch_registered(worker, binding["batch"], lambda: program.register(worker, args), args, config)


def resident_outputs(binding):
    cap = binding["capacity"]
    plans = binding["plans"]
    fields = {"selection": tuple(plans[r].endpoint("selection") for r in binding["scores"][:8])}
    for name, offset, size in (
        ("expert_input_q", 0, cap * 5120),
        ("expert_input_s", cap * 5120, cap * 160),
        ("slot_count", cap * 5280, 8),
        ("slot_map", cap * 5280 + 8, cap * 8),
    ):
        fields[name] = tuple(
            p.endpoint("dispatch").slice(offset, size) if "dispatch" in p.sizes else None for p in plans
        )
    return fields


def output_bindings(worker, binding, *, observe_dispatch=False):
    if worker is not binding["worker"]:
        raise ValueError("Gate outputs belong to another Worker")
    fields = resident_outputs(binding)
    result = dict(
        selected=tuple(ep.slice(0, 24) for ep in fields["selection"]),
        weights=tuple(ep.slice(24, 24) for ep in fields["selection"]),
    )
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        result[prefix + "count"] = tuple(fields["slot_count"][r] for r in members)
        if observe_dispatch:
            for key in ("expert_input_q", "expert_input_s"):
                result[prefix + key] = tuple(fields[key][r] for r in members)
        if slot < 3:
            result[prefix + "map"] = (fields["slot_map"][members[0]],)
            pairs = binding["plans"][members[0]].endpoint("pair")
            for row in range(binding["capacity"]):
                result[prefix + f"index_{row}"] = (pairs.slice(8 * row, 4),)
                result[prefix + f"weight_{row}"] = (pairs.slice(8 * row + 4, 4),)
    return result
