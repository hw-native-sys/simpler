# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs, TensorArgType

from ...common.compiler import flash_norm_compiler
from ...common.host_binding import preparation
from ...common.tensor_transfer import Endpoint
from ...common.topology import device_id, placement_override
from ...common.workspace import allocate_workspaces
from .kernels.orchestration.deploy import prepare as prepare_binding

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"


@dataclass
class Program:
    core: object
    chip: object
    platform: str
    build_dir: Path

    @property
    def children(self):
        return [(234, self.core)]


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None, flash_norm=True):
    compiler = flash_norm_compiler(platform, flash_norm=flash_norm)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.IN, D.INOUT] + [D.IN] * 3 + [D.OUT] * 3 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    compiler = flash_norm_compiler(platform, flash_norm=True)
    chip = ChipCallable.build(
        platform=platform,
        signature=[D.INOUT] * 160 + [D.IN] * 240 + [D.SCALAR] * 81,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration("host_build_graph", str(_ORCHESTRATION), build_dir=build_dir),
        children=[(234, core)],
    )
    return Program(core, chip, platform, Path(build_dir))


def encode(inputs):
    """Encode complete operands before slicing rank-local fields."""
    import numpy as np  # noqa: PLC0415

    from ...common.host_binding import encode_bf16  # noqa: PLC0415

    values = dict(inputs)
    if "native_root" in values:
        root = Path(values["native_root"])
        values.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    fn = np.asarray(values["fn"], "<f4").view("<u4")
    rounded = np.where((fn & 0x7F800000) == 0x7F800000, fn, (fn + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(
        "<f4"
    )
    padded = np.zeros((4, 5120, 32), "<f4")
    padded[:, :, :24] = rounded.transpose(1, 2, 0)
    values.update(
        fn=padded,
        scale=np.asarray(values["scale"], "<f4").reshape(3).tobytes(),
        bias=np.asarray(values["bias"], "<f4").reshape(24).tobytes(),
        gamma=np.frombuffer(encode_bf16(values["gamma"]), "<u2").reshape(5120),
    )
    for name in ("residual", "attention", "coeff"):
        value = values[name]
        if isinstance(value, dict):
            value = value["endpoints"]
        if isinstance(value, Endpoint):
            value = (value,) * 80
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint):
            values[name] = tuple(value)
        elif name == "coeff":
            values[name] = np.asarray(value, "<f4").reshape(8, 24).tobytes()
        else:
            shape = (8, 4, 5120) if name == "residual" else (8, 5120)
            values[name] = np.frombuffer(encode_bf16(value), "<u2").reshape(shape)
    return values


def prepare(
    worker, inputs, *, device_ids=None, owners=None, placement=None, front_offsets=None, batch=None, group_id=0
):
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    values = dict(inputs)
    if "front_frames" in values:
        front = values.pop("front_frames")
        for name, offset, size in (("residual", front_offsets[0], 4096), ("coeff", front_offsets[1], 768)):
            endpoints = []
            for rank in range(80):
                panel, block = rank % 4, rank // 4
                child = 0
                core = front["cores"][panel][block]
                address = front["windows"][panel][core]
                endpoints.append(
                    Endpoint(address, address.nbytes, child, core, front["device_ids"][child]).slice(offset, size)
                )
            values[name] = tuple(endpoints)
    projection = values.pop("projection", None)
    if projection is not None:
        from ..wo_projection import program as wo  # noqa: PLC0415

        values["attention"] = wo.output_bindings(worker, projection)["attention_out"]
    with preparation(worker, batch, projection) as active:
        result = prepare_binding(
            active, encode(values), device_ids=device, owners=owners, placement=placement, pending=batch is not None
        )
        if batch is None:
            allocate_workspaces(active, result)
            result["root_args"] = (arguments(result, group_id=group_id),)
        return result


def arguments(binding, *, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("HC FFN requires its 80-owner Group ID")
    args = TaskArgs()
    for rank in range(80):
        args.add_tensor(binding["blocks"][rank][0], TensorArgType.INOUT)
    for slot in binding["placement"]:
        args.add_tensor(binding["workspace"][slot].tensor, TensorArgType.INOUT)
    for rank in range(80):
        for source in binding["blocks"][rank][1:]:
            args.add_tensor(source, TensorArgType.INPUT)
    args.add_scalar(group_id)
    for owner, mask, slot in zip(binding["owners"], binding["masks"], binding["placement"], strict=True):
        offset = binding["workspace"][slot].offset
        args.add_scalar(owner | (mask << 8) | (offset << 32))
    return args


def register_device(compiled, binding):
    return binding["worker"].register(compiled.chip)


def launch_device(worker, handle, binding, config=None):
    if worker is not binding["batch"].worker:
        raise ValueError("expert binding belongs to another Worker")
    return binding["batch"].launch(handle, binding["root_args"][0], config)


def output_bindings(worker, binding):
    if binding["worker"] is not worker:
        raise ValueError("HC outputs belong to a different Worker")
    return binding["outputs"]


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
