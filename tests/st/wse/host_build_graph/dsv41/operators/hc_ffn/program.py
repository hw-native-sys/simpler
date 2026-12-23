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
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import allocate_workspaces
from ...common.host_binding import preparation
from ...common.tensor_transfer import Endpoint
from .kernels.orchestration.deploy import prepare as prepare_binding


@dataclass
class Program:
    core: object
    orchestration: bytes

    @property
    def children(self):
        return [(234, self.core)]

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 40 + [D.IN] * 60 + [D.SCALAR] * 86,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT] * 2 + [D.IN] * 3 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
    )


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


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), owners=None, placement=None, front_offsets=None, batch=None):
    from ...common.deployment import require_collective_die  # noqa: PLC0415

    device_ids = require_collective_die(worker, device_ids)
    values = dict(inputs)
    if "front_frames" in values:
        front = values.pop("front_frames")
        for name, offset, size in (("residual", front_offsets[0], 4096), ("coeff", front_offsets[1], 768)):
            endpoints = []
            for rank in range(80):
                child, block = rank % 4, rank // 4
                core = front["cores"][child][block]
                address = front["windows"][child][core]
                endpoints.append(
                    Endpoint(address, address.nbytes, child, core, front["device_ids"][child]).slice(offset, size)
                )
            values[name] = tuple(endpoints)
    projection = values.pop("projection", None)
    if projection is not None:
        from ..wo_projection import program as wo  # noqa: PLC0415

        values["attention"] = wo.output_bindings(worker, projection)["attention_out"]
    with preparation(worker, batch, projection) as active:
        stage = prepare_binding(
            active, encode(values), device_ids=device_ids, owners=owners, placement=placement, pending=batch is not None
        )
        if batch is None:
            allocate_workspaces(active, stage)
        return stage


def arguments(binding, child, *, group_id):
    from simpler.task_interface import TaskArgs  # noqa: PLC0415
    from simpler.task_interface import TensorArgType as T  # noqa: PLC0415

    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("HC FFN requires its 80-owner Group ID")
    args = TaskArgs()
    blocks = [binding["blocks"][r] for r in binding["ranks"][child]]
    for block in blocks:
        args.add_tensor(block[0], T.INOUT)
    for core in binding["cores"][child]:
        args.add_tensor(binding["workspace"][child, core].tensor, T.INOUT)
    for block in blocks:
        for source in block[1:]:
            args.add_tensor(source, T.INPUT)
    for value in (child, *binding["device_ids"], group_id):
        args.add_scalar(value)
    for owner, mask, slot in zip(binding["owners"], binding["masks"], binding["placement"], strict=True):
        offset = binding["workspace"][slot].offset
        args.add_scalar(owner | (mask << 8) | (offset << 32))
    return args


def output_bindings(worker, binding):
    if binding["worker"] is not worker:
        raise ValueError("HC outputs belong to a different Worker")
    return binding["outputs"]


def launch(worker, program, binding, *, group_id, config=None):
    """Submit the four native Device calls once; the caller owns the outer wait."""
    from ...common.host_binding import launch_grouped  # noqa: PLC0415

    calls = [arguments(binding, child, group_id=group_id) for child in range(4)]
    return launch_grouped(worker, binding["batch"], lambda: program.register(worker), calls, config)


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
