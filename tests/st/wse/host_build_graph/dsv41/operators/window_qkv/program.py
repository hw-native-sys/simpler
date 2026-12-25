# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build, registration and resident deployment interface."""

import hashlib
import json
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, physical_core_words, preparation, validate_root_budget
from ...common.rotation import bf16_rotation
from ...common.topology import device_id, placement_override
from .kernels.orchestration import deploy as deployment


def checked(root, meta, name):
    raw = (root / (name + ".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"][name]:
        raise ValueError("capture hash mismatch " + name)
    return raw


def capture(path):
    root = Path(path)
    meta = json.loads((root / "source.json").read_text())

    def read(name, dtype, shape):
        return np.frombuffer(checked(root, meta, name), dtype).reshape(shape)

    return read


def capture_projection_inputs(opts):
    q, kv, rot = [capture(opts[key]) for key in ("projection", "kv_projection", "rotation")]
    rotation = np.stack([rot(n, "<f4", (8, 64))[:, ::2] for n in ("cos", "sin")], axis=2)
    return (
        dict(wq=q("w_nz", "u1", (1024, 1280, 32)), sq=q("w_scale", "u1", (20, 32768, 2))),
        dict(
            wkv=kv("w_nz", "u1", (16, 5120, 32)),
            skv=kv("w_scale", "u1", (80, 512, 2)).transpose(1, 0, 2).reshape(512, 160),
        ),
        rotation,
    )


def encode_inputs(inputs):
    encoded = {}
    for name, (shape, _) in deployment.SPECS.items():
        if name not in inputs and name in ("qr_input", "qr_scales", "hidden"):
            continue
        value = inputs[name]
        if isinstance(value, (Tensor, dict)):
            raise TypeError(f"QKV Host encoding requires an array for {name}")
        value = np.asarray(getattr(value, "data", value))
        if name == "wq":
            value = value.reshape(1024, 1280, 32).transpose(1, 0, 2).reshape(shape)
        elif name == "sq":
            value = value.reshape(20, 32768, 2).transpose(1, 0, 2).reshape(shape)
        elif name == "wkv":
            value = value.reshape(16, 5120, 32).transpose(1, 0, 2).reshape(shape)
        elif name == "hidden":
            value = np.frombuffer(encode_bf16(value), dtype="<u2").reshape(8, 80, 64).transpose(1, 0, 2)
        elif name == "rotation":
            value = bf16_rotation(value)
        encoded[name] = np.ascontiguousarray(
            value, dtype="<f4" if name == "rotation" else "<u2" if name == "hidden" else "u1"
        )
        if encoded[name].shape != shape:
            raise ValueError(f"QKV complete {name} must have shape {shape}")
    return encoded


def prepare(
    worker,
    inputs,
    *,
    batch=None,
    device_ids=None,
    core_ids=None,
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
):
    device = device_id(worker, device_ids)
    core_ids = placement_override(core_ids)
    if "options" in inputs:
        q, kv, rotation = capture_projection_inputs(inputs["options"])
        inputs = dict(inputs, **q, **kv, rotation=rotation)
    encoded = encode_inputs(inputs)
    missing = deployment.SPECS.keys() - encoded.keys()
    if missing:
        raise ValueError(f"missing QKV input fields: {sorted(missing)}")
    with preparation(worker, batch) as active:
        binding = deployment.prepare(
            active,
            encoded,
            device_ids=device,
            query_cores=query_cores,
            kv_cores=kv_cores,
            group_id=group_id,
            compensated=compensated,
            core_ids=core_ids,
        )
        return binding


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (17, "incore/standard.cpp", [D.INOUT]),
        (137, "incore/compensated.cpp", [D.INOUT]),
        (18, "incore/kernel.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 3),
    ):
        result.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(root / source),
                        core_type="",
                        extra_include_dirs=include,
                        build_dir=build_dir,
                        pto_isa_root=pto_isa_root,
                    ),
                ),
            )
        )
    return result


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        signature=[D.INOUT] * 104 + [D.SCALAR] * 15,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    args = TaskArgs()
    for frame in binding["full_frames"]:
        args.add_tensor(frame, TensorArgType.INOUT)
    args.add_scalar(binding["group_id"])
    args.add_scalar(int(binding["compensated"]))
    cores = tuple(binding["query_cores"]) + tuple(binding["kv_cores"])
    for word in physical_core_words(cores):
        args.add_scalar(word)
    validate_root_budget(args, physical_windows=cores)
    return binding["batch"].launch(handle, args, config)


__all__ = [
    "encode_inputs",
    "prepare",
    "children",
    "launch",
    "build",
    "capture_projection_inputs",
]
