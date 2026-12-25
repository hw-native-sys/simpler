# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build, registration and resident deployment interface."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, physical_core_words, preparation, resident_dependencies
from ...common.orchestration.standalone import bind_root, build_entry, require_entry
from ...common.rotation import bf16_rotation
from ...common.topology import device_id, placement_override
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
_ENTRY = "dsv41_window_cache_frames"

CACHE_TENSORS = [D.IN, D.IN, D.IN, D.INOUT]


def cache_gamma(paths):
    return np.fromfile(Path(paths["kv_norm"]) / "gamma.bin", "<u2").reshape(4, 128)


def cache_inputs(paths):
    root = Path(paths["cache_capture"])
    return dict(
        slots=np.fromfile(root / "slots.bin", "<u4"), window=np.fromfile(root / "initial.bin", "u1").reshape(256, 544)
    )


def prepare(
    worker,
    inputs,
    *,
    batch=None,
    device_ids=None,
    cores=None,
    group_id=4,
    rms_epsilon=1e-6,
    resident=None,
    upstream=None,
):
    device = device_id(worker, device_ids)
    cores = placement_override(cores)
    inputs = dict(inputs)
    if "paths" in inputs:
        paths = inputs["paths"]
        inputs.update(cache_inputs(paths), gamma=cache_gamma(paths), kv_sum=inputs.get("kv_sum", inputs.get("kv")))
    inputs.update(resident or {})
    deps = resident_dependencies(
        {
            name: value
            for name, value in inputs.items()
            if isinstance(value, dict) and value.get("completion") is not None
        }
    )
    encoded = {}
    for name, (shape, dtype) in deployment.SPECS.items():
        value = inputs[name]
        if isinstance(value, dict):
            if batch is None and "operands" in value:
                value = dict(value)
                value["windows"] = tuple(
                    {core: operand.tensor for core, operand in row.items()} for row in value.pop("operands")
                )
            encoded[name] = value
            continue
        data = np.asarray(getattr(value, "data", value))
        if name == "gamma":
            data = np.frombuffer(encode_bf16(data), dtype="<u2").reshape(shape)
        elif name == "rotation":
            data = bf16_rotation(data).reshape(shape)
        else:
            if data.shape != shape:
                raise ValueError(f"cache {name} shape must be {shape}")
            if name == "slots" and (np.any(data < 0) or np.any(data >= 256)):
                raise ValueError("cache slots outside [0,256)")
            data = data.astype({"kv_sum": "<f4", "slots": "<u4", "window": "u1"}[name])
        encoded[name] = data
    with preparation(worker, batch, upstream) as active:
        result = deployment.prepare(
            active, encoded, device_ids=device, cores=cores, group_id=group_id, rms_epsilon=rms_epsilon
        )
        result["dependencies"] = deps
        if batch is None:
            _bind_standalone(result, deps)
        return result


def _bind_standalone(binding, dependencies):
    selected = tuple(core for row in binding["selected_cores"] for core in row)
    compute = tuple(core for row in binding["cores"] for core in row)
    frames = binding["compute_frames"] + binding["receiver_frames"]
    resident = binding["resident"]
    fields = ("kv_sum", "rotation")
    mask = sum(1 << field for field, name in enumerate(fields) if (name, 0) in resident)
    inputs = [tensor for name in fields if (name, 0) in resident for row in binding["inputs"] for tensor in row[name]]
    scalars = (
        binding["rms_epsilon_bits"],
        binding["group_id"] | mask << 8,
        *physical_core_words(selected),
        *physical_core_words(compute),
    )
    bind_root(binding, frames, inputs, scalars, dependencies=dependencies)


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (20, "incore/kernel.cpp", CACHE_TENSORS + [D.SCALAR] * 2),
        (221, "incore/replicas.cpp", [D.INOUT, D.IN, D.IN] + [D.SCALAR] * 2),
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


def build(binding, *, build_dir, pto_isa_root=None):
    return build_entry(
        binding, "wsesim", _ORCHESTRATION, _ENTRY, build_dir, children(build_dir=build_dir, pto_isa_root=pto_isa_root)
    )


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    require_entry(binding, _ENTRY, handle)
    return binding["batch"].launch(handle, binding["root_args"][0], config)


__all__ = [
    "prepare",
    "arguments",
    "children",
    "launch",
    "cache_gamma",
    "cache_inputs",
]
