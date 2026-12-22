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
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS
from ...common.host_binding import encode_bf16, preparation, resident_dependencies
from ...common.rotation import bf16_rotation
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments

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
    device_ids=(0, 1, 2, 3),
    cores=None,
    group_id=4,
    rms_epsilon=1e-6,
    resident=None,
    upstream=None,
):
    inputs = dict(inputs)
    if "paths" in inputs:
        paths = inputs["paths"]
        inputs.update(cache_inputs(paths), gamma=cache_gamma(paths), kv_sum=inputs.get("kv_sum", inputs.get("kv")))
    inputs.update(resident or {})
    deps = resident_dependencies(
        {name: value for name, value in (resident or {}).items() if value.get("completion") is not None}
    )
    encoded = {}
    for name, (shape, dtype) in deployment.SPECS.items():
        value = inputs[name]
        if isinstance(value, dict):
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
            active, encoded, device_ids=device_ids, cores=cores, group_id=group_id, rms_epsilon=rms_epsilon
        )
        result["dependencies"] = deps
        return result


def signature():
    return [D.INOUT] * 28 + [D.IN] * 64 + [D.SCALAR] * (7 + 4 * CORE_LIST_WORDS)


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


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        signature=signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=compiled_children,
    )


def invoke(orch, handle, binding, config, *, dependencies=()):
    """Dispatch prepared native operands inside the caller's Host graph."""
    calls = []
    for child in range(4):
        args = arguments(binding, child)
        for dependency in dependencies:
            args.add_dep(dependency)
        calls.append(args)
    return orch.submit_next_level_group(handle, calls, config, workers=list(range(4)))


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(lambda orch, _args, _config: invoke(orch, handle, binding, config))


def register(worker, platform="wsesim", **kwargs):
    return worker.register(build(platform, **kwargs))


__all__ = [
    "invoke",
    "prepare",
    "arguments",
    "signature",
    "children",
    "build",
    "launch",
    "register",
    "cache_gamma",
    "cache_inputs",
]
