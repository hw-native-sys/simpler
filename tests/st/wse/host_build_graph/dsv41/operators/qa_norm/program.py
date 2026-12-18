# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native build, registration and launch interface for qa_norm."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.compiler import flash_norm_compiler
from ...common.deployment import CORE_LIST_WORDS
from ...common.host_binding import encode_bf16, preparation
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments
from .kernels.orchestration.layout import OWNERS

KERNEL_ID = 14
CORES_PER_DEVICE = OWNERS // 4


def prepare(
    worker, inputs, *, batch=None, device_ids=(0, 1, 2, 3), cores=None, token_count=8, publish_bf16=True, upstream=None
):
    encoded = {}
    for name, shape in (("qa", (8, 1280)), ("gamma", (1280,))):
        value = inputs[name]
        if name == "qa" and isinstance(value, dict):
            encoded[name] = value
        else:
            if np.shape(value) != shape:
                raise ValueError(f"QA {name} requires {shape}")
            encoded[name] = encode_bf16(value)
    with preparation(worker, batch, upstream) as active:
        return deployment.prepare(
            active, encoded, device_ids=device_ids, cores=cores, token_count=token_count, publish_bf16=publish_bf16
        )


def signature():
    return [D.INOUT] * 20 + [D.IN] * 20 + [D.SCALAR] * (3 + CORE_LIST_WORDS)


def build_core(platform="wsesim", *, flash_norm=False, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)

    compiler = flash_norm_compiler(platform, flash_norm=flash_norm)
    return CoreCallable.build(
        signature=[D.IN, D.INOUT] + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None, flash_norm=False):
    return [(KERNEL_ID, build_core(platform, flash_norm=flash_norm, build_dir=build_dir, pto_isa_root=pto_isa_root))]


def build(platform="wsesim", *, counts=None, build_dir=None, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    compiled = ChipCallable.build(
        signature=signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=compiled_children,
    )
    if counts is not None:
        if not counts or any(type(count) is not int or not 1 <= count <= 20 for count in counts):
            raise ValueError("QA normalization requires one to twenty owners per Device")
        return {count: compiled for count in set(counts)}
    return compiled


def invoke(orch, handle, binding, config, *, dependencies=()):
    """Dispatch prepared native operands inside the caller's Host graph."""
    if isinstance(handle, dict):
        missing = sorted({len(row) for row in binding["cores"]} - set(handle))
        if missing:
            raise KeyError(f"missing QA normalization handles for Core counts {missing}")
        handle = next(iter(handle.values()))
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
    compiled = build(platform, **kwargs)
    if isinstance(compiled, dict):
        handle = worker.register(next(iter(compiled.values())))
        return {count: handle for count in compiled}
    return worker.register(compiled)


__all__ = [
    "invoke",
    "prepare",
    "arguments",
    "signature",
    "build_core",
    "children",
    "build",
    "launch",
    "register",
]
