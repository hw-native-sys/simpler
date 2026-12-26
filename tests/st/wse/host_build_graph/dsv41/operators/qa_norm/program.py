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
from ...common.host_binding import encode_bf16, preparation
from ...common.topology import device_id
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments
from .kernels.orchestration.layout import OWNERS

KERNEL_ID = 14
LOGICAL_OWNERS_PER_REGION = OWNERS // 4


def prepare(
    worker, inputs, *, batch=None, device_ids=None, cores=None, token_count=8, publish_bf16=True, upstream=None
):
    device = device_id(worker, device_ids)
    encoded = {}
    for name, shape in (("qa", (8, 1280)), ("gamma", (1280,))):
        value = inputs[name]
        if name == "qa" and isinstance(value, dict):
            encoded[name] = value
        else:
            if np.shape(value) != shape:
                raise ValueError(f"QA {name} requires {shape}")
            encoded[name] = encode_bf16(value)
    if batch is None and upstream is not None:
        publication = upstream.get("norm_publication")
        if publication is not None:
            publication.require(worker)
            upstream["batch"].wait(publication.completion)
    with preparation(worker, batch, upstream) as active:
        return deployment.prepare(
            active, encoded, device_ids=device, cores=cores, token_count=token_count, publish_bf16=publish_bf16
        )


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


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None, token_count=8):
    """Compile the direct Chip ABI for the requested token count."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    count = 10 * token_count
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        platform=platform,
        signature=[D.INOUT] * count + [D.IN] * count + [D.SCALAR] * (2 + (count + 7) // 8),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(handle, arguments(binding, 0, explicit_placement=True), config)


def register(worker, platform="wsesim", **kwargs):
    return worker.register(build(platform, **kwargs))


__all__ = [
    "prepare",
    "arguments",
    "build_core",
    "build",
    "register",
    "children",
    "launch",
]
