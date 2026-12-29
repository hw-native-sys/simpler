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
from simpler.task_interface import ChipCallable, CoreCallable, Tensor

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.compiler import flash_norm_compiler
from ...common.host_binding import encode_bf16, invocation_args, preparation
from ...common.topology import device_id, placement_override
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments, bind_resident_inputs, resident_endpoints
from .kernels.orchestration.norm import launch as launch_norm
from .kernels.orchestration.norm import resident_norm

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"


def encode_inputs(inputs, *, pending_x=False):
    """Encode whole Host operands once, without selecting mathematical owners."""

    if isinstance(inputs, tuple):
        inputs = dict(zip(deployment.OPERANDS, inputs[0], strict=True))
    if inputs.get("input_layout", "sharded") != "sharded":
        raise ValueError("HC requires the original sharded input layout")
    encoded = {}
    for name in deployment.OPERANDS:
        if pending_x and name == "x":
            # The layer's incoming task is the only writer of the HC residual.
            encoded[name] = None
            continue
        value = inputs[name]
        if isinstance(value, Tensor) or (isinstance(value, dict) and name not in ("x", "pre_mix")):
            raise TypeError(f"HC Host encoding requires an array for {name}")
        if isinstance(value, dict):
            encoded[name] = value
            continue
        value = np.asarray(value)
        if name in ("x", "gamma"):
            encoded[name] = np.frombuffer(encode_bf16(value), dtype="<u2").reshape(value.shape)
        elif name == "fn":
            bits = np.ascontiguousarray(value, dtype="<f4").view("<u4")
            rounded = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
            weights = np.where((bits & 0x7F800000) == 0x7F800000, bits, rounded).view("<f4")
            high = (weights.view("<u4") >> 16).astype("<u2")
            high_value = (high.astype("<u4") << 16).view("<f4")
            low = ((weights - high_value).view("<u4") >> 16).astype("<u2")
            if not np.array_equal(high_value + (low.astype("<u4") << 16).view("<f4"), weights):
                raise ValueError("coefficient weights cannot be represented exactly by two BF16 operands")
            encoded[name] = (
                np.stack((high, low)).reshape(2, 3, 8, 4, 5120).transpose(3, 4, 1, 0, 2).reshape(4, 5120, 48)
            )
        elif name == "wqa":
            encoded[name] = value.T.reshape(5120, 40, 32).transpose(1, 0, 2).astype("u1")
        elif name == "wscale":
            encoded[name] = value.astype("u1")
        else:
            encoded[name] = value.astype("<f4")
    return encoded


def prepare(worker, inputs, *, batch=None, device_ids=None, cores=None, rms_epsilon=1e-6, group_id=0):
    device = device_id(worker, device_ids)
    cores = placement_override(cores)
    encoded = encode_inputs(inputs)
    _, deps = bind_resident_inputs(encoded)
    with preparation(worker, batch) as active:
        binding = deployment.prepare(
            active, encoded, device_ids=device, cores=cores, rms_epsilon=rms_epsilon, group_id=group_id
        )
        binding["dependencies"] = deps
        if batch is None:
            binding["root_args"] = (invocation_args(arguments(binding), deps),)
        return binding


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile the two stages separated by the normalized hidden output."""
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    children = []
    for kernel_id, source, signature in (
        (1, "incore/kernel.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 3),
        (201, "incore/norm.cpp", [D.INOUT, D.IN, D.IN, D.IN] + [D.SCALAR] * 5),
    ):
        children.append(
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
    return children


def _signature(mask):
    if type(mask) is not int or mask not in range(4):
        raise ValueError("invalid HC QA resident mask")
    return [D.INOUT] * 80 + [D.IN] * (80 + 80 * mask.bit_count()) + [D.SCALAR] * 13


def build(binding=None, *, platform="wsesim", build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform=platform,
        signature=_signature(binding["mask"] if binding is not None else 0),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(_ORCHESTRATION), build_dir=build_dir
        ),
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def launch(worker, handle, binding, config):
    args = binding["root_args"][0]
    expected = _signature(binding["mask"])
    if args.scalar_count() != 13 or args.scalar(2) != binding["mask"] or args.tensor_count() + 13 != len(expected):
        raise ValueError("HC QA signature does not match resident inputs")
    return launch_norm(worker, binding, handle, args=args, config=config)


__all__ = [
    "encode_inputs",
    "prepare",
    "arguments",
    "children",
    "launch",
    "bind_resident_inputs",
    "resident_endpoints",
    "resident_norm",
]


def head_children(build_dir):
    """Output HC normalization and replication onto all vocabulary ranks."""
    compiler = flash_norm_compiler(flash_norm=True)
    root = Path(__file__).parent / "kernels/incore"
    children = []
    for kernel_id, source, signature in (
        (253, "head.cpp", [D.IN, D.IN, D.IN, D.OUT, D.OUT, D.INOUT, D.SCALAR]),
        (255, "distribute.cpp", [D.IN, D.INOUT, D.OUT]),
    ):
        children.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(root / source),
                        core_type="",
                        build_dir=str(build_dir),
                        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
                    ),
                ),
            )
        )
    return children
