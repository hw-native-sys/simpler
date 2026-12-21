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

from ...common.deployment import CORE_LIST_WORDS
from ...common.fixed_global_regions import claim, native_span
from ...common.host_binding import encode_bf16, resident_dependencies
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments, bind_resident_inputs, resident_endpoints

GROUP_ID_SCALAR = 7 + 4 * CORE_LIST_WORDS
SCALARS = GROUP_ID_SCALAR + 1


def encode_inputs(inputs):
    """Encode whole Host operands once, without selecting mathematical owners."""

    if isinstance(inputs, tuple):
        inputs = dict(zip(deployment.OPERANDS, inputs[0], strict=True))
    if inputs.get("input_layout", "sharded") != "sharded":
        raise ValueError("HC requires the original sharded input layout")
    encoded = {}
    for name in deployment.OPERANDS:
        value = inputs[name]
        if isinstance(value, (Tensor, dict)):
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


def _upload(worker, address, payload):
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def encode_upload(worker, inputs, *, global_offset=0):
    """Encode and upload complete fields; retain native producer descriptors."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("global_offset must be nonnegative and aligned to 64 bytes")
    if isinstance(inputs, tuple):
        inputs = dict(zip(deployment.OPERANDS, inputs[0], strict=True))
    inputs = dict(inputs)
    dependencies = resident_dependencies(
        {
            name: value
            for name, value in inputs.items()
            if isinstance(value, dict) and value.get("completion") is not None
        }
    )
    for name in deployment.OPERANDS:
        value = inputs[name]
        if isinstance(value, dict) and "endpoints" in value:
            shape, dtype, shard_shape = deployment.SPECS[name]
            sources = value["endpoints"]
            if len(sources) != 80:
                raise ValueError(f"HC resident {name} requires eighty logical shards")
            inputs[name] = {
                "shards": tuple(sources[rank].tensor(shapes=shard_shape, dtype=dtype) for rank in range(80))
            }
    encoded = encode_inputs(inputs)
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor, native, addresses, writes, live = global_offset, {}, {}, [], []
    for name, value in encoded.items():
        if isinstance(value, Tensor):
            native[name] = value
            live.append((name, *native_span(value)))
        elif isinstance(value, dict):
            native[name] = value
            for index, tensor in enumerate(value["shards"]):
                live.append((f"{name} descriptor {index}", *native_span(tensor)))
        else:
            cursor = (cursor + 63) // 64 * 64
            addresses[name] = home + cursor
            shape, dtype, _ = deployment.SPECS[name]
            if tuple(value.shape) != shape:
                raise ValueError(f"HC complete {name} shape {value.shape} differs from {shape}")
            native[name] = addresses[name].tensor(shape, dtype)
            writes.append((f"HC complete {name}", addresses[name].base, value.nbytes))
            cursor += value.nbytes
    if cursor > home.nbytes:
        raise ValueError("complete HC inputs exceed the actual GM window")
    claim(worker, writes, live=live)
    for name, address in addresses.items():
        _upload(worker, address, np.ascontiguousarray(encoded[name]).tobytes())
    return native, (cursor + 63) // 64 * 64, tuple(dependencies)


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, cores=None, rms_epsilon=1e-6, group_id=0):
    """Upload Host inputs and bind the shared native deployment."""
    native, cursor, dependencies = encode_upload(worker, inputs, global_offset=global_offset)
    binding = deployment.prepare(
        worker,
        native,
        device_ids=device_ids,
        global_offset=(cursor + 63) // 64 * 64,
        cores=cores,
        rms_epsilon=rms_epsilon,
        group_id=group_id,
    )
    binding["dependencies"] = dependencies
    return binding


def signature(*, shard_fields=()):
    unknown = set(shard_fields) - set(deployment.OPERANDS)
    if unknown:
        raise ValueError(f"unknown HC shard fields: {sorted(unknown)}")
    count = 30 + sum(20 if name in shard_fields else 1 for name in deployment.OPERANDS) + 1
    signature = [D.INOUT] * 30
    signature += [D.IN] * (count - 31) + [D.INOUT] + [D.SCALAR] * SCALARS
    if len(signature) > 256:
        raise ValueError("HC native arguments exceed the current Chip callable ABI")
    return signature


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile the two stages separated by the normalized hidden output."""
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    children = []
    for kernel_id, source, signature in (
        (1, "incore/kernel.cpp", [D.IN] * 4 + [D.INOUT, D.IN] + [D.SCALAR] * 3),
        (201, "incore/norm.cpp", [D.IN] * 4 + [D.INOUT] * 2 + [D.SCALAR] * 4),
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


def build(platform="wsesim", *, shard_fields=(), build_dir=None, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        signature=signature(shard_fields=shard_fields),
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
    return worker.submit(lambda orch, _args, _config: invoke(orch, handle, binding, config))


def register(worker, platform="wsesim", **kwargs):
    return worker.register(build(platform, **kwargs))


__all__ = [
    "invoke",
    "encode_upload",
    "encode_inputs",
    "prepare",
    "arguments",
    "signature",
    "children",
    "build",
    "launch",
    "register",
    "bind_resident_inputs",
    "resident_endpoints",
]
