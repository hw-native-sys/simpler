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


def encode_upload(worker, inputs, *, global_offset=0, resident=None):  # noqa: PLR0912
    """Encode and upload complete fields; retain native producer descriptors."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("cache global_offset must be nonnegative and aligned")
    inputs = dict(inputs)
    dependencies = resident_dependencies(
        {name: value for name, value in (resident or {}).items() if value.get("completion") is not None}
    )
    for name, source in (resident or {}).items():
        if name not in ("kv_sum", "rotation"):
            raise ValueError("resident cache operand must be kv_sum or rotation")
        shape, dtype = deployment.SPECS[name]
        sources = source["endpoints"]
        inputs[name] = {"shards": tuple(sources[rank].tensor(shapes=shape, dtype=dtype) for rank in range(32))}
    if "paths" in inputs:
        inputs.update(
            cache_inputs(inputs["paths"]),
            gamma=cache_gamma(inputs["paths"]),
            kv_sum=inputs.get("kv_sum", inputs.get("kv")),
        )
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    native, payloads, addresses, writes, live = {}, {}, {}, [], []
    cursor = global_offset
    for name, (shape, dtype) in deployment.SPECS.items():
        if name not in inputs:
            continue
        value = inputs[name]
        if name in ("kv_sum", "rotation") and isinstance(value, dict):
            native[name] = value
            tensors = value.get("shards")
            if tensors is None:
                tensors = tuple(tensor for row in value["windows"] for tensor in row)
            for tensor in tensors:
                live.append(("cache pending KV", *native_span(tensor)))
            continue
        if isinstance(value, Tensor):
            native[name] = value
            live.append((f"cache native {name}", *native_span(value)))
            continue
        value = np.asarray(getattr(value, "data", value))
        if name == "gamma":
            payload = encode_bf16(value.reshape(shape))
        elif name == "rotation":
            payload = np.ascontiguousarray(bf16_rotation(value).reshape(shape)).tobytes()
        else:
            storage_dtype = {"kv_sum": "<f4", "slots": "<u4", "window": "u1"}[name]
            if value.shape != shape:
                raise ValueError(f"cache {name} shape must be {shape}")
            if name == "slots" and (np.any(value < 0) or np.any(value >= 256)):
                raise ValueError("cache slot IDs must be in [0, 256)")
            payload = np.ascontiguousarray(value, dtype=storage_dtype).tobytes()
        cursor = (cursor + 63) // 64 * 64
        address = home + cursor
        native[name] = address.tensor(shape, dtype)
        addresses[name], payloads[name] = address, payload
        writes.append((f"cache complete {name}", address.base, len(payload)))
        cursor += len(payload)
    if cursor > home.nbytes:
        raise ValueError("cache complete inputs exceed the actual GM window")
    claim(worker, writes, live=live)
    for name, payload in payloads.items():
        host = worker.create_buffer(len(payload))
        try:
            host.host_view()[:] = payload
            worker.copy_to(addresses[name], host)
        finally:
            worker.release_buffer(host)
    return native, (cursor + 63) // 64 * 64, tuple(dependencies)


def prepare(  # noqa: PLR0912
    worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, cores=None, group_id=4, rms_epsilon=1e-6, resident=None
):
    """Upload Host inputs and bind the shared native deployment."""
    native, cursor, dependencies = encode_upload(worker, inputs, global_offset=global_offset, resident=resident)
    binding = deployment.prepare(
        worker, native, device_ids=device_ids, cores=cores, group_id=group_id, rms_epsilon=rms_epsilon
    )
    binding["next_global_offset"] = cursor
    binding["dependencies"] = dependencies
    return binding


def signature(*, distributed_kv=False, distributed_rotation=False):
    tensors = (32 if distributed_kv else 1) + (32 if distributed_rotation else 1) + 3
    return [D.INOUT] * 120 + [D.IN] * tensors + [D.SCALAR] * (9 + 4 * CORE_LIST_WORDS)


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (20, "incore/kernel.cpp", CACHE_TENSORS + [D.SCALAR] * 3),
        (221, "orchestration/replicas.cpp", [D.INOUT, D.IN, D.IN, D.INOUT] + [D.SCALAR] * 3),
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


def build(platform="wsesim", *, distributed_kv=False, distributed_rotation=False, build_dir=None, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        signature=signature(distributed_kv=distributed_kv, distributed_rotation=distributed_rotation),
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
