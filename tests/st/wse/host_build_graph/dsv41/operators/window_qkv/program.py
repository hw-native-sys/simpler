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
from simpler.task_interface import ChipCallable, CoreCallable, Tensor

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS
from ...common.fixed_global_regions import claim, native_span
from ...common.host_binding import encode_bf16
from ...common.orchestration.transport import build_directory
from ...common.rotation import bf16_rotation
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments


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
            encoded[name] = value
            continue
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


def encode_upload(worker, inputs, *, global_offset=0):
    """Encode and upload complete fields; retain native producer descriptors."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("QKV global_offset must be nonnegative and aligned")
    if "options" in inputs:
        q, kv, rotation = capture_projection_inputs(inputs["options"])
        inputs = dict(inputs, **q, **kv, rotation=rotation)
    encoded = encode_inputs(inputs)
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    native, addresses, writes, live = {}, {}, [], []
    cursor = global_offset
    for name, value in encoded.items():
        if isinstance(value, dict):
            native[name] = value
            live.extend((f"QKV native {name}", *native_span(tensor)) for row in value["windows"] for tensor in row)
            continue
        if isinstance(value, Tensor):
            native[name] = value
            live.append((f"QKV native {name}", *native_span(value)))
            continue
        cursor = (cursor + 63) // 64 * 64
        addresses[name] = home + cursor
        shape, dtype = deployment.SPECS[name]
        native[name] = addresses[name].tensor(shape, dtype)
        writes.append((f"QKV complete {name}", addresses[name].base, value.nbytes))
        cursor += value.nbytes
    if cursor > home.nbytes:
        raise ValueError("QKV complete inputs exceed the actual GM window")
    claim(worker, writes, live=live)
    for name, address in addresses.items():
        payload = encoded[name].tobytes()
        host = worker.create_buffer(len(payload))
        try:
            host.host_view()[:] = payload
            worker.copy_to(address, host)
        finally:
            worker.release_buffer(host)
    return native, (cursor + 63) // 64 * 64


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    global_offset=0,
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
):
    """Upload Host inputs and bind the shared native deployment."""
    native, cursor = encode_upload(worker, inputs, global_offset=global_offset)
    binding = deployment.prepare(
        worker,
        native,
        device_ids=device_ids,
        query_cores=query_cores,
        kv_cores=kv_cores,
        group_id=group_id,
        compensated=compensated,
    )
    binding["next_global_offset"] = cursor
    return binding


def signature(*, shard_fields=()):
    if set(shard_fields) - {"qr_input", "qr_scales", "hidden"}:
        raise ValueError("only QKV activation fields accept physical directories")
    return [D.INOUT] * 120 + [D.IN] * (8 + 29 * len(set(shard_fields))) + [D.SCALAR] * (8 + 8 * CORE_LIST_WORDS)


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (17, "incore/standard.cpp", [D.IN] * 5 + [D.INOUT]),
        (137, "incore/compensated.cpp", [D.IN] * 5 + [D.INOUT]),
        (18, "incore/kernel.cpp", [D.IN] * 4 + [D.INOUT, D.IN] + [D.SCALAR] * 3),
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
    result.append((219, build_directory(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)))
    return result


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
    "capture_projection_inputs",
]
