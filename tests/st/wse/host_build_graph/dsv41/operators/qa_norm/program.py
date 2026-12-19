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
from simpler.task_interface import ChipCallable, CoreCallable, DataType, Tensor

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, core_lists
from ...common.fixed_global_regions import claim, native_span
from ...common.host_binding import encode_bf16
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import arguments
from .kernels.orchestration.layout import OWNERS

KERNEL_ID = 14
CORES_PER_DEVICE = OWNERS // 4


def encode_upload(worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, cores=None, token_count=8):
    """Encode and upload complete fields; retain native producer descriptors."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("global_offset must be nonnegative and aligned to 64 bytes")
    inputs = dict(inputs)
    qa = inputs.get("qa")
    if isinstance(qa, dict) and "endpoints" in qa:
        placement = core_lists(cores, tuple(len(range(child, 10 * token_count, 4)) for child in range(4)))
        rows = [[None] * 30 for _ in range(4)]
        for rank, endpoint in qa["endpoints"].items():
            rows[rank % 4][placement[rank % 4][rank // 4]] = endpoint.tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16)
        for child in range(4):
            fallback = next(value for value in rows[child] if value is not None)
            rows[child] = tuple(value if value is not None else fallback for value in rows[child])
        inputs["qa"] = dict(
            windows=tuple(rows), cores=placement, device_ids=tuple(device_ids), layout="hc_rank_4local_plus_child"
        )
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor, native, uploads, writes, live = global_offset, {}, [], [], []
    for name, shape in (("qa", (8, 1280)), ("gamma", (1280,))):
        if name not in inputs:
            continue
        value = inputs[name]
        if isinstance(value, Tensor):
            native[name] = value
            live.append((name, *native_span(value)))
        elif name == "qa" and isinstance(value, dict):
            native[name] = value
            for child, row in enumerate(value["windows"]):
                for core, tensor in enumerate(row):
                    live.append((f"QA source Device {child} Core {core}", *native_span(tensor)))
        else:
            value = np.asarray(value)
            if tuple(value.shape) != shape:
                raise ValueError(f"complete QA {name} requires shape {shape}")
            payload = encode_bf16(value)
            cursor = (cursor + 63) // 64 * 64
            address = home + cursor
            native[name] = address.tensor(shape, DataType.BFLOAT16)
            uploads.append((address, payload))
            writes.append((f"QA complete {name}", address.base, len(payload)))
            cursor += len(payload)
    if cursor > home.nbytes:
        raise ValueError("complete QA inputs exceed the actual GM window")
    claim(worker, writes, live=live)
    for address, payload in uploads:
        buffer = worker.create_buffer(len(payload))
        try:
            buffer.host_view()[:] = payload
            worker.copy_to(address, buffer)
        finally:
            worker.release_buffer(buffer)
    return native, (cursor + 63) // 64 * 64


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, cores=None, token_count=8, publish_bf16=True):
    """Upload Host inputs and bind the shared native deployment."""
    native, cursor = encode_upload(
        worker, inputs, device_ids=device_ids, global_offset=global_offset, cores=cores, token_count=token_count
    )
    binding = deployment.prepare(
        worker, native, device_ids=device_ids, cores=cores, token_count=token_count, publish_bf16=publish_bf16
    )
    binding["next_global_offset"] = cursor
    binding["host_inputs"] = {
        name: native[name] for name in ("qa", "gamma") if not isinstance(inputs[name], (Tensor, dict))
    }
    return binding


def update_inputs(worker, binding, inputs):
    """Upload whole operands into this binding's admitted Host-input storage after its last run settles."""
    if binding["worker"] is not worker:
        raise ValueError("QA input updates require the binding's owning Worker")
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    uploads = []
    for name, value in inputs.items():
        if name not in binding["host_inputs"]:
            raise ValueError(f"QA {name} is not Host input storage owned by this binding")
        tensor = binding["host_inputs"][name]
        values = np.asarray(value)
        if tuple(values.shape) != tuple(tensor.shapes):
            raise ValueError(f"complete QA {name} requires shape {tuple(tensor.shapes)}")
        payload = encode_bf16(values)
        address, extent = native_span(tensor)
        if len(payload) != extent or address < home.base or extent > home.nbytes - (address - home.base):
            raise ValueError("QA input update differs from its admitted complete operand extent")
        uploads.append((home + (address - home.base), payload))
    for address, payload in uploads:
        buffer = worker.create_buffer(len(payload))
        try:
            buffer.host_view()[:] = payload
            worker.copy_to(address, buffer)
        finally:
            worker.release_buffer(buffer)


def signature(*, distributed=False):
    return [D.INOUT] * 30 + [D.IN] * ((30 if distributed else 1) + 1) + [D.SCALAR] * (4 + 2 * CORE_LIST_WORDS)


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.IN, D.IN, D.INOUT] + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    return [(KERNEL_ID, build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))]


def build(platform="wsesim", *, distributed=False, counts=None, build_dir=None, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    compiled = ChipCallable.build(
        signature=signature(distributed=distributed),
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
    return worker.submit(lambda orch, _args, _config: invoke(orch, handle, binding, config))


def register(worker, platform="wsesim", **kwargs):
    compiled = build(platform, **kwargs)
    if isinstance(compiled, dict):
        handle = worker.register(next(iter(compiled.values())))
        return {count: handle for count in compiled}
    return worker.register(compiled)


__all__ = [
    "update_inputs",
    "invoke",
    "encode_upload",
    "prepare",
    "arguments",
    "signature",
    "build_core",
    "children",
    "build",
    "launch",
    "register",
]
