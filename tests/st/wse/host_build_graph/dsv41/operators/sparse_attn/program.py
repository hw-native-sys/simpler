# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and register the native source sparse-attention entries."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import host_binding
from ...common.deployment import CORE_LIST_WORDS
from ...common.orchestration.native_arguments import NativeBindings
from .kernels.orchestration import deploy as deployment

HERE = Path(__file__).parent


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    incore = compiler.compile_incore(
        str(HERE / "kernels/incore/kernel.cpp"),
        core_type="",
        pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(build_dir),
    )
    return [(134, CoreCallable.build(signature=[D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 7, binary=incore))]


def build_program(work_dir, *, pto_isa_root=None):
    compiled = children(build_dir=work_dir, pto_isa_root=pto_isa_root)
    orch = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
    )
    return ChipCallable.build(
        signature=([D.INOUT] + [D.IN] * 10) * 20 + [D.SCALAR] * (6 + 4 * CORE_LIST_WORDS),
        func_name="bound_attention",
        config_name="bound_attention_config",
        binary=orch,
        children=compiled,
    )


def prepare(worker, inputs, *, device_ids=deployment.DEVICE_IDS, group_id=2, placement=None, batch=None):
    values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
    values.setdefault("query", values.get("q"))
    values.setdefault("visible", values.get("slots", values.get("window_slots")))
    if not isinstance(values["query"], dict):
        values["query"] = encode_query(values["query"])
    with host_binding.preparation(worker, batch) as active:
        binding = deployment.prepare(
            active, values, device_ids=tuple(device_ids), group_id=group_id, placement=placement
        )
        binding["bindings"] = NativeBindings(worker, device_ids).add("storage", binding["tasks"])
        return binding


def launch(worker, handle, binding, config):
    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, binding["tasks"], config, workers=list(range(4)))

    return binding["batch"].launch(worker, root)


def binding_header(binding, build_dir):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    generated = binding["bindings"].generate(root, namespace="dsv41::sparse_attn::bindings")
    output = root / "sparse_bindings.h"
    output.write_text(generated.read_text())
    return output


def encode_query(values):
    """Encode logical Host Q once before slicing the two head groups."""
    query = np.asarray(values)
    is_bf16 = query.dtype.kind == "u" and query.itemsize == 2
    if query.size != 8 * 64 * 512 or (query.dtype.kind != "f" and not is_bf16):
        raise ValueError("expected floating-point Q or uint16 BF16 words for eight tokens and 64 heads")
    if is_bf16:
        words = np.ascontiguousarray(query, dtype="<u2")
    else:
        words = np.frombuffer(host_binding.encode_bf16(query), dtype="<u2")
    return words.reshape(8, 64, 512)


def validate_fetch_inputs(inputs):
    """Validate Fetch inputs and return encoded Host Q or None for resident bindings."""
    visible = np.asarray(inputs["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid visible positions for the 256-record window")
    sink = np.asarray(inputs["sink"])
    if sink.size != 64 or sink.dtype.kind != "f":
        raise ValueError("Fetch requires a sink value for each of 64 heads")
    if inputs.get("cache_bindings") is not None:
        return None
    window = np.asarray(inputs["window"])
    if window.dtype != np.uint8 or window.size != 256 * 544:
        raise ValueError("Fetch requires 256 window records of 544 bytes")
    return encode_query(inputs["q"])


def upload(worker, address, data):
    payload = memoryview(np.ascontiguousarray(data)).cast("B")
    staging = worker.create_buffer(len(payload))
    try:
        staging.host_view()[:] = payload
        worker.copy_to(address, staging)
    finally:
        worker.release_buffer(staging)


def bind_chained(worker, bindings, *, workspaces, device_ids=deployment.DEVICE_IDS, scope_owners=None):
    """Bind an active Fetch caller's shards and upload its complete control records."""
    result = deployment.prepare_bound(
        worker, bindings, workspaces=workspaces, device_ids=device_ids, scope_owners=scope_owners
    )
    for key, fields in bindings.items():
        metadata = np.array(
            [
                int(fields.get("query_compact", False)),
                int(fields.get("chained", True)),
                fields.get("has_selection", 1),
                fields.get("page_count", 0),
                fields.get("cache_rows", 0),
                fields.get("count", 0),
                fields.get("mode", 0),
                int("records" in fields),
            ],
            dtype="<u8",
        )
        upload(worker, workspaces[key], metadata)
        if fields.get("query_compact", False):
            for pe in range(4):
                upload(worker, workspaces[key] + deployment.QUERY + (16 * pe + 8) * 1024, np.zeros(8192, "u1"))
    return result


def invoke_bound(orch, handle, binding, config, *, dependencies=()):
    """Dispatch already prepared Fetch fields through the shared attention stage."""
    calls = [host_binding.invocation_args(task, dependencies) for task in binding.task_args_by_device]
    return orch.submit_next_level_group(handle, calls, config, workers=list(range(len(binding.device_ids))))
