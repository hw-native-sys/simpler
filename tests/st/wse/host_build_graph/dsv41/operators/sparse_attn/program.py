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
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import host_binding
from ...common.deployment import CORE_LIST_WORDS, pack_core_list
from ...common.fixed_global_regions import claim, native_span
from ...common.host_binding import encode_bf16
from ...common.orchestration.native_arguments import NativeBindings
from ...common.topology import FA_GROUPS
from .kernels.orchestration import deploy as deployment

HERE = Path(__file__).parent


def build_program(work_dir, *, pto_isa_root=None):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "sparse_entry_binding.h").write_text(
        "inline unsigned entry_arg_count(const ChipTaskArgs &) { return dsv41::sparse_attn::BoundArgs; }\n"
        "inline void entry_deploy(dsv41::orchestration::Composition &graph,const ChipTaskArgs &args) "
        "{ graph.call(args,dsv41::sparse_attn::deploy_bound); }\n"
    )
    compiler = KernelCompiler("wsesim")
    incore = compiler.compile_incore(
        str(HERE / "kernels/incore/kernel.cpp"),
        core_type="",
        pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(work_dir),
    )
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(HERE / "kernels/orchestration/orchestration.cpp"),
        extra_include_dirs=[str(work_dir)],
        build_dir=str(work_dir),
    )
    return ChipCallable.build(
        signature=([D.INOUT] + [D.IN] * 10) * 20 + [D.SCALAR] * (6 + 4 * CORE_LIST_WORDS),
        func_name="bound_attention",
        config_name="bound_attention_config",
        binary=orch,
        children=[
            (
                134,
                CoreCallable.build(signature=[D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 7, binary=incore),
            )
        ],
    )


def encode_upload(worker, inputs, *, global_offset=0):
    """Encode and upload complete fields; retain native producer descriptors."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("attention global_offset must be nonnegative and aligned")
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor, native, payloads, addresses, writes, live = global_offset, {}, {}, {}, [], []
    specs = dict(deployment.SPECS)
    inputs = dict(inputs)
    inputs.setdefault("query", inputs.get("q"))
    inputs.setdefault("visible", inputs.get("window_slots"))
    window = inputs["window"]
    if not isinstance(window, dict):
        window_shape = tuple(window.shapes) if isinstance(window, Tensor) else np.shape(getattr(window, "data", window))
        if window_shape not in ((128, 544), (256, 544)):
            raise ValueError("attention window requires 128 or 256 original 544-byte records")
        specs["window"] = (window_shape, DataType.UINT8)
    cache_shape = (
        tuple(inputs["cache"].shapes) if isinstance(inputs.get("cache"), Tensor) else np.shape(inputs.get("cache", []))
    )
    if cache_shape and cache_shape[0]:
        for name, dtype in (("cache", DataType.UINT8), ("table", DataType.UINT32), ("cache_ids", DataType.INT32)):
            value = inputs[name]
            shape = tuple(value.shapes) if isinstance(value, Tensor) else np.shape(value)
            specs[name] = (shape, dtype)
    for name, (shape, dtype) in specs.items():
        value = inputs[name]
        if isinstance(value, dict):
            native[name] = value
            tensors = value.get("shards")
            if tensors is None:
                tensors = tuple(tensor for row in value["windows"] for tensor in row)
            live.extend((f"attention pending {name}", *native_span(tensor)) for tensor in tensors)
            continue
        if isinstance(value, Tensor):
            native[name] = value
            live.append((f"attention native {name}", *native_span(value)))
            continue
        value = np.asarray(getattr(value, "data", value))
        if value.shape != shape:
            raise ValueError(f"attention complete {name} must have shape {shape}")
        if name == "visible" and (np.any(value < -1) or np.any(value >= 256)):
            raise ValueError("attention visible slots must be in [-1,256)")
        payload = (
            encode_bf16(value)
            if name == "query"
            else np.ascontiguousarray(
                value,
                dtype={
                    "sink": "<f4",
                    "visible": "<i4",
                    "window": "u1",
                    "cache": "u1",
                    "table": "<u4",
                    "cache_ids": "<i4",
                }[name],
            ).tobytes()
        )
        cursor = (cursor + 63) // 64 * 64
        addresses[name] = home + cursor
        native[name] = addresses[name].tensor(shape, dtype)
        payloads[name] = payload
        writes.append((f"attention complete {name}", addresses[name].base, len(payload)))
        cursor += len(payload)
    if cursor > home.nbytes:
        raise ValueError("attention complete inputs exceed the actual GM window")
    claim(worker, writes, live=live)
    for name, payload in payloads.items():
        host = worker.create_buffer(len(payload))
        try:
            host.host_view()[:] = payload
            worker.copy_to(addresses[name], host)
        finally:
            worker.release_buffer(host)
    native["chained"] = inputs.get("chained", True)
    return native, (cursor + 63) // 64 * 64


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, group_id=2, placement=None):
    """Upload Host inputs and bind the shared native deployment."""
    rows = deployment.placement_rows(inputs.get("scope_owners"), placement)
    native, cursor = encode_upload(worker, inputs, global_offset=global_offset)
    binding = deployment.prepare(
        worker,
        native,
        device_ids=device_ids,
        group_id=group_id,
        placement=rows,
    )
    binding["next_global_offset"] = cursor
    return binding


def _add_launch_scalars(args, binding, child):
    flags = (
        child
        | (binding["group_id"] << 2)
        | (binding["mask"] << 5)
        | (int(binding["chained"]) << 7)
        | (int(bool(binding["cache_rows"])) << 8)
    )
    args.add_scalar(flags)
    devices = binding["device_ids"]
    args.add_scalar(devices[0] | (devices[1] << 32))
    args.add_scalar(devices[2] | (devices[3] << 32))
    for row in binding["cores"]:
        for word in pack_core_list(row):
            args.add_scalar(word)


def arguments(binding, child):
    if binding["physical_directories"]:
        if "bindings" not in binding:
            _pending_bindings(binding)
        return binding["bindings"].arguments()[child]
    args = TaskArgs()
    for row in binding["windows"]:
        for tensor in row:
            args.add_tensor(tensor, TensorArgType.INOUT)
    for name in (*deployment.SPECS, "cache", "table", "cache_ids"):
        for tensor in binding["inputs"][child][name]:
            args.add_tensor(tensor, TensorArgType.INPUT)
    _add_launch_scalars(args, binding, child)
    return args


def signature(binding):
    if binding["physical_directories"]:
        if "bindings" not in binding:
            _pending_bindings(binding)
        return binding["bindings"].signature()
    return [D.INOUT] * 80 + [D.IN] * 7 + [D.SCALAR] * (3 + 4 * CORE_LIST_WORDS)


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (134, "incore/kernel.cpp", [D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 7),
        (232, "orchestration/bind.cpp", [D.IN] * 6 + [D.INOUT] + [D.SCALAR] * 4),
    ):
        result.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(HERE / "kernels" / source),
                        core_type="",
                        extra_include_dirs=include,
                        build_dir=build_dir,
                        pto_isa_root=pto_isa_root,
                    ),
                ),
            )
        )
    return result


def build(binding, platform="wsesim", *, build_dir, pto_isa_root=None):
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = HERE / "kernels/orchestration/orchestration.cpp"
    entry = Path(build_dir) / "sparse_entry_binding.h"
    if binding["physical_directories"]:
        binding_header(binding, build_dir)
        header = HERE / "kernels/orchestration/deploy.h"
        entry.write_text(
            f'#include "{header}"\n#include "sparse_bindings.h"\n'
            + f"inline unsigned entry_arg_count(const ChipTaskArgs &) {{ return {len(signature(binding))}; }}\n"
            + "inline void entry_deploy(dsv41::orchestration::Composition &graph, const ChipTaskArgs &args) "
            "{ auto storage = dsv41::sparse_attn::bindings::storage(args); "
            "auto query = dsv41::sparse_attn::bindings::query(args); "
            "auto window = dsv41::sparse_attn::bindings::window(args); "
            "dsv41::sparse_attn::deploy(graph,storage->value,query->value,window->value); }\n"
        )
    else:
        entry.write_text(
            "inline unsigned entry_arg_count(const ChipTaskArgs &args) { return "
            "dsv41::sparse_attn::tensor_count((args.scalar<unsigned>(0)>>5)&3u)+dsv41::sparse_attn::Scalars; }\n"
            "inline void entry_deploy(dsv41::orchestration::Composition &graph,const ChipTaskArgs &args) "
            "{ graph.call(args,static_cast<void (*)(const ChipTaskArgs &)>(dsv41::sparse_attn::deploy)); }\n"
        )
    includes = [str(build_dir)]
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(source), extra_include_dirs=includes, build_dir=build_dir
    )
    return ChipCallable.build(
        signature=signature(binding),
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


def _pending_bindings(binding):
    native = NativeBindings(binding["worker"], binding["device_ids"])
    storage, query, window = [], [], []
    for child in range(4):
        args = TaskArgs()
        for row in binding["windows"]:
            for tensor in row:
                args.add_tensor(tensor, TensorArgType.INOUT)
        for name in ("sink", "visible", "cache", "table", "cache_ids"):
            args.add_tensor(binding["inputs"][child][name][0], TensorArgType.INPUT)
        _add_launch_scalars(args, binding, child)
        storage.append(args)
        for name, records in (("query", query), ("window", window)):
            fields = TaskArgs()
            for tensor in binding["inputs"][child][name]:
                fields.add_tensor(tensor, TensorArgType.INPUT)
            records.append(fields)
    native.add("storage", storage).add("query", query).add("window", window)
    binding["bindings"] = native


def binding_header(binding, build_dir):
    if not binding["physical_directories"]:
        raise ValueError("compound attention header requires the actual MLA physical directories")
    if "bindings" not in binding:
        _pending_bindings(binding)
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    generated = binding["bindings"].generate(root, namespace="dsv41::sparse_attn::bindings")
    output = root / "sparse_bindings.h"
    output.write_text(generated.read_text())
    return output


__all__ = [
    "invoke",
    "invoke_bound",
    "encode_upload",
    "bind_chained",
    "bind_window",
    "prepare_standalone",
    "upload",
    "validate_fetch_inputs",
    "build_program",
    "prepare",
    "arguments",
    "signature",
    "children",
    "build",
    "launch",
    "binding_header",
]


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


def bind_window(worker, inputs, *, chained, device_ids=deployment.DEVICE_IDS, global_offset=0):
    """Normalize complete operands into the shared native partition and binder."""
    values = dict(inputs)
    values["query"] = values.pop("q")
    linked = values.pop("cache_bindings", None)
    if linked is not None:
        for name in ("query", "window"):
            rows = [[None] * 30 for _ in range(4)]
            for key, fields in linked.items():
                token, half, lane = key
                owner = FA_GROUPS[2 * token + half][lane]
                source = fields[name]
                shape = (32 if fields.get("query_compact", True) else 128, 512) if name == "query" else (256, 544)
                rows[owner // 30][owner % 30] = source.tensor(
                    shapes=shape, dtype=DataType.BFLOAT16 if name == "query" else DataType.UINT8
                )
            for child, row in enumerate(rows):
                fallback = next(value for value in row if value is not None)
                rows[child] = tuple(value if value is not None else fallback for value in row)
            values[name] = dict(windows=tuple(rows), device_ids=tuple(device_ids), layout="fa_source_owner_order")
    values["chained"] = bool(chained)
    return prepare(worker, values, device_ids=device_ids, global_offset=global_offset)


def prepare_standalone(worker, inputs, *, device_ids=deployment.DEVICE_IDS, global_offset=0):
    values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
    values["visible"] = values.pop("window_slots")
    return bind_window(worker, values, device_ids=device_ids, global_offset=global_offset, chained=False)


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
    return result


def invoke_bound(orch, handle, binding, config, *, dependencies=()):
    """Dispatch already prepared Fetch fields through the shared attention stage."""
    calls = [host_binding.invocation_args(task, dependencies) for task in binding.task_args_by_device]
    return orch.submit_next_level_group(handle, calls, config, workers=list(range(len(binding.device_ids))))
