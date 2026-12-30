# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Window shards and replicas for C2 layers and standalone cache updates.

MLA owns the C2 Run and keeps the updated windows live through FA.
Standalone callers wait for the batch before reading or releasing its resident windows."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ..hc_qa.program import (
    bf16_bytes,
    bind_column,
    device_id,
    encode_bf16,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
    resident_dependencies,
)

SPECS = {
    "kv_sum": ((8, 512), DataType.FLOAT32),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "gamma": ((512,), DataType.BFLOAT16),
    "slots": ((8,), DataType.UINT32),
    "window": ((256, 544), DataType.UINT8),
}


_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"

CACHE_TENSORS = [D.IN, D.IN, D.IN, D.OUT]


__all__ = [
    "prepare",
    "children",
    "launch",
    "cache_gamma",
    "cache_inputs",
]


# ── Program Build ─────────────────────


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (20, "incore/t20_window_cache.cpp", CACHE_TENSORS + [D.SCALAR] * 3),
        (221, "incore/t221_window_replicas.cpp", [D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 3),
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
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform=platform,
        signature=[D.OUT] * 32 + [D.INOUT] * 200 + [D.IN] * 176 + [D.INOUT] * 40 + [D.SCALAR] * 18,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(_ORCHESTRATION), build_dir=build_dir
        ),
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


# ── Resource Planning ─────────────────


def cache_weights(inputs):
    """Pack one 128-element BF16 gamma slice per region for the 32 K20 writers."""
    gamma = inputs["cache"]["gamma"] if "qkv" in inputs else cache_gamma(inputs["options"])
    packed = encode_bf16(gamma)
    if len(packed) != 1024:
        raise ValueError("expected 512 KV normalization coefficients")
    return tuple(packed[start : start + 256] for start in range(0, 1024, 256))


# ── Request Preparation ───────────────


def bf16_rotation(angles):
    bits = np.frombuffer(bf16_bytes(angles), dtype="<u2").astype("<u4")
    return (bits << 16).view("<f4").reshape(angles.shape)


def cache_fields(inputs):
    """Read the request's initial window and eight slot numbers."""
    if "qkv" in inputs:
        cache = inputs["cache"]
    else:
        options = inputs["options"]
        path = options.get("rotated_cache_by_layer", {}).get(str(options.get("layer")), options["cache_capture"])
        cache = cache_inputs(dict(options, cache_capture=path))
    window, slots = np.asarray(cache["window"]), np.asarray(cache["slots"])
    if window.shape != (256, 544) or window.dtype != np.uint8:
        raise ValueError("expected a UINT8 window [256,544]")
    if inputs.get("valid_rows", 8) != 8:
        raise ValueError("C2 layers require eight active rows")
    validate_slots(slots, 8)
    return window.tobytes(), slots.astype("<u4", copy=False).tobytes()


def prepare(
    worker,
    inputs,
    *,
    batch=None,
    device_ids=None,
    cores=None,
    group_id=4,
    rms_epsilon=1e-6,
    valid_rows=8,
    resident=None,
    upstream=None,
):
    device_id(worker, device_ids)
    cores = placement_override(cores)
    inputs = dict(inputs)
    if "paths" in inputs:
        paths = inputs["paths"]
        inputs.update(cache_inputs(paths), gamma=cache_gamma(paths), kv_sum=inputs.get("kv_sum", inputs.get("kv")))
    inputs.update(resident or {})
    deps = resident_dependencies(
        {
            name: value
            for name, value in inputs.items()
            if isinstance(value, dict) and value.get("completion") is not None
        }
    )
    encoded = _encode_cache(inputs, batch)
    with preparation(worker, batch, upstream) as active:
        validate_slots(encoded["slots"], valid_rows)
        if type(group_id) is not int or group_id not in range(8) or not np.isfinite(rms_epsilon) or rms_epsilon <= 0:
            raise ValueError("invalid Window group or epsilon")
        owners = tuple(physical_core_id(o, cores) for o in range(120))
        writers = tuple(owners[30 * (r % 4) + 20 + r // 4] for r in range(32))
        receivers = tuple(c for i, c in enumerate(owners) if i % 3 != 2)
        args = TaskArgs()
        read, write, mutable = TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT
        shards = bind_column(active, args, writers, 136, write)
        windows = bind_column(active, args, receivers, 139264, mutable, encoded["window"].tobytes(), (256, 544))
        ws = bind_column(active, args, owners, 24576, mutable, 0)
        for name in ("kv_sum", "rotation"):
            value = encoded[name]
            shape, dtype = SPECS[name]
            if isinstance(value, dict):
                for r, c in enumerate(writers):
                    t = (
                        value["windows"][0][c]
                        if "windows" in value
                        else value["endpoints"][r].tensor(shapes=shape, dtype=dtype)
                    )
                    if name == "rotation" and upstream is not None and "rotations" in upstream:
                        replica = upstream["rotations"][r]
                        expected = replica.source(active, value["coefficients"])
                        if t != expected:
                            raise ValueError("stale rotation replica")
                    if tuple(t.shapes) != shape or DataType(t.dtype) != dtype:
                        raise ValueError("invalid resident Window source")
                    active.input(t, child=0, core=c)
                    args.add_tensor(t, read)
            else:
                bind_column(active, args, writers, value.nbytes, read, value.tobytes(), shape, dtype)
        bind_column(
            active,
            args,
            writers,
            256,
            read,
            lambda r: encoded["gamma"].reshape(4, 128)[r % 4].tobytes(),
            (128,),
            DataType.BFLOAT16,
        )
        bind_column(active, args, receivers, 32, read, encoded["slots"].astype("<u4").tobytes(), (8,), DataType.UINT32)
        bind_column(active, args, owners[2::3], 4, mutable, 0, (1,), DataType.UINT32)
        for word in (group_id, np.float32(rms_epsilon).view("<u4").item(), valid_rows, *physical_core_words(owners)):
            args.add_scalar(word)
        if deps:
            args.add_dep(*deps)
        return Binding(
            batch=active,
            root_args=(args,),
            workspace={ep.core: ep for ep in ws},
            outputs={
                "window": {i: i_ep for i, i_ep in zip((o for o in range(120) if o % 3 != 2), windows, strict=True)},
                "shard": dict(enumerate(shards)),
            },
        )


def cache_gamma(paths):
    return np.fromfile(Path(paths["kv_norm"]) / "gamma.bin", "<u2").reshape(4, 128)


def cache_inputs(paths):
    root = Path(paths["cache_capture"])
    return dict(
        slots=np.fromfile(root / "slots.bin", "<u4"), window=np.fromfile(root / "initial.bin", "u1").reshape(256, 544)
    )


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(handle, binding["root_args"][0], config)


# ── Private Implementation ────────────


def _encode_cache(inputs, batch):
    encoded = {}
    for name, (shape, dtype) in SPECS.items():
        value = inputs[name]
        if isinstance(value, dict):
            if batch is None and "operands" in value:
                value = dict(value)
                value["windows"] = tuple(
                    {core: operand.tensor for core, operand in row.items()} for row in value.pop("operands")
                )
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
            if name != "slots":
                data = data.astype({"kv_sum": "<f4", "window": "u1"}[name])
        encoded[name] = data
    return encoded


def check_valid_rows(valid_rows):
    if type(valid_rows) is not int or not 1 <= valid_rows <= 8:
        raise ValueError("cache valid_rows must be in [1, 8]")


def validate_slots(slots, valid_rows):
    check_valid_rows(valid_rows)
    if (
        slots.shape != (8,)
        or slots.dtype.kind not in "iu"
        or np.any(slots[:valid_rows] < 0)
        or np.any(slots[:valid_rows] >= 256)
    ):
        raise ValueError("cache requires eight integer slots with valid prefix entries in [0,256)")


class Binding(dict):
    @property
    def output_endpoints(self):
        return self["outputs"]
