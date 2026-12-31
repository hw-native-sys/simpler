# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Window projections for the C2 MLA front and standalone QKV.

MLA takes the five children, per-core model records and request columns into one layer Run.
Standalone callers register the QKV program and own the wait and release of its batch."""

import hashlib
import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import (
    allocate_frames,
    bind_column,
    device_id,
    encode_bf16,
    flash_norm_compiler,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
)
from ..qa_norm.program import qa_weights
from ..window_cache.program import bf16_rotation, cache_fields, cache_weights

SPECS = {
    "qr_input": ((8, 1280), DataType.UINT8),
    "qr_scales": ((8, 40), DataType.UINT8),
    "wq": ((1280, 32768), DataType.UINT8),
    "sq": ((32768, 40), DataType.UINT8),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "hidden": ((80, 8, 64), DataType.BFLOAT16),
    "wkv": ((5120, 512), DataType.UINT8),
    "skv": ((512, 160), DataType.UINT8),
}


__all__ = [
    "encode_inputs",
    "prepare",
    "children",
    "launch",
    "build",
    "capture_projection_inputs",
]


# ── Program Build ─────────────────────


def window_children(*, build_dir, flash_norm=True, qa_kernel=14, compensated=True, managed=False, compiled=None):
    """Build the five leaves used by the C2 front."""

    children = []
    for kernel, module, source, signature in (
        (14, "qa_norm", "t14_qa_norm", [D.IN, D.OUT, D.IN] + [D.SCALAR] * 2),
        (17, "window_qkv", "t17_window_query", [D.OUT] + [D.IN] * 3),
        (137, "window_qkv", "t137_window_query_compensated", [D.OUT] + [D.IN] * 3),
        (18, "window_qkv", "t18_window_kv", [D.INOUT, D.IN, D.IN] + [D.SCALAR] * 3),
        (20, "window_cache", "t20_window_cache", [D.IN] * 3 + [D.OUT] + [D.SCALAR] * 3),
        (221, "window_cache", "t221_window_replicas", [D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 3),
    ):
        if not managed and kernel == (17 if compensated else 137):
            continue
        target = Path(build_dir) / str(kernel)
        target.mkdir(parents=True, exist_ok=True)
        compiler = flash_norm_compiler("wsesim", flash_norm=flash_norm and kernel == 14)
        binary = compiler.compile_incore(
            str(Path(__file__).parents[1] / module / "kernels/incore" / (source + ".cpp")),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(target),
        )
        core = CoreCallable.build(signature=signature, binary=binary)
        if compiled is not None and kernel in (17, 137):
            compiled[17, kernel == 137] = core
        children.append((qa_kernel if kernel == 14 else kernel, core))
    return children


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    result = []
    for kernel_id, source, signature in (
        (17, "incore/t17_window_query.cpp", [D.OUT] + [D.IN] * 3),
        (137, "incore/t137_window_query_compensated.cpp", [D.OUT] + [D.IN] * 3),
        (18, "incore/t18_window_kv.cpp", [D.INOUT, D.IN, D.IN] + [D.SCALAR] * 3),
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


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        platform=platform,
        signature=[D.OUT] * 64 + [D.INOUT] * 40 + [D.IN] * 272 + [D.SCALAR] * 15,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


# ── Resource Planning ─────────────────


def window_plan(inputs, query_cores, kv_cores):
    """Pack model-only records on the corresponding projection cores."""
    query, kv = _sites(query_cores, kv_cores)
    if "qkv" in inputs:
        source = inputs["qkv"]
    else:
        q, k, rotation = capture_projection_inputs(inputs["options"])
        source = dict(q, **k, rotation=rotation)
    encoded = encode_inputs(source)
    model = qa_weights(inputs["front"][1])
    gamma = cache_weights(inputs)
    # Query weights follow K14 gamma. Only the first 32 KV ranks also consume cache gamma.
    for rank, core in enumerate(query):
        cols = slice(rank * 512, (rank + 1) * 512)
        model[core] += encoded["wq"][:, cols].tobytes() + encoded["sq"][cols].tobytes()
    for rank, core in enumerate(kv):
        weight = encoded["wkv"][128 * rank : 128 * (rank + 1)].tobytes()
        scales = encoded["skv"][:, 4 * rank : 4 * (rank + 1)].tobytes()
        model[core] = weight + scales + (gamma[rank % 4] if rank < 32 else b"")
    return model, dict.fromkeys(model, 24576)


# ── Request Preparation ───────────────


def bind_window_fields(batch, inputs, query_cores, kv_cores):
    """Allocate each root on its producer or receiver in Entry column order."""
    query, kv = _sites(query_cores, kv_cores)
    window, slots = cache_fields(inputs)
    if "qkv" in inputs:
        rotation = inputs["qkv"]["rotation"]
    else:
        read = capture(inputs["options"]["rotation"])
        rotation = np.stack([read(n, "<f4", (8, 64))[:, ::2] for n in ("cos", "sin")], axis=2)
    rotation_bytes = bf16_rotation(np.asarray(getattr(rotation, "data", rotation))).astype("<f4", copy=False).tobytes()
    device = device_id(batch.worker)

    def column(cores, size, role, data=None, shape=None, dtype=DataType.UINT8):
        addresses, _ = allocate_frames(batch, cores, size)
        result = []
        for core, addr in zip(cores, addresses, strict=True):
            ep = Endpoint(addr, size, 0, core, device)
            role(ep.tensor(shapes=shape, dtype=dtype), address=addr, child=0, core=core, data=data)
            result.append(ep)
        return tuple(result)

    receivers = tuple(30 * r + j for r in range(4) for j in range(30) if j % 3 != 2)
    others = tuple(30 * r + j for r in range(4) for j in range(2, 30, 3))
    # Each request seeds the 80 FA windows and clears masks and KV collective readiness.
    # Rotation and shard columns follow physical core order, independent of K20 launch order.
    return {
        "Window": column(receivers, 139264, batch.workspace, window, (256, 544)),
        "slot_storage": column(receivers, 32, batch.input, slots, (8,), DataType.UINT32),
        "K221.gather_mask": column(others, 4, batch.workspace, 0, (1,), DataType.UINT32),
        "QANorm.packet": column(tuple(30 * (i % 4) + i // 4 for i in range(80)), 132, batch.output),
        "QKV.query": column(sorted(query), 8192, batch.output, shape=(8, 512), dtype=DataType.BFLOAT16),
        "QKV.kv": column(tuple(30 * (i % 4) + 20 + i // 4 for i in range(40)), 70720, batch.workspace, 0),
        "Window.shard": column(sorted(kv[:32]), 136, batch.output),
        "rotation": column(sorted(query + kv[:32]), 2048, batch.input, rotation_bytes)
        if inputs.get("rotation_bytes") or inputs.get("stage_placements", {}).get("wo_input")
        else column(sorted(query + kv[:32]), 2048, batch.input, rotation_bytes, (8, 32, 2), DataType.FLOAT32),
    }


def prepare(
    worker,
    inputs,
    *,
    batch=None,
    device_ids=None,
    core_ids=None,
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
):
    device = device_id(worker, device_ids)
    core_ids = placement_override(core_ids)
    if "options" in inputs:
        q, kv, rotation = capture_projection_inputs(inputs["options"])
        inputs = dict(inputs, **q, **kv, rotation=rotation)
    encoded = encode_inputs(inputs)
    missing = SPECS.keys() - encoded.keys()
    if missing:
        raise ValueError(f"missing QKV input fields: {sorted(missing)}")
    with preparation(worker, batch) as active:
        cleanup = ExitStack()
        active.callback(cleanup.close)
        query, kv = _sites(query_cores or (tuple(range(16)),) * 4, kv_cores or (tuple(range(20, 30)),) * 4)

        def actual(c):
            return physical_core_id(30 * (c // 30) + c % 30, core_ids)

        query, kv = tuple(map(actual, query)), tuple(map(actual, kv))
        args = TaskArgs()

        def column(cores, n, tag, payload=None, shape=None, dtype=DataType.UINT8):
            return bind_column(active, args, cores, n, tag, payload, shape, dtype, cleanup)

        read = TensorArgType.INPUT
        projected = column(query, 8192, TensorArgType.OUTPUT_EXISTING, shape=(8, 512), dtype=DataType.BFLOAT16)
        records = column(kv, 70720, TensorArgType.INOUT, 0)
        column(query, 10560, read, encoded["qr_input"].tobytes() + encoded["qr_scales"].tobytes())
        column(
            query,
            675840,
            read,
            lambda r: encoded["wq"][:, 512 * r : 512 * (r + 1)].tobytes()
            + encoded["sq"][512 * r : 512 * (r + 1)].tobytes(),
        )
        column(query, 2048, read, encoded["rotation"].tobytes(), (8, 32, 2), DataType.FLOAT32)
        column(kv, 2048, read, lambda r: encoded["hidden"][2 * r : 2 * r + 2].tobytes())
        column(
            kv,
            67584,
            read,
            lambda r: encoded["wkv"][128 * r : 128 * (r + 1)].tobytes()
            + encoded["skv"][:, 4 * r : 4 * r + 4].tobytes(),
        )
        if type(group_id) is not int or group_id not in range(8):
            raise ValueError("invalid KV group")
        for word in (int(compensated), group_id, *physical_core_words(query + kv)):
            args.add_scalar(word)
        rotation, owned = allocate_frames(active, kv[:32], 2048)
        cleanup.callback(owned.pop_all().close)
        replicas = []
        rotations = []
        for c, a in zip(kv[:32], rotation, strict=True):
            view = active.view(a.tensor((8, 32, 2), DataType.FLOAT32), address=a, child=0, core=c)
            rotations.append(RotationReplica(active, view, encoded["rotation"].tobytes()))
            replicas.append(Endpoint(a, 2048, 0, c, device))
        outputs = {
            "query": dict(endpoints=projected),
            "kv_rotation": dict(endpoints=tuple(replicas), coefficients=encoded["rotation"].tobytes()),
        }
        for name, start, n in (("kv_sum", 1088, 16384), ("kv_codes", 0, 1024), ("kv_scales", 1024, 32)):
            outputs[name] = dict(endpoints=tuple(ep.slice(start, n) for ep in records))
        binding = Binding(batch=active, args=args, cleanup=cleanup, outputs=outputs, rotations=rotations)
    if batch is None:
        for replica in rotations:
            replica.retain_initialized(cleanup)
    return binding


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


def encode_inputs(inputs, *, kv_only=False):
    encoded = {}
    for name, (shape, _) in SPECS.items():
        if kv_only and name in ("qr_input", "qr_scales", "wq", "sq"):
            continue
        if name not in inputs and name in ("qr_input", "qr_scales", "hidden"):
            continue
        value = inputs[name]
        if isinstance(value, (Tensor, dict)):
            raise TypeError(f"QKV Host encoding requires an array for {name}")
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


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    args = binding["args"]
    return binding["batch"].launch(handle, args, config)


# ── Private Implementation ────────────


def _sites(query_cores, kv_cores):
    query, kv = tuple(map(tuple, query_cores)), tuple(map(tuple, kv_cores))
    if (
        len(query) != 4
        or len(kv) != 4
        or any(len(row) != 16 or len(set(row)) != 16 or not set(row) <= set(range(20)) for row in query)
        or any(len(row) != 10 or set(row) != set(range(20, 30)) for row in kv)
    ):
        raise ValueError("invalid projection owner rows")
    return tuple(tuple(30 * r + row[r][j] for j in range(len(row[0])) for r in range(4)) for row in (query, kv))


def capture(path):
    root = Path(path)
    meta = json.loads((root / "source.json").read_text())

    def read(name, dtype, shape):
        return np.frombuffer(checked(root, meta, name), dtype).reshape(shape)

    return read


def checked(root, meta, name):
    raw = (root / (name + ".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"][name]:
        raise ValueError("capture hash mismatch " + name)
    return raw


@dataclass(frozen=True)
class RotationReplica:
    """Hold the actual coefficient view until its owning allocation retires."""

    batch: object
    view: object
    coefficients: bytes
    _live: bool = field(default=True, init=False, compare=False)
    _retained: bool = field(default=False, init=False, compare=False)

    def __post_init__(self):
        self.batch.input(self.view, data=self.coefficients)
        self.batch.callback(self._release)

    def _release(self):
        if not self._retained:
            object.__setattr__(self, "_live", False)

    def retain_initialized(self, cleanup):
        if not self._live or self._retained:
            raise ValueError("invalid rotation generation")
        cleanup.callback(object.__setattr__, self, "_live", False)
        object.__setattr__(self, "_retained", True)

    def source(self, batch, coefficients):
        if coefficients != self.coefficients:
            raise ValueError("stale rotation replica")
        if self.batch.worker is not batch.worker:
            raise ValueError("rotation replica belongs to another Worker")
        if not self._live or (self.batch is not batch and not self._retained):
            raise ValueError("rotation replica has no live initialized producer generation")
        return self.view if self.batch is batch else self.view.tensor


class Binding(dict):
    @property
    def output_endpoints(self):
        return {k: dict(enumerate(v["endpoints"])) for k, v in self["outputs"].items()}
