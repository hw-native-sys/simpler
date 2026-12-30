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
from simpler.task_interface import CoreCallable

from ...common import host_binding
from ...common.compiler import compiler_with_flags
from ...common.exchange.native import upload
from ...common.orchestration.native_arguments import NativeBindings
from ...common.topology import CORES, device_id, physical_core_id, placement_override
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.layout import FIELDS

HERE = Path(__file__).parent
CORE_FIELDS = [D.INOUT] + [D.IN] * (len(FIELDS) - 1)


def children(platform="wsesim", *, build_dir, pto_isa_root=None, c2_reuse_mla=False):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = compiler_with_flags(platform, *(["-DDSV41_C2_REUSE_MLA"] if c2_reuse_mla else []))
    incore = compiler.compile_incore(
        str(HERE / "kernels/incore/kernel.cpp"),
        core_type="",
        pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(build_dir),
    )
    return [(134, CoreCallable.build(signature=CORE_FIELDS + [D.SCALAR] * 15, binary=incore))]


def publish_pool(binding):
    """Complete one deferred Host upload or adopt the producer's initialized pool."""
    source = binding["source"]
    if source.published:
        raise ValueError("the attention pool has already been published")
    if source.upload is not None:
        source.upload.publish(source.worker, upload)
        source.upload = None
        source.generation.retire_with(source.batch)
    if source.producer is not None:
        current = source.producer["generation"]
        if source.generation is not current and source.generation.staged is not source.batch:
            raise ValueError("attention pool was replaced before launch")
        source.generation = current
        source.revision = current.revision
    source.published = True
    binding.validate()


def prepare(
    worker, inputs, *, device_ids=None, group_id=2, placement=None, batch=None, publish=False, c2_reuse_mla=False
):
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
    values.setdefault("query", values.get("q"))
    values.setdefault("visible", values.get("slots", values.get("window_slots")))
    if "front" not in values and not isinstance(values["query"], dict):
        values["query"] = encode_query(values["query"])
    with host_binding.preparation(worker, batch) as active:
        binding = deployment.prepare(
            active, values, device_ids=devices, group_id=group_id, placement=placement, publish=publish
        )
        physical = tuple(physical_core_id(owner, placement) for owner in range(CORES))
        sources = values["front"]["outputs"] if "front" in values else values
        source_cores = (
            core
            for name in ("query", "window")
            if isinstance(sources.get(name), dict)
            for row in sources[name]["cores"]
            for core in row
        )
        abi = NativeBindings(worker, devices, core_ids=tuple(dict.fromkeys((*physical, *source_cores))))
        if "pool_tensors" in binding:
            abi.bind_home(active, binding["pool_tensors"], writer_children=())
            abi.bind_operands(active, binding.get("fixed_operands", ()))
        abi.add("attention", binding["tasks"])
        binding["root_args"] = abi.seal(active)
        binding["bindings"] = abi
        binding["c2_reuse_mla"] = c2_reuse_mla
    if batch is None and "source" in binding:
        try:
            publish_pool(binding)
        except BaseException:
            host_binding.rollback_batch(active)
            raise
    return binding


def build_device(binding, work_dir, *, platform="wsesim", pto_isa_root=None, c2_reuse_mla=None):
    if c2_reuse_mla is not None and binding["c2_reuse_mla"] != c2_reuse_mla:
        raise ValueError("Sparse Attention build mode differs from the prepared binding")
    target = binding["bindings"].compile_callable(
        platform,
        HERE / "kernels/orchestration/orchestration.cpp",
        work_dir,
        children(platform, build_dir=work_dir, pto_isa_root=pto_isa_root, c2_reuse_mla=binding["c2_reuse_mla"]),
    )
    binding["compiled_c2_reuse_mla"] = binding["c2_reuse_mla"]
    return target


def launch(worker, handle, binding, config, *, compiled_for=None):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    binding.validate()
    abi, batch, args = binding["bindings"], binding["batch"], binding["root_args"]
    abi.require_live(batch, args)
    source = binding if compiled_for is None else compiled_for
    abi.require_callable(handle, compiled_for=source["bindings"])
    if binding["c2_reuse_mla"] != source["compiled_c2_reuse_mla"]:
        raise ValueError("Sparse Attention build mode differs from the compiled callable")
    return batch.launch(handle, args[0], config)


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


def draft_visibility(positions, slots):
    """Translate the full K7 noncausal block to K134's physical window indices."""
    slots = np.asarray(slots)
    positions = np.asarray(positions)
    if positions.shape != (8, 256) or np.any(positions[:, 128:] != -1) or np.any(positions[7] != -1):
        raise ValueError("Draft requires seven window queries and one empty PAD query")
    visible = positions[:, :128]
    valid = visible >= 0
    if np.any(visible[valid] >= len(slots)) or np.any(visible < -1):
        raise ValueError("Draft query refers to a missing history or temporary slot")
    result = np.full((8, 128), -1, "<i4")
    result[valid] = slots[visible[valid]]
    return result
