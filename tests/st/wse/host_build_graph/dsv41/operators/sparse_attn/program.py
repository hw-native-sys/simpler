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
from ...common.compiler import compiler_with_flags
from ...common.deployment import CORE_LIST_WORDS
from ...common.exchange.native import upload
from ...common.orchestration.native_arguments import NativeBindings
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.layout import FIELDS, PAGED_FIELDS

HERE = Path(__file__).parent
BOUND_SCALARS = 6 + 4 * CORE_LIST_WORDS
PAGED_SCALARS = BOUND_SCALARS + 1
CORE_FIELDS = [D.INOUT] + [D.IN] * (len(FIELDS) - 1)
PAGED_SIGNATURE = ([D.INOUT] + [D.IN] * (len(PAGED_FIELDS) - 1)) * 20 + [D.IN]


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
    return [(134, CoreCallable.build(signature=CORE_FIELDS + [D.SCALAR] * 2, binary=incore))]


def _build(work_dir, pto_isa_root, name, signature, *, c2_reuse_mla=False):
    compiled = children(build_dir=work_dir, c2_reuse_mla=c2_reuse_mla, pto_isa_root=pto_isa_root)
    orch = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
    )
    return ChipCallable.build(
        signature=signature,
        func_name=name,
        config_name=f"{name}_config",
        binary=orch,
        children=compiled,
    )


def build_program(work_dir, *, pto_isa_root=None):
    return _build(work_dir, pto_isa_root, "bound_attention", CORE_FIELDS * 20 + [D.SCALAR] * BOUND_SCALARS)


def build_reuse(work_dir, *, pto_isa_root=None, c2_reuse_mla=False):
    return _build(
        work_dir,
        pto_isa_root,
        "paged_attention",
        PAGED_SIGNATURE + [D.SCALAR] * PAGED_SCALARS,
        c2_reuse_mla=c2_reuse_mla,
    )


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


def prepare(worker, inputs, *, device_ids=deployment.DEVICE_IDS, group_id=2, placement=None, batch=None):
    values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
    values.setdefault("query", values.get("q"))
    values.setdefault("visible", values.get("slots", values.get("window_slots")))
    if "front" not in values and not isinstance(values["query"], dict):
        values["query"] = encode_query(values["query"])
    with host_binding.preparation(worker, batch) as active:
        binding = deployment.prepare(
            active, values, device_ids=tuple(device_ids), group_id=group_id, placement=placement
        )
        if "source" not in binding:
            binding["bindings"] = NativeBindings(worker, device_ids).add("storage", binding["tasks"])
    if batch is None and "source" in binding:
        try:
            publish_pool(binding)
        except BaseException:
            host_binding.rollback_batch(active)
            raise
    return binding


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    binding.validate()

    def root(orch, _args, _config):
        calls = [host_binding.invocation_args(task, ()) for task in binding.task_args_by_device]
        return orch.submit_next_level_group(handle, calls, config, workers=list(range(4)))

    return binding["batch"].launch(root)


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
