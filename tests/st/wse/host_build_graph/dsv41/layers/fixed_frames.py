# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Protect fixed stage storage from dynamic front and output allocations."""

from simpler.task_interface import DataType

from ..common.deployment import require_die
from ..operators.c1_compressor.kernels.orchestration import layout as compressor_layout
from ..operators.ffn.kernels.orchestration.deploy import combine_frame_bytes
from ..operators.weights.kernels.orchestration import layout as weights_layout

MIB = 1024**2

STAGE_BYTES = {
    20: {
        "combine": combine_frame_bytes(),
        "compressor": compressor_layout.ARENA,
        "q": 2 * 1024**2,
        "weights": weights_layout.ARENA,
        "k": 256 * 1024,
        "scan": 64,
        "retrieve": 1024**2,
        "cand_pool": 8196,
        "attention": 1024**2,
        "split_k": 8192,
        "split_s": 512,
        "combined_k": 8704,
        "split_pages": 4,
        "combined_pages": 4,
        "main_pages": 8,
        "compressed_pages": 8,
    },
    24: {
        "combine": combine_frame_bytes(),
        "q": 2 * 1024**2,
        "weights": weights_layout.ARENA,
        "scan": 64,
        "attention": 5 * 1024**2,
    },
    25: {
        "combine": combine_frame_bytes(),
        "attention": 1024**2,
    },
}


C1_OFFSETS = dict(
    compressor=32 * MIB,
    q=34 * MIB,
    weights=36 * MIB,
    k=38 * MIB,
    scan=39 * MIB,
    attention=40 * MIB,
    retrieve=42 * MIB,
    cand_pool=48 * MIB,
)


def reserve_c1(binding, inputs, layer, **cache):
    """Protect fixed index and attention stages before MLA allocates its role frames."""
    sizes = dict(STAGE_BYTES[layer])
    if layer == 20:
        split, combined = inputs["index"]["history"][:2]
        sizes.update(
            split_k=len(split) * 128 * 64,
            split_s=len(split) * 128 * 4,
            combined_k=len(combined) * 16 * 544,
            split_pages=len(split) * 4,
            combined_pages=len(combined) * 4,
            main_pages=len(inputs["attention"]["table"]) * 4,
        )
        # The extra immutable page copy belongs to the three-layer caller.
        del sizes["compressed_pages"]
    if not inputs.get("publish_layer_output"):
        del sizes["combine"]

    def frames(binding, inputs, child, core):
        for name, size in sizes.items():
            if (name in cache or name == "k") and (child or core >= 8):
                continue
            if name in ("compressor", "weights", "combine") and core >= 20:
                continue
            if name == "attention" and layer != 24 and core % 3 == 2:
                continue
            offset = cache[name] if name in cache else binding.offset(name, C1_OFFSETS.get(name))
            yield name, offset, size

    reserve(binding, inputs, frames)


def reserve(binding, inputs, frames):
    memories = require_die(binding.worker, binding.device_ids)
    for child, memory in enumerate(memories):
        for core in range(30):
            window = memory.get_base_addr(coreid=core)
            for name, offset, size in frames(binding, inputs, child, core):
                if offset < 0 or size <= 0 or offset + size > window.nbytes:
                    raise ValueError(f"{name} exceeds application SRAM on child {child} Core {core}")
                region = (window + offset).tensor((size,), DataType.UINT8)
                memory.bind_input(region, shape=(size,), dtype=DataType.UINT8)
