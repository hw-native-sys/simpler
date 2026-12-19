# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Private L20 stage reservations shared with the resident three-layer plan."""

from .....common.c1_cache import PAGE_ROWS
from .....operators.ffn.kernels.orchestration.deploy import frame_bytes as ffn_frame_bytes
from .....operators.gate.kernels.orchestration.deploy import frame_bytes as gate_frame_bytes
from .....operators.gate.kernels.orchestration.deploy import route_capacity
from .....operators.hc_ffn.kernels.orchestration import layout as hc_ffn_layout
from .....operators.wo_input.kernels.orchestration import layout as wo_input_layout

MIB = 1024**2
DEFAULTS = dict(
    compressor=32 * MIB,
    q=34 * MIB,
    weights=36 * MIB,
    k=38 * MIB,
    scan=39 * MIB,
    attention=40 * MIB,
    retrieve=42 * MIB,
    cand_pool=48 * MIB,
    split_k=50 * MIB,
    split_s=60 * MIB,
    combined_k=61 * MIB,
    split_pages=70 * MIB,
    combined_pages=70 * MIB + 4096,
    main_pages=70 * MIB + 8192,
)
CACHE_FIELDS = ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
STAGE_BYTES = {
    "front": 6291456,
    "wo_input": wo_input_layout.ARENA,
    "wo_projection": 1429504,
    "hc_ffn": hc_ffn_layout.ARENA,
    "gate": gate_frame_bytes(16, 2),
    "ffn": ffn_frame_bytes(16),
    "combine": 28728,
    "compressor": 190080,
    "q": 2 * 1024**2,
    "weights": 85504,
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
}


def validate_frames(binding, inputs, cache_offsets, main_page_offset):
    """Validate all simultaneously live reservations before the first upload."""
    for name, offset in DEFAULTS.items():
        binding.stage_offsets.setdefault(name, offset)
    if cache_offsets is not None:
        if set(cache_offsets) != set(CACHE_FIELDS):
            raise ValueError("cache offsets must retain every original index-cache field")
        binding.stage_offsets.update(cache_offsets)
    if main_page_offset is not None:
        binding.stage_offsets["main_pages"] = main_page_offset
    sizes = STAGE_BYTES.copy()
    del sizes["compressed_pages"]  # The chain owns this extra set of replicas.
    if not inputs.get("publish_layer_output"):
        del sizes["combine"]
    capacity = route_capacity(inputs["options"]["slot_rows"])
    split, combined = inputs["index"]["history"][:2]
    sizes.update(
        gate=gate_frame_bytes(capacity, len(inputs["ep_mx"][0])),
        ffn=ffn_frame_bytes(capacity),
        split_k=len(split) * PAGE_ROWS * 64,
        split_s=len(split) * PAGE_ROWS * 4,
        combined_k=len(combined) * PAGE_ROWS // 8 * 544,
        split_pages=len(split) * 4,
        combined_pages=len(combined) * 4,
        main_pages=len(inputs["attention"]["table"]) * 4,
    )
    end = 0
    previous = None
    for start, name in sorted((binding.offset(name), name) for name in sizes):
        if start < end:
            raise ValueError(f"L20 SRAM reservations overlap: {previous} and {name}")
        end = start + sizes[name]
        previous = name
