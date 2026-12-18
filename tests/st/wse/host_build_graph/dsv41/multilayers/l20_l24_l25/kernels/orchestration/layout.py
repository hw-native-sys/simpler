# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Caller-owned private stage reservations for the original short-history case.

These extents describe each public component arena, including its metadata.
Dependency-private fields retain their original relative offsets. Every stage
has independent storage through the final whole-chain observation.
"""

from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.deploy import (
    frame_bytes as ffn_frame_bytes,
)
from tests.st.wse.host_build_graph.dsv41.operators.gate.kernels.orchestration.deploy import (
    frame_bytes as gate_frame_bytes,
)
from tests.st.wse.host_build_graph.dsv41.operators.gate.kernels.orchestration.deploy import route_capacity
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn.kernels.orchestration import layout as hc_ffn_layout
from tests.st.wse.host_build_graph.dsv41.operators.wo_input.kernels.orchestration import layout as wo_input_layout

CODE_OFFSET = 0x6000000
STACK_OFFSET = 0x6200000
STACK_BYTES = 0x10000
ALIGNMENT = 512

STAGE_BYTES = {
    20: {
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
    },
    24: {
        "front": 6291456,
        "wo_input": wo_input_layout.ARENA,
        "wo_projection": 1429504,
        "hc_ffn": hc_ffn_layout.ARENA,
        "gate": gate_frame_bytes(16, 2),
        "ffn": ffn_frame_bytes(16),
        "combine": 28728,
        "q": 2 * 1024**2,
        "weights": 85504,
        "scan": 64,
        "attention": 5 * 1024**2,
    },
    25: {
        "front": 6291456,
        "wo_input": wo_input_layout.ARENA,
        "wo_projection": 1429504,
        "hc_ffn": hc_ffn_layout.ARENA,
        "gate": gate_frame_bytes(16, 2),
        "ffn": ffn_frame_bytes(16),
        "combine": 28728,
        "attention": 1024**2,
    },
}


def allocate(inputs=None):
    """Return three independent 512-byte-aligned sets of component arenas."""
    cursor, offsets, ledger = 0, {}, []
    for layer in (20, 24, 25):
        offsets[layer] = {}
        sizes = STAGE_BYTES[layer].copy()
        if inputs is not None:
            # Combine is initialized before FFN executes. Its frame must start
            # beyond all FFN metadata, including the per-slot origin tables.
            sample = inputs[layer]
            capacity = route_capacity(sample["options"]["slot_rows"])
            sizes["gate"] = gate_frame_bytes(capacity, len(sample["ep_mx"][0]))
            sizes["ffn"] = ffn_frame_bytes(capacity)
        for name, nbytes in sizes.items():
            cursor = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            offsets[layer][name] = cursor
            reserved = (nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            ledger.append(
                dict(layer=layer, stage=name, offset=cursor, nbytes=nbytes, reserved=reserved, end=cursor + nbytes)
            )
            cursor += reserved
    if cursor > CODE_OFFSET:
        raise ValueError("resident multi-layer data exceeds the original application code boundary")
    return offsets, tuple(ledger), cursor
