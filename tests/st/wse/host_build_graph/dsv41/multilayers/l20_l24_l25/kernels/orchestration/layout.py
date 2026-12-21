# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Disjoint resident destinations, separate from the allocator's ordinary low addresses."""

from .....common.topology import FA_GROUPS
from .....layers.l2_c2_full.kernels.orchestration.deploy import _cache_sizes
from .....operators.retrieval.kernels.orchestration.layout import HEADER

CODE_OFFSET = 0x6000000
STACK_OFFSET = 0x6200000
STACK_BYTES = 0x10000
ALIGNMENT = 512
CONTEXT = 1024
PAGES = CONTEXT // 128


def allocate(inputs):
    """Reserve only the cache, candidate and selection sites used after a layer returns."""
    cursor, offsets, ledger = 64 << 20, {20: {}, 24: {}, 25: {}}, []
    cache = tuple(range(8))
    attention = tuple(owner for group in FA_GROUPS for owner in group)

    def reserve(layer, name, size, owners, *, displacement=0):
        nonlocal cursor
        offsets[layer][name] = cursor
        start = cursor + displacement
        end = start + size
        ledger.append(dict(layer=layer, stage=name, offset=start, nbytes=size, end=end, owners=owners))
        cursor = (end + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    for name, nbytes in _cache_sizes(inputs).items():
        reserve(20, name, nbytes, cache)
    reserve(20, "cand_pool", 2049 * 4, tuple(range(120)))
    for layer in (20, 24):
        reserve(layer, "retrieve", 513 * 4, attention, displacement=HEADER)
    if cursor > CODE_OFFSET:
        raise ValueError("resident multi-layer data exceeds the original application code boundary")
    return offsets, tuple(ledger), cursor
