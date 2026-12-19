# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed cross-layer SRAM windows protected before dynamic stage allocation."""

from .....layers.fixed_frames import STAGE_BYTES

CODE_OFFSET = 0x6000000
STACK_OFFSET = 0x6200000
STACK_BYTES = 0x10000
ALIGNMENT = 512


def allocate():
    """Return three independent 512-byte-aligned sets of component arenas."""
    cursor, offsets, ledger = ALIGNMENT, {}, []
    for layer in (20, 24, 25):
        offsets[layer] = {}
        for name, nbytes in STAGE_BYTES[layer].items():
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
