# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native SRAM field offsets from the original deployment allocations."""

FIELDS = {
    "gamma": (0, 256),
    "qr": (448, 256),
    "qr_codes": (256, 128),
    "qr_scales": (384, 4),
}
CODES_BYTES = sum(FIELDS["qr_scales"])
ARENA_BYTES = sum(FIELDS["qr"])
OWNERS = 80
