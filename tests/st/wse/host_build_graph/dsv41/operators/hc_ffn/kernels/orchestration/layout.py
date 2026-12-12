# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private SRAM allocation corresponding to hc_ffn deploy.py."""

REGIONS = {
    "residual": (0, 4096),
    "attention": (4096, 1024),
    "coeff": (5120, 768),
    "fn": (5888, 32768),
    "scale": (38656, 12),
    "bias": (38784, 96),
    "gamma": (38912, 10240),
    "z": (49152, 4096),
    "work": (53248, 4096),
    "statistics": (57344, 1024),
    "ffn_coeff": (58368, 768),
    "norm": (59136, 1024),
}
ARENA_BYTES = 60160
OWNERS = 80
LOCAL_OWNERS = 20
STATS_BYTES = 1024
TRANSPORT_BYTES = 81 * STATS_BYTES
