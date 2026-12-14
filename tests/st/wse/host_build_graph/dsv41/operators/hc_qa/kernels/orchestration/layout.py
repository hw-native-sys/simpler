# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original tensor extents in a native per-Core SRAM arena."""

FIELDS = {
    "x": (0, 4096),
    "pre_mix": (4096, 128),
    "fn": (4224, 24576),
    "gamma": (28800, 128),
    "scales": (28928, 12),
    "base": (28992, 96),
    "wqa": (29120, 81920),
    "wscale": (111040, 5120),
    "y": (116160, 1024),
    "norm": (117184, 1024),
    "statistics": (118208, 1024),
    "packed": (119232, 40960),
    "q": (160192, 512),
    "qscale": (160704, 16),
    "coefficients": (160768, 768),
    "qa": (161536, 20480),
    "scratch": (182016, 512),
    "cube_a": (182528, 17408),
    "cube_as": (199936, 32),
}
ARENA_BYTES = 200000
