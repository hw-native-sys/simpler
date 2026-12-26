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
    "wqa": (29120, 147456),
    "wscale": (176576, 5120),
    "y": (181696, 1024),
    "norm": (182720, 1024),
    "statistics": (183744, 1024),
    "packed": (184768, 40960),
    "q": (225728, 512),
    "qscale": (226240, 16),
    "coefficients": (226304, 768),
    "qa": (227072, 20480),
    "scratch": (247552, 512),
    "cube_a": (248064, 17408),
    "cube_as": (265472, 32),
}
ARENA_BYTES = 265536
COMM_SRC = ARENA_BYTES
COMM_SRC_BYTES = 81920
COMM_DST = COMM_SRC + COMM_SRC_BYTES
COMM_DST_BYTES = 81920
COMM_SCRATCH = COMM_DST + COMM_DST_BYTES
COMM_SCRATCH_BYTES = 162560
COMM_NOTIFY = COMM_SCRATCH + COMM_SCRATCH_BYTES
COMM_NOTIFY_BYTES = 320
STAT_NOTIFY_OFFSET = 0
PACKED_NOTIFY_OFFSET = 128
INPUT_NOTIFY_OFFSET = 256
FRAME_BYTES = COMM_NOTIFY + COMM_NOTIFY_BYTES
REDUCTION_TABLE_BYTES = 320 + 2560 + 2560
TABLE_BYTES = REDUCTION_TABLE_BYTES + 3264
