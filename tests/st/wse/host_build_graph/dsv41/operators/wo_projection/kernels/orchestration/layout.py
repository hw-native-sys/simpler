# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

OUT = 0
PARTIAL = 1024
SCRATCH = PARTIAL + 8 * 5120 * 4
ACTIVATION = 8 * (4096 + 128)
RS_BLOCK_BYTES = 8 * 80 * 8
RS_SRC = 0
RS_DST = 64 * RS_BLOCK_BYTES
RS_SCRATCH = RS_DST + RS_BLOCK_BYTES
RS_SCRATCH_BYTES = 127 * RS_BLOCK_BYTES
COMM_NOTIFY = RS_SCRATCH + RS_SCRATCH_BYTES
COMM_NOTIFY_BYTES = 128
COMM_BYTES = COMM_NOTIFY + COMM_NOTIFY_BYTES
BF16_SHARD = 0
GATHER_DST = 1344
SCATTER_SRC = 6528
GATHER_SCRATCH = 11712
SCATTER_SCRATCH = 14336
LANE_BYTES = (16 + 80 + 64 + 64 * 4 + 64 * 32 + 4 * 4 + 4 * 32 + 5 * 4 + 5 * 32 + 63) & ~63
TABLE_BYTES = LANE_BYTES
WEIGHTS = (("wa", (4096, 128)), ("sa", (128, 128)), ("wb", (128, 5120)), ("sb", (5120, 4)))
WEIGHT_BYTES = sum(rows * cols for _, (rows, cols) in WEIGHTS)
