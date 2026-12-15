# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native private arena offsets derived from the source deployment allocations."""

X = 0
FOLLOWING = 1024
WK = 2048
WG = 67584
K = 133120
G = 149504
PAIRS = 165888
CARRY = 174080
NEXT_CARRY = 178176
STATE = 182272
GAMMA = 182784
LATENT = 184832
NORMALIZED = 185856
ROTATED = 186880
ROTATION = 187008
PAGES = 189056
MAIN = 193152
OBS = 193216
PROJECTION_OBS = OBS + 4 * 80 * 56
LATENT_OBS = PROJECTION_OBS + 4 * 80 * 56
ARENA = 265024

PUBLISH_STATS = ARENA - 128
