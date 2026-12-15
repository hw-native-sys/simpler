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
W = 1024
PARTIAL = 66560
GAMMA = 82944
Q_SOURCE = 84992
Q_GATHER = 85312
LATENT = 102720
NORMALIZED = 110912
ROTATED = 111936
ROTATION = 112064
PAGES = 114112
MAIN = 118208
OBS = 118272
PROJECTION_OBS = OBS + 4 * 80 * 56
Q_OBS = PROJECTION_OBS + 4 * 80 * 56
LATENT_OBS = Q_OBS + 4 * 80 * 56
ARENA = 190080
PUBLISH_STATS = ARENA - 128
