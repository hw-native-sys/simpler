# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole original cases; all operator math runs through native public entries."""

SHAPES = {
    "y": ((8, 64), "bf16"),
    "norm": ((8, 64), "bf16"),
    "qa": ((8, 1280), "bf16"),
    "coefficients": ((8, 24), "f4"),
    "q": ((8, 64), "u1"),
    "qscale": ((8, 2), "u1"),
    "cube_a": ((17408,), "u1"),
    "cube_as": ((8, 4), "u1"),
}
