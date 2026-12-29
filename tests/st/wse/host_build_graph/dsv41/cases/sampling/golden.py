# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16


def logits():
    scores = np.full((8, 129280), -10.0, np.float32)
    scores[0, 0] = 1
    scores[1, -1] = 1
    scores[2, 1071:1073] = 9
    scores[3, 1071:1073] = [9.0, 9.0 + 2**-10]
    scores[4, 64599] = -1
    scores[5, [31, 32, 267, 268, 320, 675, 1040]] = -0.5
    scores[6, [3231, 129270]] = -2
    return scores


def reference(scores):
    scores = bf16(scores)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    return np.argmax(scores, axis=1).astype(np.int32)
