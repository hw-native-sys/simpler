# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import vocabulary

cases = ("full_vocabulary",)


def rounding_data():
    x = np.full((8, 4, 5120), 2**-13, np.float32)
    x[:, 1, -256:] *= -1
    pre = np.eye(4, dtype=np.float32)[np.arange(8) % 2]
    gamma = np.ones(5120, np.float32)
    weight = np.zeros((129280, 5120), np.uint16)
    weight[1071:1073, 0] = 0x4110  # 9.0
    weight[1072, 1] = 0x3A80  # 2**-10, below the BF16 rounding point at 9.0
    return x, pre, gamma, weight


def uniform_data():
    x = np.ones((8, 4, 5120), np.float32)
    pre = np.full((8, 4), 0.25, np.float32)
    gamma = np.ones(5120, np.float32)
    weight = np.zeros((129280, 5120), np.uint16)
    return x, pre, gamma, weight


def head_data():
    rng = np.random.default_rng(1218)
    x = rng.normal(0, 0.5, (8, 4, 5120)).astype(np.float32)
    pre = rng.uniform(0, 1, (8, 4)).astype(np.float32)
    gamma = rng.uniform(0.75, 1.25, 5120).astype(np.float32)
    return x, pre, gamma, vocabulary.make_inputs("full_vocabulary")["w"]
