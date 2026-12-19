# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import reuse_inputs


def make_inputs(case):
    return reuse_inputs(case, 2)


def logical_inputs(inputs):
    q = (inputs["q"].astype("<u4") << 16).view("<f4")
    return dict(inputs, q=q)


def reference(inputs):
    return logical_reference(logical_inputs(inputs))


def logical_reference(data):
    fa = attend(
        data["q"],
        data["window"],
        data["visible"],
        data["sink"],
        data["pool"],
        data["table"],
        data["ids"],
        mode="a5_mla",
    )
    return dict(attention=fa.reshape(16, 32, 512))
