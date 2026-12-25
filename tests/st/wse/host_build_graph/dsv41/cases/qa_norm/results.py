# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Whole-operator cases with the original exact encoding/floating checks."""

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS


def read_outputs(worker, binding):
    views = {}
    for name, shards in binding.output_endpoints.items():
        dtype, shape = ("bf16", (1, 128)) if name == "qr" else ("u1", (1, FIELDS[name][1]))
        views[name] = {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in shards.items()}
    return views
