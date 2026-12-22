# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the preceding cache and candidate heads to C1 rescoring."""

from ....l20_c1_full.kernels.orchestration.deploy import prepare_rescan
from ....l25_c1_reuse.kernels.orchestration import deploy as reuse


def prepare(binding, inputs):
    incoming = inputs["incoming"]
    sparse = reuse.prepare(incoming)
    fields = dict(sparse)
    if "index_cache" in incoming:
        fields.update(
            index_cache=incoming["index_cache"], cand_pool=incoming["cand_pool"], completion=incoming["completion"]
        )
    else:
        fields["read_only_cache"] = incoming["read_only_cache"]
        fields["cand_pool"] = [row[:n] for row, n in zip(incoming["candidates"], incoming["lengths"], strict=True)]
    return prepare_rescan(binding, inputs, fields, sparse)
