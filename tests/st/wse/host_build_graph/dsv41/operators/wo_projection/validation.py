# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read-only assertions against intermediates exposed by the original reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16


def check_contract(actual, reference_state):
    partial_bits = reference_state["fp32_total"].astype("<f4").view("<u4")
    complete_bits = (bf16(reference_state["fp32_total"]).view("<u4") >> 16).astype("<u2")
    for rank in range(64):
        group, column = divmod(rank, 8)
        codes = reference_state["codes"][group][:, 128 * column : 128 * (column + 1)]
        scales = reference_state["scales"][group][:, 4 * column : 4 * (column + 1)]
        for field, expected in (
            ("codes", codes),
            ("scales", scales),
            ("partial_bits", partial_bits),
            ("complete_bits", complete_bits),
        ):
            np.testing.assert_array_equal(actual[field][rank], expected, err_msg=f"WO {field}, logical owner {rank}")
