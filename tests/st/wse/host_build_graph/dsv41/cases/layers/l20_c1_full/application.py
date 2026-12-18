# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full layer comparison and native public build/deploy entry."""

import numpy as np

from ....common.deployment import LI_GROUPS
from ....layers.l20_c1_full.program import build, deploy
from .. import context

INTERFACE_VERSION = 2
cases = ("l20_c1_full", "l20_c1_full_128k")
__all__ = ["build", "deploy", "example", "cases", "final_checks"]


# These records are published to downstream layers.
HANDOFF_EXACT = (
    "selected_positions",
    "candidate_blocks",
    "compressed_pool",
    "compressed_pages",
    "combined_pages",
    "split_s",
)


def candidate_pool(headers):
    if headers.shape != (8, 1, 8196) or headers.dtype != np.uint8:
        raise ValueError("expected eight complete candidate headers")
    expected = np.empty((120, *headers.shape[1:]), dtype=headers.dtype)
    for group, row in zip(LI_GROUPS, headers, strict=True):
        expected[list(group)] = row
    return expected


def compare_candidate_pool(actual, headers, compare):
    compare(actual, candidate_pool(headers))


def example(case, run, compare):
    inputs = context.make_inputs(20, case)
    expected = context.reference(inputs)
    actual = run(inputs)
    compare_candidate_pool(actual["cand_pool"], expected["candidate_blocks"], compare)
    for name, value in expected.items():
        if name in HANDOFF_EXACT:
            compare(actual[name], value)
        compare(actual[name], final_check="layer_precision")


final_checks = {"layer_precision": context.check_c1_precision}
