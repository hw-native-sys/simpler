# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check byte accounting independently of placement policy."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import classify_uploads


def test_split_copy_at_field_boundary():
    events = [dict(op="h2d", memory="sram", core="3/8", offset=16, nbytes=80), dict(op="submit")]
    regions = {"3/8": [(64, 48, "weights"), (0, 64, "input")]}
    assert classify_uploads(events, regions) == {"calls": {"packed": 1}, "nbytes": {"input": 48, "weights": 32}}


@pytest.mark.parametrize("second", [63, 65])
def test_gap_or_overlap(second):
    with pytest.raises(ValueError, match="overlap or gap"):
        classify_uploads(
            [dict(op="h2d", memory="sram", core="0/7", offset=0, nbytes=128)],
            {"0/7": [(0, 64, "input"), (second, 65, "weights")]},
        )
