# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic L0 and L1 samples."""

from ...common.golden.backbone import generated, sample

CASE_LAYERS = {"l0_swa": 0, "with_engram": 1}


def make_inputs(case):
    if case == "l0_swa_128k":
        from ...common.test_support.context import START_128K, source_inputs  # noqa: PLC0415

        return source_inputs(0, START_128K)
    if case not in CASE_LAYERS:
        raise ValueError(case)
    layer = CASE_LAYERS[case]
    return sample(
        dict(
            cache_capture=str(generated("window-20")),
            swa_sample=str(generated("swa")),
            swa_window_source=str(generated("c1")),
            layer=layer,
            input_pattern="embedding",
        ),
    )
