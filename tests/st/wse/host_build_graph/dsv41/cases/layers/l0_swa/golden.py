# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference for the two sliding-window layers."""

from ...common.golden.backbone import sample
from ...common.golden.generated_inputs import generated
from ...common.golden.layer_math import layer_reference as reference
from ...common.layer_precision import check, measure

__all__ = ["make_inputs", "reference", "measure", "check"]


CASE_LAYERS = {"l0_swa": 0, "with_engram": 1}


def make_inputs(case):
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
        round_up_ep=True,
    )
