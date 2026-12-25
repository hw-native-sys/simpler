# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import numpy as np


def split_scan_inputs(inputs, *, shift_pages):
    """Prepare split K/S while the independent reference uses interleaved records."""
    packed = inputs["combined"]
    split_pages = inputs["combined_pages"]
    if shift_pages:
        # Shift split pages by one physical page. A page holds 16 groups of eight keys.
        packed = np.roll(packed, 16, axis=0)
        split_pages = (split_pages + 1) % len(split_pages)
    split = dict(split_k=packed[:, :512].reshape(-1, 64), split_s=packed[:, 512:].reshape(-1, 4))
    return dict(
        inputs,
        query_codes=inputs["query"],
        scan_weights=inputs["weight"],
        cand_pool=inputs["blocks"],
        history=(split_pages,),
        read_only_cache=split,
    )
