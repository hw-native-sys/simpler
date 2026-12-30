# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Short-history inputs with a private rolling window per layer."""

import numpy as np

from ...common.golden import backbone
from ...common.golden.backbone import sample, with_index_history
from ...layers.l0_swa.inputs import make_inputs as swa_inputs
from ...layers.l2_c2_full.inputs import input_options as c2_options
from ...layers.l20_c1_full.inputs import input_options as c1_options


def make_inputs(step, root, *, wo_exponent=123):
    """Keep the source visibility convention and generate distinct per-layer matrices."""
    i = step.layer
    if step.family == "swa":
        options = swa_inputs("l0_swa").options.copy()
    elif i < 20:
        options = c2_options("l2_c2_full")
        options.update(source_layer=step.cache, compressed_pool_offset=(2048 + step.cache) << 20)
    else:
        options = c1_options("l20_c1_full")
    options.update(layer=i, seed=41080 + i, expert_seed=41112 + i, index_seed=41083 + i)
    if step.family.endswith("_reuse"):
        options["connected_index"] = False
    inp = sample(options)
    if inp.index is not None:
        inp = with_index_history(inp)
    if step.cache is not None and step.cache != i:
        # Give readers a different private mapping so a stale page table is observable.
        inp.attention["table"] = inp.attention["table"][::-1].copy()
    # The visible positions are 1..8 in C2 and 8..15 in SWA and C1.
    rng = np.random.default_rng([41080, i])
    start = options.get("index_start", 8)
    backbone._binary(root / "window", initial=backbone._window(rng), slots=np.arange(start, start + 8, dtype="<u4"))
    for name, n, k in (("projection", 32768, 1280), ("kv_projection", 512, 5120)):
        backbone._weights(rng, root / name, (n // 32, k, 32), (k // 64, n, 2), 123)
        inp.options[name] = str(root / name)
    backbone._rope(root / "wo/D96", inverse=True)
    backbone._weights(rng, root / "wo/D99", (8, 32, 4096, 32), (8, 64, 1024, 2), wo_exponent)
    backbone._weights(rng, root / "wo/D102", (160, 8192, 32), (128, 5120, 2), wo_exponent)
    inp.options.update(cache_capture=str(root / "window"), capture_root=str(root / "wo"))
    return inp
