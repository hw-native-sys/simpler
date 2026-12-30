# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent short-history EP128 reference. Only remote expert returns go to the device."""

from dataclasses import replace

import numpy as np

from ...common.golden import layer_math
from ...layers.l25_c1_reuse.golden import evaluate as evaluate_reuse
from ...operators.engram import golden as engram
from ..l20_l24_l25.golden import remote_expert_outputs, with_boundary, x_shards


def layer_sources(layer):
    """Independent EP128 source generations in model execution order."""
    if not 0 <= layer < 40:
        raise ValueError("invalid backbone layer")
    if layer < 2:
        return "swa", None, None
    if layer < 20:
        producer = max(n for n in (2, 8, 14) if n <= layer)
        return ("c2_full" if layer == producer else "c2_reuse"), producer, producer
    selection = max(n for n in (20, 24, 28, 32, 36) if n <= layer)
    family = "c1_full" if layer == 20 else "c1_reindex" if layer == selection else "c1_reuse"
    return family, 20, selection


def _evaluate(step, inp):
    inp, _ = engram.apply_to_layer(inp)
    if step.family == "c1_reuse":
        return evaluate_reuse(inp)
    if step.family == "swa":
        return layer_math.evaluate_swa(inp)
    return layer_math.evaluate_recipes(inp, wse_mhc=True)


class Reference:
    def __init__(self):
        self.boundary = None
        self.cache = {}

    def advance(self, step, inp, remote=None):
        if tuple(step[1:]) != layer_sources(step.layer):
            raise ValueError(f"L{step.layer} generation mismatch")
        logical = with_boundary(inp, *self.boundary, self.cache) if self.boundary is not None else inp
        if step.cache is not None and step.cache != step.layer:
            # Pool and page table belong to the same generation, including on a rescan.
            logical = replace(logical, attention=dict(logical.attention, table=self.cache["table"]))
        result = _evaluate(step, logical)
        if step.family.endswith("_full"):
            self.cache = dict(pool=result["pool"], table=inp.attention["table"], ids=result["ids"])
        if step.family == "c1_full":
            blocks = [np.arange((len(row) + 7) // 8, dtype="<i4") for row in result["ids"]]
            self.cache.update(
                candidates=layer_math.headers(blocks, 2048).view("<i4")[:, 0, 1:],
                lengths=np.array([len(row) for row in blocks]),
                combined=[result["combined_k"]],
                combined_pages=inp.index["history"][1],
            )
        if step.family == "c1_reindex":
            self.cache["ids"] = result["ids"]
        if remote is None:
            remote = remote_expert_outputs(logical, result)
        tail = layer_math.recipes_moe_tail(logical, result, remote_outputs=remote)
        x, pre = tail["layer_output"], result["ffn_coeff"][:, :4]
        self.boundary = x, pre
        if not np.isfinite(x).all() or not np.isfinite(pre).all():
            raise ValueError(f"L{step.layer}: nonfinite CPU reference")
        return remote, dict(x=x_shards(x), pre_mix=pre, ids=result.get("ids"), choices=result["choices"])
