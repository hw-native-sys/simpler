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

from ...common.golden import engram, generated_inputs, layer_math
from ...common.golden.backbone import sample
from ...common.golden.index_history import with_index_history
from ...layers.l0_swa.golden import make_inputs as swa_inputs
from ...layers.l2_c2_full.golden import input_options as c2_options
from ...layers.l20_c1_full.golden import input_options as c1_options
from ...layers.l25_c1_reuse.golden import evaluate as evaluate_reuse
from ..l20_l24_l25.golden import remote_expert_outputs, with_boundary, x_shards


def make_inputs(step, root):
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
    inp = sample(options, round_up_ep=step.family.startswith("c1_"))
    if inp.index is not None:
        inp = with_index_history(inp)
    if step.cache is not None and step.cache != i:
        # Give readers a different private mapping so a stale page table is observable.
        inp.attention["table"] = inp.attention["table"][::-1].copy()
    # The visible positions are 1..8 in C2 and 8..15 in SWA and C1.
    rng = np.random.default_rng([41080, i])
    start = options.get("index_start", 8)
    generated_inputs._binary(
        root / "window", initial=generated_inputs._window(rng), slots=np.arange(start, start + 8, dtype="<u4")
    )
    for name, n, k in (("projection", 32768, 1280), ("kv_projection", 512, 5120)):
        generated_inputs._weights(rng, root / name, (n // 32, k, 32), (k // 64, n, 2), 123)
        inp.options[name] = str(root / name)
    generated_inputs._rope(root / "wo/D96", inverse=True)
    generated_inputs._weights(rng, root / "wo/D99", (8, 32, 4096, 32), (8, 64, 1024, 2), 123)
    generated_inputs._weights(rng, root / "wo/D102", (160, 8192, 32), (128, 5120, 2), 123)
    inp.options.update(cache_capture=str(root / "window"), capture_root=str(root / "wo"))
    return inp


def _evaluate(step, inp):
    if inp.engram is not None:
        y = engram.reference(dict(inp.engram, x=inp.front[0][0]))["y"]
        x = y.reshape(80, 8, 4, 64).transpose(1, 2, 0, 3).reshape(8, 4, 5120)
        inp = with_boundary(inp, x, inp.front[0][1], inp.incoming)
    if step.family == "c1_reuse":
        return evaluate_reuse(inp)
    if step.family == "swa":
        return layer_math.evaluate(inp)
    result = layer_math.evaluate_recipes(inp, wse_mhc=True)
    if step.family == "c2_reuse":
        result.update(
            layer_math.evaluate_experts(
                inp, result["dispatch_input"], result["choices"], result["weights"], projection_bf16=True
            )
        )
    return result


class Reference:
    def __init__(self):
        self.boundary = None
        self.cache = {}

    def advance(self, step, inp, remote=None):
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
