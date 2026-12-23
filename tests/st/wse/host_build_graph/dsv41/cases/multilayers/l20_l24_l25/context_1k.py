# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resident execution with full candidate records over 1,017–1,024 visible positions."""

from dataclasses import replace

import numpy as np

from ...common.golden import layer_math
from ...layers.context_inputs import START_1K, source_inputs, window
from ...layers.context_selection import c1_full, reindex_sample
from ...layers.l25_c1_reuse import golden as l25
from . import golden


def make_inputs(case):
    if case != "l20_l24_l25":
        raise ValueError(case)
    source = source_inputs(20, START_1K)
    inputs = {20: source}
    for layer in (24, 25):
        opts = dict(source.options, layer=layer, cache_capture=window(layer, START_1K))
        inputs[layer] = replace(source, options=opts)
    inputs[24].index = reindex_sample(source.index, source.options["index_seed"] + 4)
    return inputs


def evaluate_chain(inputs):
    """Carry the CPU activation and full L20 block list through the original layer functions."""
    expected, remote = {}, {}
    x = pre_mix = incoming = None
    for layer in (20, 24, 25):
        sample = inputs[layer]
        if layer == 20:
            result = c1_full(sample, wse_mhc=True)
            records = layer_math.headers(result["candidates"], 2048).view("<i4")[:, 0]
            incoming = dict(
                pool=result["pool"],
                candidates=records[:, 1:],
                lengths=records[:, 0],
                combined=[result["combined_k"]],
                combined_pages=sample.index["history"][1],
            )
        else:
            sample = golden.with_boundary(sample, x, pre_mix, incoming)
            if layer == 24:
                result = layer_math.evaluate_recipes(sample, wse_mhc=True)
                incoming = dict(pool=incoming["pool"], table=sample.attention["table"], ids=result["ids"])
            else:
                result = l25.evaluate(sample)
        outputs = layer_math.layer_outputs(sample, result)
        for slot, width in enumerate((64, 64, 64, 128)):
            name = f"slot{slot}_result"
            rows = outputs[name][0]
            outputs[name] = rows.reshape(len(rows), -1, width).transpose(1, 0, 2)
        remote[layer] = golden.remote_expert_outputs(sample, result)
        tail = layer_math.recipes_moe_tail(sample, result, remote_outputs=remote[layer])
        x, pre_mix = tail["layer_output"], result["ffn_coeff"][:, :4]
        outputs["x"] = golden.x_shards(x)
        outputs["pre_mix"] = np.broadcast_to(pre_mix, (80, 8, 4))
        expected.update({f"l{layer}_{name}": value for name, value in outputs.items()})
    return expected, remote


def check_precision(case, tensors):
    inputs = make_inputs(case)
    independent, _ = evaluate_chain(inputs)
    return golden.compare_precision(tensors, inputs, independent)
