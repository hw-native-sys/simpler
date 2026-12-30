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

from ...common.test_support.context import START_1K, reindex_sample, source_inputs, window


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


def evaluate_chain(samples):
    from .golden import evaluate_1k  # noqa: PLC0415

    return evaluate_1k(samples)
