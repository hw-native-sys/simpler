# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)

from ...common.golden import layer_math, recipes
from ...common.golden.tolerances import check
from ...common.golden.tolerances import layer_measure as measure
from ...common.test_support.context import cpu_inputs
from .inputs import make_inputs

__all__ = ["make_inputs", "reference", "check", "measure"]


# ── Results ───────────────────────────


def fields(binding, expected):
    """Bind all terminal observations to completed field allocations in original owner order."""
    from ...common.test_support.inputs import EXPERT_UP  # noqa: PLC0415

    if not binding.completion.finalized or binding.outputs.keys() != expected.keys():
        raise ValueError("L3 requires all completed terminal fields")
    result = {}
    for name, array in expected.items():
        endpoints = binding.outputs[name]
        dtype = array.dtype.str
        if name == "window":
            owners = [30 * (j // 20) + 3 * (j % 20 // 2) + j % 2 for j in range(80)]
        elif name in ("selected", "weights"):
            owners = list(range(8))
        else:
            members = EXPERT_UP[int(name[4])]
            owners = list(members) if name.endswith("_count") else [members[0]]
            if name.endswith("_result"):
                dtype = "bf16"
        if len(owners) != len(endpoints) or len(owners) != len(array):
            raise ValueError(f"incorrect L3 output owner count for {name}")
        result[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return result


def prepare(case):
    inputs = make_inputs(case)
    return inputs, reference(cpu_inputs(inputs))


def execute(engine, inputs):
    from ...extra_tests.c2_reuse_fa.recipes import attention  # noqa: PLC0415

    def reuse(engine, inputs, _qr, _hidden, query, window):
        data = dict(inputs.attention, q=query, window=window, **inputs.incoming)
        return {}, attention(engine, data)

    return recipes.execute(engine, inputs, index_stage=reuse)


def measure_replay(inputs, actual, expected):
    results = {}
    for name, ref in expected.items():
        if name == "weights" or "_weight_" in name:
            results[name] = recipes.measure_tensor(actual[name], ref, state=True)
        elif name.endswith("_result"):
            results[name] = recipes.measure_tensor(actual[name], ref)
        else:
            results[name] = layer_math._measure_layer_tensor(actual[name], ref)
    return results


if __name__ == "__main__":
    raise SystemExit(recipes.c2_main("l3_c2_reuse", ("l3_c2_reuse",), prepare, execute, measure_replay))
