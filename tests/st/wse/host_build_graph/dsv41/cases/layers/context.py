# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind WSE context fixtures separately for deployment and CPU evaluation."""

import json

from ..common.golden import layer_math
from ..gate import golden as gate
from .context_inputs import START_128K, source_inputs, window
from .context_selection import c1_full, cpu_inputs, cpu_predecessor, reindex_sample
from .l0_swa import golden as swa
from .l2_c2_full import golden as c2
from .l20_c1_full import golden as c1
from .predecessors import NAMES, bind_selection, private_window_and_cache


def _native_inputs(inp, layer, source):
    base, cache, incoming = private_window_and_cache(inp, layer, source)
    if layer != 24:
        bind_selection(inp, base, cache, incoming, id_layer=2 if layer == 3 else 24)
        return
    candidates, counts = cache.rows("candidate_blocks", 2048)
    inp.incoming = dict(
        incoming,
        candidates=candidates,
        lengths=counts,
        read_only_cache=dict(
            split_k=cache.read("split_k", 0, "u1", (-1, 64)),
            split_s=cache.read("split_s", 0, "u1", (-1, 4)),
        ),
        combined=[cache.read("combined_k", c, "u1", (-1, 544)) for c in range(8)],
        index_cache_basis=cache.meta.get("index_cache_basis"),
        combined_pages=cache.read("combined_pages", 0, "<u4", (-1,)),
        provenance=cache.reads,
    )


def make_inputs(layer, case):
    if layer == 0 and case == "with_engram":
        return swa.make_inputs(case)
    if layer == 2 and case in ("with_engram", "cross_page_top512"):
        return c2.make_inputs(case)
    name = case.removesuffix("_128k")
    standalone = name.endswith("_standalone")
    source = {3: 2, 24: 20, 25: 20}.get(layer, layer)
    if name.removesuffix("_standalone") != NAMES[layer] or (standalone and layer == source):
        raise ValueError(case)
    if case.endswith("_128k"):
        inp = source_inputs(source, START_128K)
    else:
        inp = {0: swa, 2: c2, 20: c1}[source].make_inputs(NAMES[source])
    if layer == source:
        return inp
    inp.options["layer"] = layer
    if layer == 24:
        inp.index = reindex_sample(inp.index, inp.options["index_seed"] + 4)
    if layer == 25:
        inp.ep_mx = gate.quantize_round_up(inp.tensors["ep"].data)
    if standalone:
        inp.options["rotated_cache_by_layer"] = {str(layer): window(layer, inp.options["index_start"])}
        inp.incoming = dict(cpu_predecessor(inp), cpu_fixture=True)
    else:
        _native_inputs(inp, layer, source)
    return inp


def reference(inputs):
    layer = inputs.options["layer"]
    if layer == 3:
        return layer_math.layer_reference(cpu_inputs(inputs), wse_mhc=True)
    if layer in (2, 14):
        # Match the 80 WSE owner reductions, as in L24. A5 uses the dense Recipes path.
        return layer_math.layer_reference(inputs, wse_mhc=True)
    if layer == 24:
        return layer_math.layer_reference(cpu_inputs(inputs))
    if inputs.options.get("index_start") == START_128K and layer == 20:
        return layer_math.layer_outputs(inputs, c1_full(inputs))
    return layer_math.layer_reference(inputs)


def check_c1_precision(case, views, *, observations=None, provenance=None, exported=None):
    if case == NAMES[20]:
        return c1.check_precision(case, views, observations=observations, provenance=provenance, exported=exported)
    layer = 20 if case == NAMES[20] + "_128k" else 24
    inputs = make_inputs(layer, case)
    if provenance is not None and list(provenance) != list(inputs.incoming.get("provenance", ())):
        raise ValueError("native predecessor provenance differs from the actual layer inputs")
    if layer == 24:
        return layer_math.check_layer_precision(
            case, cpu_inputs(inputs), views, observations=observations, exported=exported, wse_mhc=True
        )
    # L20's short layer_reference derives blocks from the selected row count.
    # Supply the full-scan block records before applying the same output checks.
    expected = reference(inputs)
    if exported is not None and (
        expected.keys() != exported.keys()
        or any(
            value.dtype != exported[name].dtype
            or value.shape != exported[name].shape
            or value.tobytes() != exported[name].tobytes()
            for name, value in expected.items()
        )
    ):
        raise ValueError("native predecessor references differ from the logical layer inputs")
    results = layer_math.measure_layer_outputs(inputs, views, expected)
    if observations is not None:
        observations.update(results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {res}" for name, res in results.items() if not res["passed"]]
    return errors, sum(res["elements"] for res in results.values())
