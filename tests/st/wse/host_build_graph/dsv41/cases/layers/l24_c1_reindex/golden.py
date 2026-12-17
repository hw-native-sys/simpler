# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    check_layer_precision,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import private_window_and_cache


def make_inputs(case, *, incoming=None):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 24
    cache_layer = 20
    if incoming is None:
        _, cache, incoming = private_window_and_cache(inp, layer=24, cache_layer=cache_layer)
        candidates, counts = cache.rows("candidate_blocks", 2048)
        incoming.update(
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
        cache_layer = cache.layer
    else:
        inp.options["rotated_cache_by_layer"] = {"24": str(generated("window-24"))}

    # L24 has its own resident Q projection, W projection and rotation panels.
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands, qweights  # noqa: PLC0415

    seed = inp.options["index_seed"] + 24 - cache_layer
    inp.index = dict(inp.index, operands=operands(seed), qweights=[qweights(seed, h) for h in range(32)])
    inp.incoming = incoming
    return inp


def check_precision(case, views, *, observations=None, provenance=None, exported=None):
    inputs = make_inputs(case)
    if provenance is not None and list(provenance) != list(inputs.incoming.get("provenance", ())):
        raise ValueError("native predecessor provenance differs from the actual layer inputs")
    return check_layer_precision(case, inputs, views, observations=observations, exported=exported, wse_mhc=True)


__all__ = ["make_inputs", "reference", "check_precision"]
