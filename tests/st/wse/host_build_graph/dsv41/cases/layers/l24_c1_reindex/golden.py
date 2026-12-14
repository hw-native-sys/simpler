# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import layer_reference as reference
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import check, measure
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import private_window_and_cache


def make_inputs(case):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 24
    base, cache, incoming = private_window_and_cache(inp, layer=24, cache_layer=20)
    # The historical L24 resident panel hashes match index_seed+4
    # (Q projection, W projection and rotation), distinct from L20.
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands, qweights  # noqa: PLC0415

    seed = inp.options["index_seed"] + 24 - cache.layer
    inp.index = dict(inp.index, operands=operands(seed), qweights=[qweights(seed, h) for h in range(32)])
    candidates, counts = cache.rows("candidate_blocks", 2048)
    # Each of the eight K owners holds the signed combined cache.
    incoming.update(
        candidates=candidates,
        lengths=counts,
        combined=[cache.read("combined_k", c, "u1", (-1, 544)) for c in range(8)],
        combined_pages=cache.read("combined_pages", 0, "<u4", (-1,)),
    )
    incoming["provenance"] = cache.reads
    inp.incoming = incoming
    return inp


__all__ = ["make_inputs", "reference", "check", "measure"]
