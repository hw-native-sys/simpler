# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the LI root from the same Core implementations as the standalone operators."""

from pathlib import Path

from tests.st.wse.host_build_graph.dsv41.common import indexer_exchange, indexer_runtime
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm
from tests.st.wse.host_build_graph.dsv41.operators.weights import program as weights


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram", with_qa=False):
    root = Path(build_dir)
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    cores = dict(
        q=q.build_core(build_dir=root / "q", **options),
        exchange=indexer_exchange.build_core(build_dir=root / "exchange", **options),
        weights=weights.build_core(build_dir=root / "weights", **options),
        k=k.children(build_dir=root / "k", k_postprocess=k_postprocess, **options)[0][1],
    )
    if with_qa:
        cores["qa"] = qa_norm.build_core(build_dir=root / "qa", **options)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return indexer_runtime.Program(platform, root, source, cores)
