# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native device sources for compositions of the independent Q and Weights operators."""

from dataclasses import dataclass
from pathlib import Path

from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange_program
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k_program
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q_program
from tests.st.wse.host_build_graph.dsv41.operators.weights import program as weights_program


@dataclass
class Program:
    q: object
    weights: object
    k: object
    exchange: object


def add_qw(
    platform="wsesim",
    *,
    with_k=False,
    build_dir,
    pto_isa_root=None,
    k_postprocess="single_pe_sram",
    fused_q=False,
    fused_k=False,
):
    build_dir = Path(build_dir)
    return Program(
        q_program.build(platform, build_dir=build_dir / "q", pto_isa_root=pto_isa_root, fused_q=fused_q),
        weights_program.build(platform, build_dir=build_dir / "weights", pto_isa_root=pto_isa_root),
        k_program.build(
            platform,
            build_dir=build_dir / "k",
            pto_isa_root=pto_isa_root,
            k_postprocess=k_postprocess,
            fused_k=fused_k,
        )
        if with_k
        else None,
        exchange_program.build(platform, build_dir=build_dir / "exchange", pto_isa_root=pto_isa_root),
    )
