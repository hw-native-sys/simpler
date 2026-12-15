# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build and original l20_c1_full public layer deployment."""

from pathlib import Path

from ...common.indexer_build import add_qw
from ...common.sparse_attn import fetch as attention
from ...operators.c1_compressor import program as compressor
from ...operators.c1_retrieval import program as retrieve
from ..l0_swa.program import build as base_build
from .kernels.orchestration.deploy import deploy

__all__ = ["build", "deploy", "resident_outputs"]


def build(
    platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False, k_postprocess="single_pe_sram"
):
    root = Path(build_dir)
    programs = base_build(
        platform,
        build_dir=root / "output_ffn",
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        recipes_bf16=True,
        wq_b_compensated=True,
        compensated_projection=True,
    )
    programs["index_project"] = add_qw(
        platform, build_dir=root / "index_project", pto_isa_root=pto_isa_root, with_k=True, k_postprocess=k_postprocess
    )
    programs["compressor"] = compressor.build(platform, build_dir=root / "compressor", pto_isa_root=pto_isa_root)
    programs["retrieve"] = retrieve.build_program(root / "retrieve", pto_isa_root=pto_isa_root)
    programs["indexed_attention"] = attention.build_program(root / "indexed_attention", pto_isa_root=pto_isa_root)
    return programs


def resident_outputs(binding):
    """Expose the same live L20 cache and candidate records without Host round trips."""
    main, index = binding.outputs["main_cache"], binding.outputs["index_cache"]
    pool = main["pool"]
    pool_end = pool["global_offset"] + pool["nbytes"]
    high_watermark = (max(binding.next_global_offset, pool_end) + 63) // 64 * 64
    return dict(
        pool=main["pool"],
        table=main["table"],
        pool_binding=main["pool"]["home_tensors"],
        pool_slots=main["pool"]["shape"][0],
        combined_sources=tuple(index["combined_k"]["endpoints"][r] for r in range(8)),
        combined_pages=index["combined_table"],
        index_cache_basis=binding.layer_contract["index_cache_basis"],
        cand_pool=binding.outputs["cand_pool"],
        completion=binding.completion,
        global_high_watermark=high_watermark,
        provenance=binding.outputs["provenance"],
    )
