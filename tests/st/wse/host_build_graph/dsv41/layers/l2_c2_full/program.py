# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native source layer compilation, with one public copy of each operator."""

from pathlib import Path

from ...common.indexer_build import add_qw
from ...operators.c2_compressor import program as compressor
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from ..l0_swa.program import build_backbone
from .kernels.orchestration.deploy import deploy, resident_outputs

__all__ = ["build", "deploy", "resident_outputs"]


def build(
    platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False, k_postprocess="single_pe_sram"
):
    root = Path(build_dir)
    programs = build_backbone(
        platform,
        build_dir=root,
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        recipes_bf16=True,
        compensated_projection=False,
        flash_norm=True,
    )
    programs["compressor"] = compressor.build(
        platform, flash_norm=True, build_dir=root / "compressor", pto_isa_root=pto_isa_root
    )
    programs["index_project"] = add_qw(
        platform,
        build_dir=root / "index_project",
        pto_isa_root=pto_isa_root,
        with_k=True,
        k_postprocess=k_postprocess,
        fused_q=True,
        fused_k=True,
    )
    programs["retrieval"] = retrieval.build_program(root / "retrieval", pto_isa_root=pto_isa_root)
    programs["attention"] = attention.build_program(root / "attention", pto_isa_root=pto_isa_root)
    return programs
