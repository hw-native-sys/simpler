# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build and original l24_c1_reindex public layer deployment."""

from pathlib import Path

from ...common.indexer_build import add_qw
from ...common.sparse_attn import fetch
from ...operators.retrieval import program as retrieve
from ..l0_swa.program import build_backbone
from .kernels.orchestration.deploy import deploy

__all__ = ["build", "deploy", "resident_outputs"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False):
    root = Path(build_dir)
    programs = build_backbone(
        platform,
        build_dir=root / "output_ffn",
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        recipes_bf16=True,
        compensated_projection=True,
    )
    programs["index_project"] = add_qw(
        platform, build_dir=root / "index_project", pto_isa_root=pto_isa_root, with_k=False
    )
    programs["reindex"] = retrieve.build_program(root / "reindex", pto_isa_root=pto_isa_root)
    programs["indexed_attention"] = fetch.build_program(root / "indexed_attention", pto_isa_root=pto_isa_root)
    return programs


def resident_outputs(binding):
    """Retain the live predecessor pool and reserve all GM used by this layer."""
    incoming = binding.resident_inputs
    if "pool_binding" not in incoming:
        raise ValueError("resident outputs require live predecessor cache bindings")
    pool = incoming["pool"]
    pool_end = pool["global_offset"] + pool["nbytes"]
    high_watermark = (max(binding.next_global_offset, incoming["global_high_watermark"], pool_end) + 63) // 64 * 64
    return dict(
        pool=pool,
        pool_binding=incoming["pool_binding"],
        pool_slots=incoming["pool_slots"],
        table=incoming["table"],
        selection_fa=binding.outputs["selection_fa"],
        completion=binding.completion,
        global_high_watermark=high_watermark,
        provenance=binding.outputs["provenance"],
        **{key: incoming[key] for key in ("page_bindings", "page_count") if key in incoming},
    )
