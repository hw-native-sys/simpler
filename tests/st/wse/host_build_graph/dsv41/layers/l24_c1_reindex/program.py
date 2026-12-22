# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One C1 projection, candidate rescore and paged attention layer."""

from pathlib import Path

from ...common.candidate_pool import borrow_candidates
from ...common.indexer_qw import require_index_cache_basis
from ..l0_swa.program import build_backbone, create_binding
from ..l20_c1_full.program import indexed_children, run_indexed
from ..l25_c1_reuse.kernels.orchestration.deploy import accept
from ..retirement import deployment
from .kernels.orchestration.deploy import prepare

MIB = 1024 * 1024
__all__ = ["build", "deploy", "resident_outputs"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False):
    root = Path(build_dir)
    programs = build_backbone(
        platform,
        build_dir=root / "output_ffn",
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        flash_norm=True,
        recipes_dispatch=True,
        recipes_bf16=True,
        compensated_projection=True,
    )
    programs["children"] = indexed_children(programs, root)
    return programs


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    stage_placements=None,
    pto_isa_root=None,
    stage_offsets=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    incoming = inputs["incoming"]
    require_index_cache_basis(incoming.get("index_cache_basis"), inputs["options"])
    resident_fields = ("pool_binding", "index_cache", "cand_pool", "page_bindings")
    global_offset = accept(worker, incoming, global_offset, resident_fields)
    binding = create_binding(
        worker,
        stage_placements=stage_placements,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
        stage_offsets=stage_offsets,
    )
    binding.resident_inputs = incoming
    binding.layer_contract = dict(
        dsv41_layer=inputs["options"]["layer"],
        predecessor_outputs=inputs.get("incoming", {}).get("provenance", []),
        task_traffic_peer_bytes=True,
        max_steps=inputs["options"].get("step_budget", 2_000_000_000),
    )
    with borrow_candidates(binding, incoming, inputs["options"]), deployment(binding):
        run_indexed(binding, inputs, Path(__file__).parent / "kernels/orchestration/orchestration.cpp", prepare)
        return binding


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
