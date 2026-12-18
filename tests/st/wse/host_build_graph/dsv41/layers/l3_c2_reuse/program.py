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

from ...common.sparse_attn import fetch
from ..l0_swa.program import build_backbone
from .kernels.orchestration.deploy import deploy

__all__ = ["build", "deploy"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False):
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
    programs["reuse"] = fetch.build_program(root / "reuse", pto_isa_root=pto_isa_root, gather=True, c2_reuse_mla=True)
    return programs
