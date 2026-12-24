# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build one indexed kernel set for the resident C1 layers."""

from pathlib import Path

from ...layers.l20_c1_full import program as l20
from ...layers.l25_c1_reuse import program as l25
from ...operators.wo_projection import program as projection
from .kernels.orchestration.deploy import deploy

__all__ = ["build", "deploy"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    root = Path(build_dir)
    options = dict(platform=platform, pto_isa_root=pto_isa_root, publish_layer_output=True)
    full = l20.build(build_dir=root / "l20", k_postprocess=k_postprocess, **options)
    reuse = l25.build(build_dir=root / "l25", **options)
    wo = projection.build_core(platform, build_dir=root / "wo_projection", pto_isa_root=pto_isa_root)
    return {20: full, 24: reuse, 25: dict(reuse, wo=wo)}
