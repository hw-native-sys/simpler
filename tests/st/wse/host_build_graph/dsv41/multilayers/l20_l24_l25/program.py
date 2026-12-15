# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the three original public layer programs for one resident image."""

from pathlib import Path

from ...layers.l20_c1_full import program as l20
from ...layers.l24_c1_reindex import program as l24
from ...layers.l25_c1_reuse import program as l25
from .kernels.orchestration.deploy import deploy

__all__ = ["build", "deploy"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    root = Path(build_dir)
    return {
        layer: module.build(
            platform,
            build_dir=root / f"l{layer}",
            pto_isa_root=pto_isa_root,
            publish_layer_output=True,
            **({"k_postprocess": k_postprocess} if layer == 20 else {}),
        )
        for layer, module in ((20, l20), (24, l24), (25, l25))
    }
