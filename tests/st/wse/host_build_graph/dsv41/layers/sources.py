# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


ENGRAM_LAYERS = (1, 14)


def layer_sources(layer):
    """Return layer family, compressed cache source and selection source."""
    if not 0 <= layer < 40:
        raise ValueError("backbone layer must be in [0, 40)")
    if layer < 2:
        return "swa", None, None
    if layer < 20:
        source = 2 + 6 * ((layer - 2) // 6)
        return ("c2_full" if source == layer else "c2_reuse"), source, source
    source = 20 + 4 * ((layer - 20) // 4)
    family = "c1_full" if layer == 20 else "c1_reindex" if layer == source else "c1_reuse"
    return family, 20, source
