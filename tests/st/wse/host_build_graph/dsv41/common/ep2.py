# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-layer peer and per-rank workspace for one grouped EP2 invocation."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ep2Config:
    peer: int
    layer: int
    workspace: dict = field(repr=False, compare=False)

    def __post_init__(self):
        if type(self.peer) is not int or not 0 <= self.peer < 2**32:
            raise ValueError("expected a physical EP2 peer device")
        if type(self.layer) is not int or self.layer not in range(40):
            raise ValueError("expected EP2 backbone layer 0..39")
