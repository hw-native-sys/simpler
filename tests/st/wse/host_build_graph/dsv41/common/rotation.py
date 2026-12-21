# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Encode the BF16 RoPE coefficients used by DSv4.1 in the FP32 device ABI."""

from dataclasses import dataclass, field

import numpy as np
from simpler.wse import SramBinding, SramOperand

from .deployment import FrameInputs
from .fixed_global_regions import Image
from .host_binding import bf16_bytes


def bf16_rotation(angles):
    bits = np.frombuffer(bf16_bytes(angles), dtype="<u2").astype("<u4")
    return (bits << 16).view("<f4").reshape(angles.shape)


@dataclass(frozen=True)
class RotationReplica:
    """Keep immutable coefficient bytes tied to the exact registered view."""

    batch: SramBinding
    view: SramOperand
    coefficients: bytes
    _live: bool = field(default=False, init=False, compare=False)
    _image: Image = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        inputs = FrameInputs(self.batch)
        inputs.write(self.view, self.coefficients)
        object.__setattr__(self, "_image", inputs.retain(self.batch))

    def retain_initialized(self, cleanup):
        """Called only after the producer's initialization context exits successfully."""
        self._image.retain(self.batch.worker, cleanup)
        cleanup.callback(object.__setattr__, self, "_live", False)
        object.__setattr__(self, "_live", True)

    def source(self, batch, coefficients):
        if self.coefficients != coefficients:
            raise ValueError("stale rotation replica")
        if self.batch.worker is not batch.worker:
            raise ValueError("rotation replica belongs to another Worker")
        self._image.require(batch.worker, 0)
        if self.batch is batch:
            return self.view
        if not self._live:
            raise ValueError("rotation replica has no live initialized producer")
        return self.view.tensor
