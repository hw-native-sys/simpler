# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent Draft attention and expert checkpoints."""

import numpy as np

from ...common.golden.attention import window_records
from ...common.golden.cann_hc import RMS_NORM_EPS
from ...common.golden.numerics import bf16


def make_params(layer, seed=8584, *, wo_exponent=120):
    """One layer's dense quantized projections and independently mapped initial window."""
    rng = np.random.default_rng([seed, layer])
    alphabet = np.array([0, 48, 56, 64, 176, 184, 192], dtype="u1")

    def codes(*shape):
        return alphabet[rng.integers(len(alphabet), size=shape, dtype="u1")]

    def scales(*shape, exponent=120):
        return rng.integers(exponent - 1, exponent + 1, shape, dtype="u1")

    def gamma(width):
        return bf16(rng.uniform(0.75, 1.25, width))

    def hc():
        return dict(
            fn=rng.uniform(-0.003, 0.003, (24, 4, 5120)).astype("f4"),
            gamma=gamma(5120),
            scale=np.array([0.8, 1.2, 1], "f4"),
            bias=rng.uniform(-0.25, 0.25, 24).astype("f4"),
        )

    angle = np.outer(np.arange(23), 10000.0 ** (-np.arange(32) / 32))
    rotation = bf16(np.stack([np.cos(angle), np.sin(angle)], axis=-1))
    slots = rng.permutation(256)[:23].astype("<i4")
    initial = np.full((256, 544), 0xA5, "u1")
    kv_gamma = gamma(512)
    initial[slots[:8]] = window_records(
        rng.standard_normal((8, 512), dtype="f4"),
        kv_gamma,
        rotation[:8, :, 0],
        rotation[:8, :, 1],
        norm_eps=RMS_NORM_EPS,
    )
    return dict(
        layer=layer,
        slots=slots,
        initial=initial,
        rotation=rotation,
        kv_gamma=kv_gamma,
        hc=(*hc().values(), codes(1280, 5120), scales(1280, 160, exponent=121)),
        qa_gamma=gamma(1280),
        qkv=dict(
            wq=codes(1024, 1280, 32),
            sq=scales(20, 32768, 2, exponent=122),
            wkv=codes(16, 5120, 32),
            skv=scales(512, 160, exponent=121),
        ),
        sink=rng.uniform(-1, 1, 64).astype("f4"),
        wo=dict(
            wa=codes(8, 32, 4096, 32),
            sa=scales(8, 64, 1024, 2, exponent=121),
            wb=codes(160, 8192, 32),
            sb=scales(128, 5120, 2, exponent=wo_exponent),
        ),
        ffn=hc(),
    )


def dspark_weights(seed, slot, rank, part, width, k, *, shared_seed):
    """The synthetic checkpoint has smaller MX scales for the FP8 shared expert."""
    from ...common.golden.experts import weights  # noqa: PLC0415

    codes, scales = weights(shared_seed if slot == 3 else seed, slot, rank, part, width, k)
    return codes, scales - np.uint8(6 if slot == 3 else 4)
