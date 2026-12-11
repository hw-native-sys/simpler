# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Caller-selected input cache for original HC_FFN reference generators."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np

_INPUT_ROOT = ContextVar("hc_ffn_input_root")


def input_root():
    return _INPUT_ROOT.get()


@contextmanager
def input_cache(path):
    path = Path(path).resolve()
    checkout = Path(__file__).resolve().parents[7]
    if path == checkout or checkout in path.parents:
        raise ValueError("HC_FFN fixture data must be outside the checkout")
    token = _INPUT_ROOT.set(path)
    try:
        yield path
    finally:
        _INPUT_ROOT.reset(token)


def hc_ffn_weights(root):
    root = Path(root)
    pre = root / "ffn-hc-950"
    return dict(ffn_fn=np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
                ffn_scale=np.fromfile(pre / "scales.bin", "<f4"), ffn_bias=np.fromfile(pre / "base.bin", "<f4"),
                ffn_gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"))
