# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import hashlib
import json
from pathlib import Path

import numpy as np


def _array(root, meta, name):
    file = root / (name + ".npy")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["hashes"][file.name]:
        raise ValueError("changed " + name)
    return np.load(file, allow_pickle=False)


def read_inputs(path):
    root = Path(path)
    meta = json.loads((root / "sample.json").read_text())
    return dict(
        table=_array(root, meta, "cmp_block_table").ravel().astype("<u4"),
        pool=_array(root, meta, "cmp_kv").reshape(-1, 320),
        visible=_array(root, meta, "ori_sparse_indices").reshape(8, 128),
        sink=_array(root, meta, "sinks").reshape(64),
    )
