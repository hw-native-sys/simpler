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


def sample(cfg):
    d = Path(cfg["swa_sample"])
    m = json.loads((d / "sample.json").read_text())

    def load(n):
        p = d / (n + ".npy")
        if hashlib.sha256(p.read_bytes()).hexdigest() != m["hashes"][p.name]:
            raise ValueError("changed " + n)
        return np.load(p, allow_pickle=False)

    slots = load("ori_sparse_indices").reshape(8, 128)
    table = load("ori_block_table").ravel()
    if not np.array_equal((slots >= 0).sum(1), load("ori_topk_length").ravel()):
        raise ValueError("visible window count")
    physical = slots.copy()
    mask = slots >= 0
    physical[mask] = 128 * table[slots[mask] // 128] + slots[mask] % 128
    return load("q").reshape(8, 64, 512), load("ori_kv").reshape(-1, 544), physical, load("sinks")


def chained_slots(cfg):
    # Use the page table and visibility paired with the incoming window-cache state.
    source = Path(cfg["swa_window_source"])
    _, _, slots, _ = sample(dict(swa_sample=source))
    write_slots = np.fromfile(Path(cfg["cache_capture"]) / "slots.bin", "<u4")
    for token, row in enumerate(slots):
        visible = row[row >= 0]
        if not np.array_equal(visible[-(token + 1) :], write_slots[: token + 1]):
            raise ValueError("SWA visibility and D94 physical write slots disagree")
    return slots
