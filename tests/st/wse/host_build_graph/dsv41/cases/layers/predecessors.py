# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
from pathlib import Path

import numpy as np

from ..common.native_predecessor import NativeProducer
from .context_inputs import START_128K, window

EXTERNAL = 2**32 - 1
NAMES = {
    0: "l0_swa",
    2: "l2_c2_full",
    3: "l3_c2_reuse",
    20: "l20_c1_full",
    24: "l24_c1_reindex",
    25: "l25_c1_reuse",
}


class Producer(NativeProducer):
    def __init__(self, base, layer):
        root = Path(base) / "layers" / NAMES[layer] / "run"
        for candidate in (root, root / NAMES[layer]):
            if (candidate / "native-layer.json").is_file():
                super().__init__(candidate, layer)
                return
        raise ValueError(f"native predecessor manifest is required: {root}")


def private_window_and_cache(inp, layer, cache_layer):
    opts = inp.options
    opts["rotated_cache_by_layer"] = {str(layer): window(layer, opts["index_start"])}
    selected = os.environ.get("DSV41_RUN_ROOT")
    if not selected:
        raise ValueError("DSV41_RUN_ROOT must identify completed, verified predecessor runs")
    base = Path(selected).resolve(strict=True)
    cache = Producer(base, cache_layer)
    require_source(inp, cache)
    pool = cache.read("compressed_pool", EXTERNAL, "u1", (-1, 320))
    table = cache.read("compressed_pages", 0, "<u4", (-1,))
    if not np.array_equal(table, inp.attention["table"]):
        raise ValueError("predecessor and consumer compressed page mappings differ")
    incoming = dict(pool=pool, table=table)
    return base, cache, incoming


def bind_selection(inp, base, cache, incoming, id_layer):
    ids = cache if id_layer == cache.layer else Producer(base, id_layer)
    require_source(inp, ids)
    if ids is not cache:
        provenance = ids.meta.get("predecessor_outputs", [])
        if not any(v["tensor"] == "compressed_pool" and v["execution_sha256"] == cache.digest for v in provenance):
            raise ValueError("selection and cache belong to different L20 executions")
    positions, counts = ids.rows("selected_positions", 512)
    incoming["ids"] = [row[:n] for row, n in zip(positions, counts)]
    if ids is not cache:
        cache.reads.extend(ids.reads)
    incoming["provenance"] = cache.reads
    inp.incoming = incoming


def require_source(inp, producer):
    suffix = "_128k" if inp.options["index_start"] == START_128K else ""
    if producer.case != NAMES[producer.layer] + suffix:
        raise ValueError("native predecessor requires the matching strict context and source case")
