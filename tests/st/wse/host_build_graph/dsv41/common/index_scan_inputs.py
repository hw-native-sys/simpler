# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical fixture contract shared by the C1 and C2 scans."""

import numpy as np

from .topology import LI_GROUPS, ROWS

SELECTION = 513
CAND_POOL = 2049


def bind_scan_query(endpoint, rows):
    """Validate the complete local view and return the kernel byte stride."""
    if rows not in (1, 8) or endpoint.nbytes != rows * 2176:
        raise ValueError("scan Q requires one local record or an eight-token array of 2176-byte records")
    return 2176 if rows == 8 else 0


def scan_page_slice(start, ratio, token, stripe):
    """Mirror index_scan_tile::run, with eight positions per block and 16 blocks per page."""
    blocks = ((start + token + 1) // ratio + 7) // 8
    stripes = len(LI_GROUPS[token])
    first = blocks * stripe // stripes
    end = blocks * (stripe + 1) // stripes
    return slice(first // 16, (end + 15) // 16) if first < end else slice(0, 0)


def scan_context(inputs):
    query = np.asarray(inputs["query_codes"])
    weight = np.asarray(inputs["scan_weights"])
    if query.shape != (8, 32, 68) or query.dtype != np.uint8:
        raise ValueError("query_codes requires uint8 [8,32,68]: 64 code bytes then four scales")
    if weight.shape != (8, 32) or weight.dtype != np.dtype("<f4"):
        raise ValueError("scan_weights requires scaled FP32 [8,32]")
    return dict(query=query.reshape(8, 2176), weight=weight)


def query_groups(columns):
    """Select each query's leading columns in column-major stripe order."""
    if columns not in (2, 3):
        raise ValueError("expected two FA columns or three scan columns")
    return tuple(group[: columns * ROWS] for group in LI_GROUPS)


def bind_id_rows(name, spec, ids, columns):
    """Place Host rows in the same receiver layout as the resident producer."""
    groups = query_groups(columns)
    rows = tuple(ids)
    if len(rows) != len(groups):
        raise ValueError(f"{name} requires one row per query")
    shards = {}
    for receivers, values in zip(groups, rows):
        values = np.asarray(values, "<i4")
        if values.ndim != 1 or len(values) >= spec or np.any(values < 0) or len(np.unique(values)) != len(values):
            raise ValueError(f"invalid {name} row")
        header = np.full((1, spec), -1, "<i4")
        header[0, 0] = len(values)
        header[0, 1 : 1 + len(values)] = values
        for owner in receivers:
            shards[owner] = header
    return shards
