# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-layer DSpark history and non-causal query layout."""

from typing import NamedTuple

import numpy as np

ROWS, QUERIES = 8, 7


def valid_length(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= ROWS:
        raise ValueError("expected 1 to 8 valid rows")
    return int(n)


class Layout(NamedTuple):
    history: np.ndarray
    query: np.ndarray
    visible: np.ndarray


def layout(n):
    """Logical positions before translating through this layer's private slot map."""
    n = valid_length(n)
    start = ROWS + n
    history = np.full(ROWS, -1, np.int32)
    query = np.full(ROWS, -1, np.int32)
    history[:n] = np.arange(ROWS, start)
    query[:QUERIES] = np.arange(start, start + QUERIES)
    visible = np.full((ROWS, 256), -1, np.int32)
    visible[:QUERIES, : start + QUERIES] = np.arange(start + QUERIES)
    for array in (history, query, visible):
        array.flags.writeable = False
    return Layout(history, query, visible)
