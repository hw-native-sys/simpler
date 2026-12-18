# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Session-local overlap admission for explicitly placed fixed-GM regions.

This module does not allocate or search for free storage. Callers choose offsets
and retain every admitted region until the owning Worker is discarded.
"""

import threading
import weakref

_lock = threading.Lock()
_claims = weakref.WeakKeyDictionary()


def claim(worker, writes, *, live=()):
    """Reject conflicting writes before any initialization or device launch.

    Regions are (name, absolute start, byte extent). Existing read-only regions
    may alias each other; new writes must avoid all retained and live regions.
    Addresses are scoped to this Worker session, never compared across Workers.
    """
    writes, live = tuple(writes), tuple(live)
    for name, first, size in writes + live:
        if not name or first < 0 or size <= 0 or first > (1 << 64) - size:
            raise ValueError("fixed GM region needs a bounded positive extent")

    def overlap(left, right):
        return max(left[1], right[1]) < min(left[1] + left[2], right[1] + right[2])

    with _lock:
        retained = tuple(_claims.get(worker, ()))
        for index, region in enumerate(writes):
            for other in retained + live + writes[:index]:
                if overlap(region, other):
                    raise ValueError(
                        f"fixed GM {region[0]} overlaps retained {other[0]}; "
                        "select a disjoint caller-owned offset, such as the previous binding's next_global_offset"
                    )
        _claims[worker] = retained + live + writes
    return writes


def native_span(tensor):
    """Return a validated fixed-window Tensor's actual strided byte interval."""
    from simpler.buffer import BackendKind  # noqa: PLC0415
    from simpler.task_interface import get_element_size  # noqa: PLC0415

    if tensor.buffer.backend_kind != BackendKind.VMM_WINDOW or len(tensor.buffer.body) != 8:
        raise ValueError("fixed memory input needs a native VMM window descriptor")
    extent = int(get_element_size(tensor.dtype)) * (
        1 + sum((size - 1) * stride for size, stride in zip(tensor.shapes, tensor.strides, strict=True))
    )
    return int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset, extent
