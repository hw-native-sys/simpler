# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared page-table initialization for native Host input images."""

import numpy as np


def bind_page_table(receivers, arg, table):
    """Bind source U32 page words into receiver images at the supplied byte offset."""
    values = np.ascontiguousarray(np.asarray(table, "<u4").ravel())
    payload = values.tobytes()
    for image in receivers:
        if arg < 0 or arg + len(payload) > len(image):
            raise ValueError("page table exceeds the receiver input image")
        image[arg : arg + len(payload)] = payload
    return len(values)
