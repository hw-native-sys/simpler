# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read the checked-in integer ABI offsets without depending on C++ whitespace."""

import re
from pathlib import Path


def read_layout(path):
    entries = re.findall(r"\b([A-Za-z_]\w*)\s*=\s*(\d+)\s*(?=[,;])", Path(path).read_text())
    if not entries:
        raise ValueError(f"No literal ABI offsets in {path}")
    return {name: int(value) for name, value in entries}
