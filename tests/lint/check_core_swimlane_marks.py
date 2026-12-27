# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the scalar MARK numbers in the kernel guide without a compiler or SDK."""

import re
from pathlib import Path

GUIDE = Path("docs/aicore-kernel-programming.md")
HEADER = Path("src/a5/platform/include/common/core_swimlane_profiling.h")


def main() -> None:
    header = HEADER.read_text(encoding="utf-8")

    def mark(name: str) -> int:
        match = re.search(rf"\bTASK_MARK_{name}\s*=\s*(0[xX][\da-fA-F]+|\d+)\s*;", header)
        if not match:
            raise SystemExit(f"{HEADER}: cannot read TASK_MARK_{name}")
        return int(match[1], 0)

    start = mark("BASE")
    end = start + mark("MASK")
    padding = mark("TAIL")
    # Ignore Markdown emphasis, line wrapping and the choice of range separator.
    guide = GUIDE.read_text(encoding="utf-8")
    reserved = re.search(r"mark_stamp<PIPE_S>([^.]*?)\bpadding\b", guide)
    if not reserved or [int(n) for n in re.findall(r"\d+", reserved[1])] != [start, end, padding]:
        raise SystemExit(f"{GUIDE}: expected scalar MARKs {start}-{end} for task boundaries and {padding} for padding")


if __name__ == "__main__":
    main()
