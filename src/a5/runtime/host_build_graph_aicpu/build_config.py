# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# The two A5 schedulers build into separate host, AICPU and AICore images.
ARCH_EXCLUSIVE = True
BUILD_BY_DEFAULT = False
FULL = "../../../a2a3/runtime/host_build_graph"
SHARED = "../../../common/host_build_graph"

BUILD_CONFIG = {
    "aicore": {
        "include_dirs": ["runtime", "common", "..", f"{FULL}/runtime", SHARED],
        "source_dirs": [f"{FULL}/aicore"],
    },
    "aicpu": {
        "include_dirs": ["runtime", "common", "..", f"{FULL}/runtime", SHARED],
        "source_dirs": ["aicpu", "runtime", f"{SHARED}/device", f"{SHARED}/shared", f"{SHARED}/full_arena"],
    },
    "host": {
        "include_dirs": ["runtime", "common", "..", f"{FULL}/runtime", SHARED],
        "source_dirs": [f"{FULL}/host", f"{SHARED}/host", f"{SHARED}/shared", f"{SHARED}/full_arena"],
    },
    "orchestration": {
        "include_dirs": ["runtime", "common", "..", f"{FULL}/runtime", SHARED, f"{SHARED}/host/orchestration"],
        "source_dirs": [f"{SHARED}/host/orchestration"],
        "source_files": [f"{SHARED}/shared/assert/assert_support.cpp"],
    },
}
