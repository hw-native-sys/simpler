# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original tensor extents in a native per-Core SRAM arena."""

FIELDS = {
    "qr_input": (0, 10240),
    "qr_scales": (10240, 320),
    "wq": (10560, 655360),
    "sq": (665920, 20480),
    "rotation": (686400, 2048),
    "query": (688448, 8192),
    "hidden": (696640, 2048),
    "kv_codes": (698688, 1024),
    "kv_scales": (699712, 32),
    "wkv": (699776, 65536),
    "skv": (765312, 2048),
    "kv_sum": (767360, 16384),
    "kv_rotation": (783744, 2048),
}
ARENA_BYTES = 785792
