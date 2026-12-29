# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original tensor extents in a native per-Core SRAM arena."""

QUERY_BYTES = 696640
FIELDS = {
    "qr_input": (0, 10240),
    "qr_scales": (10240, 320),
    "wq": (10560, 655360),
    "sq": (665920, 20480),
    "rotation": (686400, 2048),
    "query": (688448, 8192),
    "hidden": (0, 2048),
    "kv_codes": (2048, 1024),
    "kv_scales": (3072, 32),
    "wkv": (3136, 65536),
    "skv": (68672, 2048),
    "kv_sum": (70720, 16384),
    "kv_rotation": (87104, 2048),
}
KV_BYTES = 89152
KV_WORKSPACE_BYTES = 53248
