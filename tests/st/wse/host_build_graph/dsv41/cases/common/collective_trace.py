# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Count tagged DMA submissions by source, payload size and physical domain."""

import json
from collections import Counter


def transfers(work, capture="capture", *, cross_device=None):
    remote = Counter()
    result = Counter()
    for path in (work / capture).rglob("chip_swimlane_records.json"):
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        for row in json.loads(path.read_text()).get("dma_records", []):
            if row["phase"] == "submit" and "tag_id" in row:
                assert row["core_id"] == row["src_core"]
                assert row["src_device_id"] == device
                if device != row["dst_device_id"]:
                    remote[row["tag_id"]] += 1
                result[row["tag_id"], row["row_bytes"]] += 1
    assert remote == Counter(cross_device)
    return result
