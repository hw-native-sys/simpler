# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind one local selection header per FA receiver."""

from .....common.index_scan_inputs import SELECTION, bind_id_rows
from .....common.sparse_attn.fetch import fetch_attention


def deploy(worker, inputs, *, device_ids=(0, 1, 2, 3), workspace_offset=0, global_offset=0):
    selection = inputs.get("selection_fa")
    if selection is None:
        selection = bind_id_rows("selection_fa", SELECTION, inputs["ids"], 2)
    return fetch_attention(
        worker,
        inputs,
        selection,
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        global_offset=global_offset,
    )


bind_resident = deploy
