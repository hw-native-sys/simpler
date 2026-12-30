# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose native public producers and the original ordered latest-row consumer."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read


def _read(worker, address, nbytes):
    host = worker.create_buffer(nbytes)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _read_binding(worker, name, binding):
    if name in ("selected_positions", "scan_scores"):
        dtype = "bf16" if name == "scan_scores" else "<i4"
        return {owner: read(worker, endpoint, dtype, (-1,)) for owner, endpoint in binding.items()}
    if isinstance(binding.get("endpoints"), tuple):
        return np.stack(
            [read(worker, endpoint, binding["dtype"], binding["shape"]) for endpoint in binding["endpoints"]]
        )
    values = [
        np.frombuffer(_read(worker, binding["addresses"][owner], binding["nbytes"]), "u1").reshape(binding["shape"])
        for owner in binding["owners"]
    ]
    return np.stack(values)
