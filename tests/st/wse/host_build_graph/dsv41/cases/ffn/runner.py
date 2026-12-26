# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole source cases only; imports and collection never initialize a Worker."""

import struct

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import ENDPOINT_BYTES
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.deploy import DOWN_GROUPS


def collect(worker, binding):
    fields, cap = program.output_bindings(worker, binding), binding["capacity"]
    views = {}
    for slot, producers in enumerate(EXPERT_UP):
        for suffix, width in (("q", 2304), ("s", 72)):
            name = f"slot{slot}_expert_full_{suffix}"
            views[name] = {
                rank: read(worker, endpoint, "u1", (cap, width))
                for rank, endpoint in zip(producers[:20], fields[name], strict=True)
            }
        root = DOWN_GROUPS[slot][0]
        views[f"slot{slot}_result"] = {root: read(worker, fields[f"slot{slot}_result"][0], "bf16", (cap, 5120))}
    return views


def _check_publication(worker, binding, arenas):
    plans = binding["plans"]
    for slot, consumers in enumerate(DOWN_GROUPS):
        root_device = arenas[consumers[0]].device_id
        table_endpoint = plans[consumers[0]].endpoint(f"{slot}_published")
        table = read(worker, table_endpoint, "u1", (table_endpoint.nbytes,)).tobytes()
        for source, rank in enumerate(consumers):
            sram, published, extent, device, core, direct, reserved = struct.unpack_from(
                "<QQQIIII", table, source * ENDPOINT_BYTES
            )
            endpoint = plans[rank].endpoint(f"{slot}_local")
            assert (sram, published, extent, device, core, direct, reserved) == (
                endpoint.address.base,
                0,
                endpoint.nbytes,
                endpoint.device_id,
                endpoint.core,
                1,
                0,
            ), (slot, source, device, root_device, published)
