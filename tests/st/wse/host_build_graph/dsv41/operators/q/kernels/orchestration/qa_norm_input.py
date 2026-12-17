# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the QR producer's logical shards and lower them to Q_b gathers."""

from simpler.task_interface import TaskHandle
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint


def validate_source(memories, source, query_count, *, members, device_ids=(0, 1, 2, 3)):  # noqa: PLR0912
    if not isinstance(source, dict):
        raise ValueError("Q requires an explicit QR source")
    shape = source.get("shape")
    if (
        type(query_count) is not int
        or not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or type(shape[0]) is not int
        or not 1 <= query_count <= shape[0] <= 8
        or shape[1] != 1280
        or source.get("scale_shape") != [shape[0], 40]
    ):
        raise ValueError("QR source requires codes [Q,1280] and scales [Q,40]")
    ready = source.get("ready_after_task")
    if not (isinstance(ready, (TaskHandle, RunHandle)) or type(ready) is int and ready >= 0):
        raise ValueError("QR producer needs a real completion or a declared stage with launch dependencies")
    if isinstance(ready, RunHandle):
        ready.wait()
    devices = tuple(device_ids)
    members = set(members)
    shards = {}
    owners = {}
    for shard in source.get("shards", []):
        owner, row, column = (shard.get(key) for key in ("owner", "row", "column"))
        if (
            type(owner) is not int
            or owner not in members
            or type(row) is not int
            or not 0 <= row < shape[0]
            or type(column) is not int
            or column not in range(0, 1280, 128)
            or (row, column) in shards
        ):
            raise ValueError("invalid QR source shard")
        normalized = dict(shard)
        for key, size in (("payload", 128), ("scale", 4)):
            endpoint = shard.get(key)
            if (
                not isinstance(endpoint, Endpoint)
                or endpoint.nbytes != size
                or endpoint.device_id != devices[endpoint.child]
            ):
                raise ValueError("QR shard requires an exact actual bounded SRAM Endpoint: " + key)
            window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
            offset = endpoint.address.base - window.base
            declared = shard.get(key + "_offset", offset)
            if (
                type(declared) is not int
                or declared != offset
                or not 0 <= offset <= (1 << 32) - size
                or offset > window.nbytes
                or size > window.nbytes - offset
            ):
                raise ValueError("QR source shard exceeds its SRAM region or offset basis")
            location = (endpoint.child, endpoint.core, endpoint.device_id)
            if owner in owners and owners[owner] != location:
                raise ValueError("one logical QR owner names inconsistent physical SRAM owners")
            owners[owner] = location
            normalized[key + "_offset"] = offset
        shards[row, column] = normalized
    allocations = source.get("allocations")
    if allocations is None:
        allocations = [(shard["owner"], shard[key]) for shard in shards.values() for key in ("payload", "scale")]
    normalized_allocations = []
    for owner, endpoint in allocations:
        if owner not in members or not isinstance(endpoint, Endpoint) or endpoint.device_id != devices[endpoint.child]:
            raise ValueError("invalid QR producer allocation")
        window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError("QR allocation exceeds actual SRAM")
        normalized_allocations.append((owner, endpoint))
    for shard in shards.values():
        for key in ("payload", "scale"):
            endpoint = shard[key]
            containing = [
                allocation
                for owner, allocation in normalized_allocations
                if owner == shard["owner"]
                and (allocation.child, allocation.core, allocation.device_id)
                == (endpoint.child, endpoint.core, endpoint.device_id)
                and allocation.address.base <= endpoint.address.base
                and endpoint.nbytes <= allocation.nbytes - (endpoint.address.base - allocation.address.base)
            ]
            if len(containing) != 1:
                raise ValueError("QR shard requires one actual declared producer region")
    if len(shards) != shape[0] * 10:
        raise ValueError("QR source requires ten shards per token")
    return dict(
        shape=[query_count, 1280],
        scale_shape=[query_count, 40],
        ready_after_task=ready,
        allocations=tuple(normalized_allocations),
        shards=[shards[row, col] for row in range(query_count) for col in range(0, 1280, 128)],
    )


def transfers(source, receivers, core_count, payload_offset, scale_offset):
    """Gather only 128B codes + 4B scales per shard straight into matmul input."""
    result = [[] for _ in range(core_count)]
    for dst in receivers:
        for shard in source["shards"]:
            result[dst].append(
                (shard["owner"], shard["payload_offset"], payload_offset + shard["row"] * 1280 + shard["column"], 128)
            )
            result[dst].append(
                (shard["owner"], shard["scale_offset"], scale_offset + shard["row"] * 40 + shard["column"] // 32, 4)
            )
    return result
