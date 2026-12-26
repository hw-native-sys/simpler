# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native normalized-X descriptors corresponding to the original public source."""

from .....common.host_binding import resident_dependencies
from .....common.tensor_transfer import Endpoint
from ....hc_qa.kernels.orchestration.norm import NormPublication


def validate_source(worker, source):
    if source.get("worker", worker) is not worker:
        raise ValueError("normalized-X source belongs to another Worker")
    if source.get("shape") != [8, 5120] or source.get("dtype") != "bf16":
        raise ValueError("weights source requires BF16 [8,5120]")
    publication = source.get("publication")
    shards = source.get("shards", [])
    if publication is not None:
        if not isinstance(publication, NormPublication):
            raise ValueError("weights requires the original HC norm publication")
        publication.inputs(worker, source)
        shards = [dict(shard, owner=rank, shape=[8, 64]) for rank, shard in enumerate(shards)]
    stage = source.get("producer_stage")
    if stage is not None:
        if type(stage) is not int or stage < 0 or "completion" in source:
            raise ValueError("weights producer_stage is exclusive with a completion handle")
        dependencies = ()
    elif publication is not None:
        publication.producer["batch"].wait(publication.completion)
        dependencies = ()
    else:
        # Reuse the common real Run/Task completion contract before querying any child.
        dependencies = resident_dependencies(
            {
                "weights": {
                    "endpoints": tuple(shard.get("endpoint") for shard in source.get("shards", ())),
                    "completion": source.get("completion"),
                }
            }
        )
    if len(shards) != 80:
        raise ValueError("weights source requires eighty K64 shards")
    by_column = {}
    for shard in shards:
        endpoint = shard.get("endpoint")
        column, stride = shard.get("column"), shard.get("row_stride_bytes", 128)
        if (
            not isinstance(endpoint, Endpoint)
            or type(shard.get("owner")) is not int
            or not 0 <= shard["owner"] < 120
            or shard.get("shape") != [8, 64]
            or type(column) is not int
            or column not in range(0, 5120, 64)
            or column in by_column
            or type(stride) is not int
            or stride < 128
            or stride % 2
            or endpoint.address.base % 2
            or 7 * stride + 128 > endpoint.nbytes
        ):
            raise ValueError("invalid normalized-X shard")
        window = worker.device_memory(worker_id=endpoint.child).get_base_addr(coreid=endpoint.core)
        if not window.base <= endpoint.address.base <= window.base + window.nbytes - endpoint.nbytes:
            raise ValueError("normalized-X shard exceeds producer application SRAM")
        by_column[column] = dict(shard)
    return dict(
        shape=[8, 5120],
        dtype="bf16",
        shards=[by_column[c] for c in range(0, 5120, 64)],
        **({"producer_stage": stage} if stage is not None else {"completion": source["completion"]}),
        dependencies=dependencies,
        publication=publication,
    )
