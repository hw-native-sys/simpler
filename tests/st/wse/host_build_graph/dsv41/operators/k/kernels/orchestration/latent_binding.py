# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validated original BF16 latent rows expressed as actual native Endpoints."""

from simpler.task_interface import DataType, TaskHandle
from simpler.worker import RunHandle
from simpler.wse import SramOperand

from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor.kernels.orchestration.deploy import Publication


def validate_latent_source(source, rows):
    if source.get("dtype") != "bf16" or source.get("cols") != 512 or source.get("rows") != rows:
        raise ValueError("K latent source must be normalized BF16 [rows,512]")
    operand = source.get("operand")
    if operand is not None:
        if (
            not isinstance(operand, SramOperand)
            or operand.address is None
            or not operand.contiguous
            or tuple(operand.tensor.shapes) != (rows, 512)
            or DataType(operand.tensor.dtype) != DataType.BFLOAT16
            or source.get("endpoint")
            != Endpoint(operand.address, operand.nbytes, operand.child, operand.core, operand.device)
            or "ready_after_task" in source
            or "row_records" in source
            or source.get("row_stride", 1024) != 1024
        ):
            raise ValueError("K requires the actual initialized BF16 latent operand")
    records = source.get("row_records")
    if records is None:
        endpoint = source.get("endpoint")
        stride = source.get("row_stride", 1024)
        if not isinstance(endpoint, Endpoint) or type(stride) is not int or stride < 1024 or stride % 2:
            raise ValueError("K latent source requires an actual aligned resident Endpoint")
        records = [
            dict(
                owner=source.get("owner"),
                endpoint=endpoint.slice(row * stride, 1024),
                ready_after_task=source.get("ready_after_task"),
            )
            for row in range(rows)
        ]
    if len(records) != rows:
        raise ValueError("one K latent source record per row required")
    result = []
    for record in records:
        endpoint = record.get("endpoint")
        owner = record.get("owner")
        ready = record.get("ready_after_task")
        if (
            type(owner) is not int
            or not 0 <= owner < 120
            or not isinstance(endpoint, Endpoint)
            or endpoint.nbytes != 1024
            or endpoint.address.base % 2
            or not (
                operand is not None or isinstance(ready, (TaskHandle, RunHandle)) or type(ready) is int and ready >= 0
            )
        ):
            raise ValueError("invalid K latent owner/Endpoint/readiness")
        result.append(dict(owner=owner, endpoint=endpoint, ready_after_task=ready))
    return result


def validate_latent_k64(worker, source, count, devices):
    """Validate each live K64 slice against the producer's full SRAM allocation."""
    if not isinstance(source, dict) or source.get("worker") is not worker or source.get("memory") != "sram":
        raise ValueError("K64 requires resident shards from this Worker")
    owners = tuple(source.get("owners", ()))
    shape = tuple(source.get("shape", ()))
    if (
        len(owners) != 8
        or len(set(owners)) != 8
        or any(type(o) is not int or not 0 <= o < count for o in owners)
        or set(source.get("endpoints", ())) != set(owners)
        or tuple(source.get("device_ids", ())) != devices
    ):
        raise ValueError("K requires eight distinct resident K64 owners")
    if len(shape) != 2 or shape[1] != 64 or not 1 <= shape[0] <= 8 or source.get("dtype") != "bf16":
        raise ValueError("K64 input must expose BF16 [rows,64] on each shard owner")
    publication = source.get("publication")
    if not isinstance(publication, Publication):
        raise ValueError("K64 requires its C2 publication")
    publication.require(worker, "latent", source)
    for owner, live in zip(owners, publication.generation.regions, strict=True):
        endpoint = source["endpoints"][owner]
        if (
            not isinstance(endpoint, Endpoint)
            or endpoint.nbytes != source.get("backing_bytes")
            or endpoint.nbytes != source.get("nbytes")
            or endpoint.nbytes < shape[0] * 128
            or live.size != shape[0] * 128
            or endpoint.address.base % 2
            or endpoint.address.base != source["addresses"][owner].base
        ):
            raise ValueError("K64 live row range exceeds the resident allocation")
    return publication.generation
