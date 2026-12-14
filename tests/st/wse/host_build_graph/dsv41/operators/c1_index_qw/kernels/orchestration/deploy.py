# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from simpler.worker import RunHandle

from .....common import index_qw as qw
from .....common.index_qw import launch, prepare_resident

__all__ = ["deploy", "launch", "prepare_latent", "prepare_resident"]


def deploy_latent(worker, inputs, deployment):
    latent = inputs["latent"]
    if isinstance(latent, dict) and "row_records" in latent:
        if latent.get("worker") is not worker or tuple(latent["shape"]) != (8, 512) or latent["dtype"] != "fp32":
            raise ValueError("C1 latent rows require the original FP32[8,512] resident backing")
        rows = latent["row_records"]
        if len(rows) != 8 or {record["row"] for record in rows} != set(range(8)):
            raise ValueError("C1 latent requires one actual resident producer row per token")
        for record in rows:
            row, source = record["row"], record["endpoint"]
            if not isinstance(source, qw.tensor_transfer.Endpoint) or source.nbytes != 2048:
                raise ValueError("C1 row endpoint must bind exactly 512 FP32 values")
            target = qw.tensor_transfer.Endpoint(
                deployment["arenas"][row] + qw.LATENTINPUT + row * 2048,
                2048,
                row % 4,
                row // 4,
                deployment["device_ids"][row % 4],
            )
            deployment["edges"].append(qw.tensor_transfer.Edge(source, target))
    else:
        qw._bind_field(worker, deployment, latent, range(8), qw.LATENTINPUT, (8, 512), "fp32")
    qw._bind_field(worker, deployment, inputs["gamma"], range(8), qw.GAMMA, (512,), "fp32")
    deployment["phases"] = [69, 169, *deployment["phases"]]
    output = qw.resident(deployment, qw.LATENTSHARDS, (8, 64), "bf16", range(8))
    qw.track_transfers(deployment, "normalized", "latent_k64")
    return output


def deploy(worker, inputs, **options):
    deployment = qw.deploy_query_weights(worker, inputs, **options)
    deployment["outputs"]["latent_k64"] = deploy_latent(worker, inputs, deployment)
    return deployment


def prepare_latent(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    transport_offset=qw.GM_OFFSET,
    live_endpoints=(),
):
    """Bind the original standalone Task 69 without projecting query/weight inputs."""
    devices = tuple(device_ids)
    if type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("C1 latent workspace must be nonnegative and 64-byte aligned")
    latent = inputs["latent"]
    if isinstance(latent, dict):
        completion = latent.get("completion")
        if latent.get("worker") is not worker or not isinstance(completion, RunHandle):
            raise ValueError("C1 latent input must retain this Worker's producer completion")
        completion.wait()
    memories = qw.require_die(worker, devices)
    arenas = tuple(memories[rank % 4].get_base_addr(coreid=rank // 4) + workspace_offset for rank in range(120))
    qw.preflight_inputs(
        memories,
        devices,
        arenas,
        inputs,
        projection=False,
        live_endpoints=live_endpoints,
    )
    sources = tuple(
        qw.tensor_transfer.Endpoint(arena, qw.ARENA_BYTES, rank % 4, rank // 4, devices[rank % 4])
        for rank, arena in enumerate(arenas)
    )
    mixed = qw.peer_binding.prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=devices,
        consumer_devices_by_source=[devices if rank < 8 else () for rank in range(120)],
        global_offset=transport_offset,
        device_ids=devices,
    )
    deployment = dict(
        worker=worker,
        arenas=arenas,
        memories=memories,
        device_ids=devices,
        publication=mixed.transport,
        mixed=mixed,
        phases=[],
        edges=[],
        weight_dtype="fp32",
        workspace_offset=workspace_offset,
        transport_offset=transport_offset,
    )
    shards = deploy_latent(worker, inputs, deployment)
    for rank in range(8):
        qw.upload(worker, arenas[rank] + qw.ENDPOINTS, mixed.payloads[rank % 4])
        qw.upload(worker, arenas[rank] + qw.LATENT_OBSERVATIONS, bytes(16 * 56))
    deployment["outputs"] = dict(
        normalized=qw.resident(deployment, qw.LATENTOUTPUT, (1, 512), "bf16", range(8)),
        latent_k64=shards,
    )
    return deployment
