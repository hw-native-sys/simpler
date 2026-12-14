# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from .....common import index_qw as qw
from .....common.index_qw import prepare_resident

__all__ = ["deploy", "launch", "prepare_resident"]

import numpy as np
from simpler.task_interface import CallConfig

from .....common.index_cache_binding import index_record_edges


def _bind_latent(worker, inputs, deployment):
    if "latent_k64" in inputs:
        source = inputs["latent_k64"]
        if source.get("worker") is not worker or source.get("dtype") != "bf16" or tuple(source["shape"]) != (4, 64):
            raise ValueError("C2 resident latent requires four BF16 rows per K64 owner")
        for owner in range(8):
            endpoint = qw._endpoint(source, owner)
            if endpoint.nbytes < 1024:
                raise ValueError("C2 latent requires eight-row backing for its M8 Cube operand")
            target = qw.tensor_transfer.Endpoint(
                deployment["arenas"][owner] + qw.LATENTSHARDS,
                1024,
                owner % 4,
                owner // 4,
                deployment["device_ids"][owner % 4],
            )
            src = qw.tensor_transfer.Endpoint(endpoint.address, 1024, endpoint.child, endpoint.core, endpoint.device_id)
            deployment["edges"].append(qw.tensor_transfer.Edge(src, target))
    else:
        values = np.asarray(inputs["latent"]).reshape(4, 512)
        padded = np.pad(values, ((0, 4), (0, 0)))
        for owner in range(8):
            qw._bind_field(
                worker, deployment, padded[:, 64 * owner : 64 * (owner + 1)], (owner,), qw.LATENTSHARDS, (8, 64), "bf16"
            )
    output = qw.resident(deployment, qw.LATENTSHARDS, (4, 64), "bf16", range(8))
    output["endpoints"] = {
        owner: qw.tensor_transfer.Endpoint(address, 1024, owner % 4, owner // 4, deployment["device_ids"][owner % 4])
        for owner, address in output["addresses"].items()
    }
    output["backing_bytes"] = 1024
    return output


def _bind_key(worker, inputs, latent, deployment):
    start = inputs["start"]
    if type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("C2 index writeback expects a valid eight-token batch")
    cache = inputs["index_cache"]
    if any(np.asarray(cache[name]).size > 1024 for name in ("split_table", "combined_table")):
        raise ValueError("C2 index page tables exceed the full 128K source context")
    weight, gamma, rotation = inputs["key_projection"]
    weight = np.asarray(weight)
    gamma = np.asarray(gamma, "<f4")
    rotation = np.asarray(rotation, "<f4").reshape(-1, 32, 2)[:4]
    if weight.shape != (128, 512) or gamma.shape != (128,) or rotation.shape != (4, 32, 2):
        raise ValueError("C2 key projection requires W[128,512], gamma[128], rotation[4,32,2]")
    for owner in range(8):
        qw._bind_field(
            worker, deployment, weight[:, 64 * owner : 64 * (owner + 1)].T, (owner,), qw.KEY_WEIGHT, (64, 128), "bf16"
        )
    qw._bind_field(worker, deployment, gamma, range(4), qw.KEY_GAMMA, (128,), "fp32")
    qw._bind_field(worker, deployment, rotation, range(4), qw.KEY_ROTATION, (4, 32, 2), "fp32")
    for name in ("split_k", "split_s", "combined_k"):
        for owner in cache[name]["owners"]:
            endpoint = qw._endpoint(cache[name], owner)
            for arena in deployment["arenas"]:
                if (
                    endpoint.address.base < arena.base + qw.ARENA_BYTES
                    and arena.base < endpoint.address.base + endpoint.nbytes
                ):
                    raise ValueError("cache target overlaps a live index Q/W arena")
    records = [
        qw.tensor_transfer.Endpoint(
            deployment["arenas"][row] + qw.KEY_RECORDS, 68, row, 0, deployment["device_ids"][row]
        )
        for row in range(4)
    ]
    deployment["write_edges"] = index_record_edges(worker, cache, start // 2, records)
    deployment["phases"].extend((168, 268))
    return qw.resident(deployment, qw.KEY_RECORDS, (1, 68), "u8", range(4))


def deploy(worker, inputs, **options):
    deployment = qw.project_query_weights(worker, inputs, weight_dtype="bf16", **options)
    latent = _bind_latent(worker, inputs, deployment)
    if "index_cache" in inputs:
        records = _bind_key(worker, inputs, latent, deployment)
    deployment["outputs"] = dict(qw.scan_outputs(deployment), latent_k64=latent)
    if "index_cache" in inputs:
        deployment["outputs"]["key_records"] = records
        deployment["index_cache"] = inputs["index_cache"]
    return deployment


def launch(worker, handle, deployment, config=None, *, build_dir=None, pto_isa_root=None):
    """Submit source entries and acknowledge all target writes before reuse."""
    config = CallConfig() if config is None else config
    prepared = prepare_resident(worker, deployment, build_dir=build_dir, pto_isa_root=pto_isa_root)
    deployment["resident_transfer_registrations"] = () if prepared is None else tuple(prepared[1].values())
    deployment["resident_transfer_plan"] = None if prepared is None else prepared[0]
    cursor = deployment["mixed"].next_global_offset if prepared is None else prepared[0].next_global_offset
    plans = []
    if "write_edges" in deployment:
        plans.append(
            qw.tensor_transfer.prepare(
                worker,
                deployment["write_edges"],
                deployment["memories"],
                device_ids=deployment["device_ids"],
                global_offset=cursor,
            )
        )
        cursor = plans[0].next_global_offset
    deployment["write_plans"] = tuple(plans)
    deployment["next_global_offset"] = cursor
    writer = qw.tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root) if plans else None
    write_handles = writer.register(worker, plans[0].counts) if plans else None
    deployment["write_registrations"] = () if write_handles is None else tuple(write_handles.values())
    bindings = {}
    for phase in deployment["phases"]:
        bindings[phase] = []
        for child in range(4):
            args = qw.arguments(deployment, child, phase)
            args.add_scalar(int(bool(plans)))
            bindings[phase].append(args)
    deployment["launch_metadata"] = [qw.phase_metadata(deployment, phase) for phase in deployment["phases"]]
    configurations = {}
    for phase in deployment["phases"]:
        item = CallConfig()
        for name in (
            "aicpu_thread_num",
            "enable_chip_swimlane",
            "enable_core_swimlane",
            "core_swimlane_ring_size_mib",
            "enable_dep_gen",
            "enable_dump_args",
            "enable_pmu",
            "enable_scope_stats",
            "runtime_env",
        ):
            setattr(item, name, getattr(config, name))
        if config.output_prefix:
            item.output_prefix = str(qw.Path(config.output_prefix) / qw.phase_name(deployment, phase))
        configurations[phase] = item

    def submit(orch, _args, _config):
        previous = () if prepared is None else prepared[0].launch(orch, prepared[1], config)
        for phase in deployment["phases"]:
            for args in bindings[phase]:
                for dependency in previous:
                    args.add_dep(dependency)
            previous = (
                orch.submit_next_level_group(handle, bindings[phase], configurations[phase], workers=list(range(4))),
            )
        for plan in plans:
            previous = plan.launch(orch, write_handles, config, dependencies=previous)

    return worker.submit(submit)
