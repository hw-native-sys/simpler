# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source index Q/W bindings with explicit SRAM endpoint ownership and mixed peer transport."""

import struct
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle

from . import host_binding, peer_binding, tensor_transfer
from .deployment import LI_GROUPS, require_die
from .host_binding import bf16_bytes

QUERIES, QUERY_CORES, WEIGHT_CORES = 8, 64, 80
QUERY_SHARD, QUERY_INPUT_WIDTH, WEIGHT_K_SHARD, HEADS = 64, 1280, 64, 32
SCAN_Q_BYTES = 2176
QR, QRSCALES, X, QWEIGHTS, QSCALES = 0, 10240, 10560, 11584, 93504
WWEIGHTS, ROTATION, QUERY, WEIGHT = 96064, 100160, 104256, 106304
CODES, SCALEDWEIGHTS = 107328, 109504
LATENTINPUT, GAMMA, LATENTOUTPUT, LATENTSHARDS = 109632, 126016, 128064, 129088
ENDPOINTS, REDUCE_OBSERVATIONS, SCAN_OBSERVATIONS, LATENT_OBSERVATIONS = (
    131072,
    134912,
    152832,
    170752,
)
KEY_WEIGHT, KEY_GAMMA, KEY_ROTATION, KEY_PARTIAL = 173568, 189952, 190464, 191488
KEY_SCRATCH, KEY_RECORDS, KEY_OBSERVATIONS = 193536, 194176, 206336
ARENA_BYTES = 229376
PUBLISHED_BYTES = 120 * ARENA_BYTES
GM_OFFSET = 33554432
PHASES = {
    69: "normalize_c1_latent",
    169: "normalize_c1_latent.deliver_shards",
    65: "project_rotate_sum_index_qw.publish_weights",
    165: "project_rotate_sum_index_qw.query_and_weight_reduce",
    68: "quantize_scan_query",
    168: "prepare_c2_index.reduce",
    268: "prepare_c2_index.gather_encode",
    368: "prepare_c2_index.publish_cache",
}
QUERY_FOR_OWNER = {owner: query for query, group in enumerate(LI_GROUPS) for owner in group}


def placement(owner, device_ids=(0, 1, 2, 3)):
    return int(device_ids[owner % 4]), owner // 4


def upload(worker, address, payload):
    staging = worker.create_buffer(len(payload))
    try:
        staging.shm.buf[:] = payload
        worker.copy_to(address, staging)
    finally:
        worker.release_buffer(staging)


def track_transfers(config, *bindings):
    config.setdefault("traffic_bindings", []).extend(bindings)


def _value(value):
    return np.asarray(value.data if hasattr(value, "axes") else value)


def _endpoint(binding, owner):
    if binding.get("memory") != "sram" or "endpoints" not in binding:
        raise ValueError("resident input requires explicit physical SRAM endpoint metadata")
    endpoint = binding["endpoints"][owner]
    if not isinstance(endpoint, tensor_transfer.Endpoint):
        raise TypeError("resident endpoint must be a common tensor_transfer.Endpoint")
    return endpoint


def _bind_field(worker, deployment, value, owners, offset, shape, dtype):
    itemsize = {"bf16": 2, "fp32": 4, "u8": 1}[dtype]
    nbytes = int(np.prod(shape)) * itemsize
    if isinstance(value, dict) and "addresses" in value:
        if value.get("worker") is not worker or tuple(value["shape"]) != tuple(shape) or value["dtype"] != dtype:
            raise ValueError("resident input shape, dtype or Worker differs from the source contract")
        for owner in owners:
            source = _endpoint(value, owner).slice(0, nbytes)
            target = tensor_transfer.Endpoint(
                deployment["arenas"][owner] + offset,
                nbytes,
                owner % 4,
                owner // 4,
                deployment["device_ids"][owner % 4],
            )
            deployment["edges"].append(tensor_transfer.Edge(source, target))
        return
    payload = np.ascontiguousarray(_value(value))
    if payload.shape != tuple(shape):
        raise ValueError(f"expected {shape}, received {payload.shape}")
    raw = (
        (payload.astype("<u2").tobytes() if payload.dtype == np.uint16 else bf16_bytes(payload))
        if dtype == "bf16"
        else payload.astype("<f4" if dtype == "fp32" else "u1").tobytes()
    )
    for owner in owners:
        upload(worker, deployment["arenas"][owner] + offset, raw)


def _bind_projection(worker, deployment, inputs):
    linked = "norm" in inputs
    x = inputs["norm" if linked else "x"]
    ww = inputs["ww"]
    hidden = {}
    for name, value in (("x", x), ("weights", ww)):
        if not (isinstance(value, dict) and "addresses" in value):
            hidden[name] = _value(value)
    if hidden:
        for owner in range(WEIGHT_CORES):
            for name, offset in (("x", X), ("weights", WWEIGHTS)):
                if name not in hidden:
                    continue
                values = hidden[name][:, 64 * owner : 64 * (owner + 1)]
                if name == "weights":
                    values = values.T
                _bind_field(
                    worker,
                    deployment,
                    np.ascontiguousarray(values),
                    (owner,),
                    offset,
                    (8, 64) if name == "x" else (64, 32),
                    "bf16",
                )
    if "x" not in hidden:
        _bind_field(worker, deployment, x, range(80), X, (8, 64), "bf16")
    if "weights" not in hidden:
        _bind_field(worker, deployment, ww, range(80), WWEIGHTS, (64, 32), "bf16")
    _bind_field(
        worker,
        deployment,
        inputs["qr_input" if linked else "qr"],
        range(64),
        QR,
        (8, 1280),
        "u8",
    )
    _bind_field(
        worker,
        deployment,
        inputs["qr_scales" if linked else "qs"],
        range(64),
        QRSCALES,
        (8, 40),
        "u8",
    )
    weights, scales = zip(*inputs["qweights"], strict=True)
    weights, scales = np.concatenate(weights), np.concatenate(scales)
    for owner in range(64):
        _bind_field(
            worker,
            deployment,
            np.ascontiguousarray(weights[64 * owner : 64 * (owner + 1)].T),
            (owner,),
            QWEIGHTS,
            (1280, 64),
            "u8",
        )
        _bind_field(
            worker,
            deployment,
            scales[64 * owner : 64 * (owner + 1)],
            (owner,),
            QSCALES,
            (64, 40),
            "u8",
        )
    pairs = np.asarray(inputs["cs"]).reshape(8, 2, 16, 2).transpose(0, 1, 3, 2)
    rotation = np.repeat(pairs, 2, axis=-1).astype("<f4")
    _bind_field(worker, deployment, rotation, range(64), ROTATION, (8, 2, 2, 32), "fp32")


def preflight_inputs(  # noqa: PLR0912
    memories,
    device_ids,
    arenas,
    inputs,
    *,
    projection=True,
    weight_dtype="fp32",
    live_endpoints=(),
):  # noqa: PLR0912
    """List original index Q/W, latent and cache fields before any SRAM upload."""
    devices = tuple(device_ids)
    live = [(f"caller_live[{rank}]", source) for rank, source in enumerate(live_endpoints)]
    writes = []

    def target(owner, offset, size):
        return tensor_transfer.Endpoint(arenas[owner] + offset, size, owner % 4, owner // 4, devices[owner % 4])

    def field(name, value, owners, offset, size):
        bound = isinstance(value, dict) and "addresses" in value
        for owner in owners:
            destination = target(owner, offset, size)
            if bound:
                source = _endpoint(value, owner).slice(0, size)
                live.append((f"{name}[{owner}]", source))
                if host_binding.same_span(source, destination):
                    continue
            writes.append((f"{name}[{owner}]", destination))

    if projection:
        linked = "norm" in inputs
        for name, owners, offset, size in (
            ("norm" if linked else "x", range(80), X, 1024),
            ("ww", range(80), WWEIGHTS, 4096),
            ("qr_input" if linked else "qr", range(64), QR, 10240),
            ("qr_scales" if linked else "qs", range(64), QRSCALES, 320),
        ):
            field(name, inputs[name], owners, offset, size)
        for owner in range(120):
            for name, offset, size in (
                ("endpoint_table", ENDPOINTS, 120 * 32),
                ("reduce_observations", REDUCE_OBSERVATIONS, 4 * 80 * 56),
                ("scan_observations", SCAN_OBSERVATIONS, 4 * 80 * 56),
                ("latent_observations", LATENT_OBSERVATIONS, 16 * 56),
                ("key_observations", KEY_OBSERVATIONS, 4 * 8 * 56),
                ("scan_codes", CODES, SCAN_Q_BYTES),
                ("scan_weights", SCALEDWEIGHTS, 128 if weight_dtype == "fp32" else 64),
            ):
                writes.append((f"{name}[{owner}]", target(owner, offset, size)))
            if owner < 80:
                writes.append((f"weight_partial[{owner}]", target(owner, WEIGHT, 1024)))
            if owner < 64:
                for name, offset, size in (
                    ("query_weights", QWEIGHTS, 81920),
                    ("query_scales", QSCALES, 2560),
                    ("rotation", ROTATION, 4096),
                    ("query_partial", QUERY, 2048),
                ):
                    writes.append((f"{name}[{owner}]", target(owner, offset, size)))
    if "latent_k64" in inputs:
        field("latent_k64", inputs["latent_k64"], range(8), LATENTSHARDS, 1024)
    elif "latent" in inputs and "gamma" in inputs:
        latent = inputs["latent"]
        rows = latent.get("row_records") if isinstance(latent, dict) else None
        if rows is not None:
            if len(rows) != 8 or {record["row"] for record in rows} != set(range(8)):
                raise ValueError("C1 latent requires eight original resident row records")
            for record in rows:
                row, source = record["row"], record["endpoint"]
                if not isinstance(source, tensor_transfer.Endpoint) or source.nbytes != 2048:
                    raise ValueError("C1 latent source requires a complete FP32 row")
                live.append((f"latent_row[{row}]", source))
                destination = target(row, LATENTINPUT + row * 2048, 2048)
                if not host_binding.same_span(source, destination):
                    writes.append((f"latent_row[{row}]", destination))
        else:
            field("latent", latent, range(8), LATENTINPUT, 16384)
        field("gamma", inputs["gamma"], range(8), GAMMA, 2048)
        for owner in range(8):
            for name, offset, size in (
                ("normalized", LATENTOUTPUT, 1024),
                ("latent_shards", LATENTSHARDS, 1024),
                ("endpoint_table", ENDPOINTS, 120 * 32),
                ("latent_observations", LATENT_OBSERVATIONS, 16 * 56),
            ):
                writes.append((f"{name}[{owner}]", target(owner, offset, size)))
    elif "latent" in inputs:
        field("latent", inputs["latent"], range(8), LATENTSHARDS, 1024)
    if "index_cache" in inputs:
        cache = inputs["index_cache"]
        for name in (
            "split_k",
            "split_s",
            "combined_k",
            "split_pages",
            "combined_pages",
        ):
            if name in cache:
                for owner in cache[name]["owners"]:
                    live.append((f"index_cache.{name}[{owner}]", _endpoint(cache[name], owner)))
        for owner in range(8):
            for name, offset, size in (
                ("key_weight", KEY_WEIGHT, 16384),
                ("key_partial", KEY_PARTIAL, 2048),
            ):
                writes.append((f"{name}[{owner}]", target(owner, offset, size)))
            if owner < 4:
                for name, offset, size in (
                    ("key_gamma", KEY_GAMMA, 512),
                    ("key_rotation", KEY_ROTATION, 1024),
                    ("key_scratch", KEY_SCRATCH, 640),
                    ("key_records", KEY_RECORDS, 68),
                ):
                    writes.append((f"{name}[{owner}]", target(owner, offset, size)))
    host_binding.validate(memories, devices, live=live, writes=writes)


def project_query_weights(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    weight_dtype="fp32",
    workspace_offset=0,
    transport_offset=GM_OFFSET,
):
    for value in inputs.values():
        if isinstance(value, dict) and "completion" in value:
            if value.get("worker") is not worker or not isinstance(value["completion"], RunHandle):
                raise ValueError("resident producer completion must name an actual Run in this Worker")
            value["completion"].wait()
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64 or transport_offset < 0 or transport_offset % 64:
        raise ValueError("workspace and publication offsets must be nonnegative and aligned")
    arenas = tuple(memories[r % 4].get_base_addr(coreid=r // 4) + workspace_offset for r in range(120))
    if any(ARENA_BYTES > arena.nbytes for arena in arenas):
        raise ValueError("index Q/W arena exceeds Core application SRAM")
    sources = tuple(
        tensor_transfer.Endpoint(arena, ARENA_BYTES, r % 4, r // 4, int(device_ids[r % 4]))
        for r, arena in enumerate(arenas)
    )
    preflight_inputs(memories, device_ids, arenas, inputs, weight_dtype=weight_dtype)
    mixed = peer_binding.prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=device_ids,
        global_offset=transport_offset,
        device_ids=device_ids,
    )
    routes = tuple(
        tuple(
            dict(
                zip(
                    ("sram", "published", "extent", "device_id", "core_id"),
                    struct.unpack_from("<QQQII", table, 32 * r),
                    strict=True,
                )
            )
            for r in range(120)
        )
        for table in mixed.payloads
    )
    deployment = dict(
        worker=worker,
        arenas=arenas,
        memories=memories,
        device_ids=tuple(device_ids),
        routes=routes,
        publication=mixed.transport,
        mixed=mixed,
        weight_dtype=weight_dtype,
        phases=[65, 165, 68],
        edges=[],
        workspace_offset=workspace_offset,
        transport_offset=transport_offset,
    )
    for r, arena in enumerate(arenas):
        upload(worker, arena + ENDPOINTS, mixed.payloads[r % 4])
        upload(worker, arena + REDUCE_OBSERVATIONS, bytes(4 * 80 * 56))
        upload(worker, arena + SCAN_OBSERVATIONS, bytes(4 * 80 * 56))
        upload(worker, arena + LATENT_OBSERVATIONS, bytes(16 * 56))
        upload(worker, arena + KEY_OBSERVATIONS, bytes(4 * 8 * 56))
    _bind_projection(worker, deployment, inputs)
    track_transfers(deployment, "query", "weight")
    return deployment


def resident(deployment, offset, shape, dtype, owners):
    nbytes = int(np.prod(shape)) * {"u8": 1, "bf16": 2, "fp32": 4}[dtype]
    addresses = {r: deployment["arenas"][r] + offset for r in owners}
    endpoints = {
        r: tensor_transfer.Endpoint(address, nbytes, r % 4, r // 4, deployment["device_ids"][r % 4])
        for r, address in addresses.items()
    }
    return dict(
        worker=deployment["worker"],
        memory="sram",
        device_ids=deployment["device_ids"],
        owners=tuple(owners),
        shape=shape,
        dtype=dtype,
        nbytes=nbytes,
        addresses=addresses,
        endpoints=endpoints,
    )


def scan_outputs(deployment):
    return {
        "scan_q": resident(deployment, CODES, (1, SCAN_Q_BYTES), "u8", range(120)),
        "scan_weights": resident(deployment, SCALEDWEIGHTS, (1, 32), deployment["weight_dtype"], range(120)),
    }


def deploy_query_weights(worker, inputs, **options):
    deployment = project_query_weights(worker, inputs, **options)
    deployment["outputs"] = scan_outputs(deployment)
    return deployment


def phase_owners(phase):
    if phase in (69, 169, 168, 268):
        return tuple(range(8))
    if phase == 65:
        return tuple(range(80))
    if phase == 165:
        return tuple(range(72))
    if phase in (68, 368):
        return tuple(range(120))
    raise ValueError("unknown index Q/W phase")


def phase_name(deployment, phase):
    if phase == 68 and "index_cache" in deployment:
        return "prepare_c2_index.scan_and_project_key"
    return PHASES[phase]


def phase_metadata(deployment, phase):
    pes = (0,) if phase in (69, 169) else (0, 1, 2, 3)
    return dict(
        source_entry=69 if phase == 169 else (65 if phase == 165 else (68 if phase in (168, 268, 368) else phase)),
        native_phase=phase,
        name=phase_name(deployment, phase),
        endpoints=[
            dict(
                owner=r,
                device_id=deployment["device_ids"][r % 4],
                core_id=r // 4,
                pe_id=p,
            )
            for r in phase_owners(phase)
            for p in pes
        ],
    )


def arguments(deployment, child, phase):
    args = TaskArgs()
    for core in range(30):
        args.add_tensor(
            deployment["arenas"][4 * core + child].tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8),
            TensorArgType.INOUT,
        )
    args.add_tensor(deployment["publication"][child], TensorArgType.INOUT)
    args.add_scalar(child)
    args.add_scalar(phase)
    return args


def prepare_resident(worker, deployment, *, build_dir=None, pto_isa_root=None):
    if not deployment["edges"]:
        return None
    plan = tensor_transfer.prepare(
        worker,
        deployment["edges"],
        deployment["memories"],
        global_offset=deployment["mixed"].next_global_offset,
        device_ids=deployment["device_ids"],
    )
    program = tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root)
    return plan, program.register(worker, plan.counts)


def launch(worker, handle, deployment, config=None, *, build_dir=None, pto_isa_root=None):
    config = CallConfig() if config is None else config
    prepared = prepare_resident(worker, deployment, build_dir=build_dir, pto_isa_root=pto_isa_root)
    deployment["resident_transfer_registrations"] = () if prepared is None else tuple(prepared[1].values())
    deployment["resident_transfer_plan"] = None if prepared is None else prepared[0]
    bindings = {phase: [arguments(deployment, child, phase) for child in range(4)] for phase in deployment["phases"]}
    deployment["launch_metadata"] = [phase_metadata(deployment, phase) for phase in deployment["phases"]]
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
            item.output_prefix = str(Path(config.output_prefix) / phase_name(deployment, phase))
        configurations[phase] = item

    def submit(orch, _args, _config):
        previous = () if prepared is None else prepared[0].launch(orch, prepared[1], config)
        for phase in deployment["phases"]:
            for args in bindings[phase]:
                for dependency in previous:
                    args.add_dep(dependency)
            previous = (
                orch.submit_next_level_group(
                    handle,
                    bindings[phase],
                    configurations[phase],
                    workers=list(range(4)),
                ),
            )

    return worker.submit(submit)
