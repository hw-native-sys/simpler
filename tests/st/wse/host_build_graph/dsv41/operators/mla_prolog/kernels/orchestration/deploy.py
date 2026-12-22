# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the shared HC, QA, query, KV and window-cache subgraphs."""

from collections.abc import Mapping

from simpler.task_interface import DataType, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle

from .....common.deployment import FA_GROUPS, FrameInputs, allocate_frames, core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint
from .....common.orchestration.native_arguments import NativeBindings
from .....common.peer_binding import prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from ....hc_qa.kernels.orchestration import deploy as hc_qa
from ....qa_norm.kernels.orchestration import deploy as qa_norm
from ....window_cache.kernels.orchestration import deploy as window_cache
from ....window_qkv.kernels.orchestration import deploy as window_qkv
from ....window_qkv.kernels.orchestration.layout import FIELDS


def norm_source(norm, ready):
    """Describe rank-ordered resident normalized hidden shards for Indexer weights.

    ``norm`` maps each original logical owner to its native Endpoint in original
    rank order. ``ready`` is the actual producer RunHandle or native TaskHandle;
    binding the descriptor neither waits for completion nor moves any payload.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("normalized hidden source requires an actual RunHandle or native TaskHandle")
    if not isinstance(norm, Mapping) or norm.keys() != set(range(80)):
        raise ValueError("normalized hidden source requires eighty rank-ordered Endpoint shards")
    shards = []
    for owner in range(80):
        endpoint = norm[owner]
        if not isinstance(endpoint, Endpoint) or endpoint.nbytes < 8 * 128 or endpoint.address.base % 2:
            raise ValueError("normalized hidden source requires bounded BF16 [8,64] Endpoint shards")
        shards.append(dict(owner=owner, column=64 * owner, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128))
    return dict(shape=[8, 5120], dtype="bf16", shards=shards, completion=ready)


def qr_source(codes, scales, ready):
    """Publish paired Endpoint owners in token, then K128 order.

    Both mappings are keyed by logical rank, independent of physical placement
    and insertion order.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("QR source requires an actual RunHandle or native TaskHandle")
    if (
        not isinstance(codes, Mapping)
        or not isinstance(scales, Mapping)
        or codes.keys() != scales.keys()
        or len(codes) % 10
        or not 10 <= len(codes) <= 80
        or codes.keys() != set(range(len(codes)))
        or any(type(rank) is not int for rank in codes)
    ):
        raise ValueError("QR needs ten paired K128 shards per token")
    tokens = len(codes) // 10
    shards = []
    for rank in range(len(codes)):
        code, scale = codes[rank], scales[rank]
        if (
            not isinstance(code, Endpoint)
            or not isinstance(scale, Endpoint)
            or code.nbytes != 128
            or scale.nbytes != 4
            or (code.child, code.core, code.device_id) != (scale.child, scale.core, scale.device_id)
        ):
            raise ValueError("QR requires paired 128-byte payload and 4-byte scale Endpoints on each owner")
        shards.append(dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=code, scale=scale))
    return dict(shape=[tokens, 1280], scale_shape=[tokens, 40], shards=shards, ready_after_task=ready)


def _delivery_arguments(binding, child, kind):
    args = TaskArgs()
    for values, tag in zip(binding["delivery"][kind], (TensorArgType.INOUT, TensorArgType.INPUT), strict=True):
        for tensor in values[child::4]:
            args.add_tensor(tensor, tag)
    # Hidden receivers share the KV Group: both launches use the same 40 Core endpoints.
    group = binding["group_ids"][0 if kind == "qr" else 2 if kind == "hidden" else 1]
    for value in (child, group, *binding["device_ids"]):
        args.add_scalar(value)
    rows = binding["qr_cores"] if kind == "qr" else ()
    if kind == "hidden":
        rows = binding["qkv"]["kv_cores"]
    for row in rows:
        for word in pack_core_list(row):
            args.add_scalar(word)
    return args


def prepare(
    batch,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    group_ids=(2, 4, 7),
    rms_epsilon=1e-20,
    window_rms_epsilon=1e-20,
    qa_cores=None,
    query_cores=None,
    kv_cores=None,
):
    """Prepare original MLA dependencies and native pending delivery storage."""
    worker = batch.worker
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    qa_cores = core_lists(qa_cores, 20)
    kv_cores = core_lists(kv_cores, 10, first_core=20)
    if any(set(qa) & set(kv) for qa, kv in zip(qa_cores, kv_cores, strict=True)):
        raise ValueError("MLA QA normalization and KV projection require disjoint Core groups")
    query_cores = core_lists(tuple(row[:16] for row in qa_cores) if query_cores is None else query_cores, 16)
    if any(not set(query) <= set(qa) for query, qa in zip(query_cores, qa_cores, strict=True)):
        raise ValueError("Query receivers must be in the QA cohort")
    qr_cores = tuple(
        query + tuple(core for core in qa if core not in query) for query, qa in zip(query_cores, qa_cores, strict=True)
    )
    front, qr_gamma = inputs["hc"], inputs["qa_gamma"]
    hc = hc_qa.prepare(
        batch,
        front,
        device_ids=device_ids,
        rms_epsilon=rms_epsilon,
        cores=qa_cores,
        group_id=group_ids[0],
        pending_x=inputs["pending_x"],
    )
    hc["dependencies"] = tuple(inputs.get("dependencies", ()))
    qa = qa_norm.prepare(
        batch,
        dict(qa=hc["outputs"]["qa"], gamma=qr_gamma),
        device_ids=device_ids,
        publish_bf16=False,
        cores=hc["cores"],
    )
    qkv = window_qkv.prepare(
        batch,
        inputs["qkv"],
        device_ids=device_ids,
        query_cores=query_cores,
        kv_cores=kv_cores,
        group_id=group_ids[2],
        compensated=bool(inputs.get("compensated_wq_b", False)),
    )
    cache = window_cache.prepare(
        batch,
        dict(
            inputs["cache"],
            kv_sum=qkv["outputs"]["kv_sum"],
            rotation=qkv["outputs"]["kv_rotation"],
        ),
        device_ids=device_ids,
        group_id=group_ids[1],
        rms_epsilon=window_rms_epsilon,
        cores=tuple(row[:8] for row in qkv["kv_cores"]),
    )
    memories = require_die(worker, device_ids)
    cleanup = hc["cleanup"]
    for child in (qa, qkv, cache):
        cleanup.callback(child["cleanup"].pop_all().close)
    receivers = cache["outputs"]["window"]["cores"]
    compact_frames, release = allocate_frames(batch, memories, receivers, 32768)
    cleanup.callback(release.pop_all().close)
    compact_views = [{} for _ in device_ids]
    for child, row in enumerate(receivers):
        for core, address in zip(row, compact_frames[child], strict=True):
            target = batch.view(address.tensor((32, 512), DataType.BFLOAT16), child=child, core=core, address=address)
            batch.output(target)
            compact_views[child][core] = target
    compact = dict(
        windows=tuple({core: v.tensor for core, v in row.items()} for row in compact_views),
        operands=compact_views,
        cores=receivers,
        device_ids=tuple(device_ids),
        layout="fa_source_owner_order",
        pending=True,
    )
    delivery = {}

    def gather(name, rows, sources, targets, width, starts):
        nbytes = 40 * width
        addresses, release = allocate_frames(batch, memories, rows, nbytes)
        cleanup.callback(release.pop_all().close)
        tables = []
        groups = {}
        for rank, first in enumerate(starts):
            child = rank % 4
            core = rows[child][rank // 4]
            address = addresses[child][rank // 4]
            table = batch.view(address.tensor((nbytes,), DataType.UINT8), child=child, core=core, address=address)
            groups.setdefault(first, []).append(table)
            tables.append(table.tensor)
        if len(tables) != len(targets):
            raise ValueError("delivery requires one ordered source list per target")
        for first, group in groups.items():
            prepare_sram_peers(batch, name=name, sources=sources[first : first + width], targets=group)
        FrameInputs(batch).retain(cleanup, (v for group in groups.values() for v in group))
        delivery[name] = (targets, tuple(tables))

    def ranked(rows, windows):
        return [windows[r % 4][rows[r % 4][r // 4]] for r in range(4 * len(rows[0]))]

    def sources(stage, field, rows, length):
        result = []
        for rank, base in enumerate(ranked(rows, stage["allocations"])):
            start = base + field
            child = rank % 4
            result.append(
                batch.view(
                    start.tensor((length,), DataType.UINT8), child=child, core=rows[child][rank // 4], address=start
                )
            )
        return result

    query_rows = qkv["query_cores"]
    gather(
        "hidden",
        kv_cores,
        sources(hc, hc_qa.FIELDS["norm"][0], qa_cores, 1024),
        [x.tensor for x in qkv["activations"]["hidden"]],
        2,
        range(0, 80, 2),
    )
    gather(
        "qr",
        query_rows,
        sources(qa, qa_norm.FIELDS["qr_codes"][0], qa_cores, 132),
        [base.tensor((10560,), DataType.UINT8) for base in ranked(query_rows, qkv["allocations"])],
        80,
        [0] * 64,
    )
    gather(
        "query",
        receivers,
        sources(qkv, FIELDS["query"][0], query_rows, 8192),
        ranked(receivers, compact["windows"]),
        32,
        (32 * (receivers[r % 4][r // 4] % 3) for r in range(80)),
    )
    result = Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        hc=hc,
        qa=qa,
        qr_cores=qr_cores,
        qkv=qkv,
        cache=cache,
        device_ids=tuple(device_ids),
        group_ids=tuple(group_ids),
        delivery=delivery,
        dependencies=tuple(inputs.get("dependencies", ())),
    )
    result["outputs"] = dict(
        hc["outputs"],
        query=compact,
        window=cache["outputs"]["window"],
        rotation=dict(endpoints=tuple(qkv["rotations"]), host=inputs["qkv"]["rotation"]),
        projected_query=qkv["outputs"]["query"],
        qr_codes=qa["outputs"]["qr_codes"],
        qr_scales=qa["outputs"]["qr_scales"],
        kv_shards=cache["outputs"]["shard"],
        hc_frames=dict(
            windows=hc["windows"],
            cores=hc["cores"],
            device_ids=tuple(device_ids),
            layout="hc_rank_4local_plus_child",
            pending=True,
        ),
        front_offsets=dict(residual=0, coefficients=hc_qa.FIELDS["coefficients"][0]),
    )
    for name, shape in (("qr_input", (8, 1280)), ("qr_scales", (8, 40))):
        operands = [{} for _ in device_ids]
        for rank, operand in enumerate(qkv["activations"][name]):
            child = rank % 4
            core = query_rows[child][rank // 4]
            start = operand.address
            operands[child][core] = batch.view(
                start.tensor(shape, DataType.UINT8), child=child, core=core, address=start
            )
        result["outputs"][name] = dict(
            windows=tuple({core: v.tensor for core, v in row.items()} for row in operands),
            operands=tuple(operands),
            cores=qkv["query_cores"],
            device_ids=tuple(device_ids),
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    result["outputs"]["qa_scales"] = qa["outputs"]["qr_scales"]
    result["hc_frames"] = result["outputs"]["hc_frames"]
    result["front_offsets"] = result["outputs"]["front_offsets"]
    native = NativeBindings(worker, device_ids)
    for name, child_deployment, binding in (
        ("hc", hc_qa, hc),
        ("qa", qa_norm, qa),
        ("qkv", window_qkv, qkv),
        ("cache", window_cache, cache),
    ):
        native.add(name, [child_deployment.arguments(binding, child) for child in range(4)])
    for kind in ("hidden", "qr", "query"):
        native.add(kind, [_delivery_arguments(result, child, kind) for child in range(4)])
    result["bindings"] = native
    return result


class Binding(dict):
    """Expose pending fields and ordinary root launch to existing compound callers."""

    @property
    def front(self):
        return self["hc"]

    @property
    def qa(self):
        return self["qa"]

    @property
    def qkv(self):
        return self["qkv"]

    @property
    def cache(self):
        return self["cache"]

    @property
    def compensated(self):
        return self["qkv"]["compensated"]

    @property
    def outputs(self):
        if not hasattr(self, "_output_endpoints"):
            self._output_endpoints = {
                name: {
                    owner: tensor_endpoint(
                        record["tensor"],
                        self["worker"].device_memory(worker_id=record["child"]),
                        child=record["child"],
                        core=record["core"],
                        device_id=record["device_id"],
                    )
                    for owner, record in records.items()
                }
                for name, records in output_bindings(self).items()
            }
        return self._output_endpoints


def output_bindings(binding):
    """Expose original logical owner order and actual physical descriptors."""
    result = {}
    descriptors = dict(binding["qkv"]["outputs"], **binding["outputs"])
    descriptors["rotation"] = binding["qkv"]["outputs"]["rotation"]
    for name, descriptor in descriptors.items():
        if not isinstance(descriptor, dict) or "windows" not in descriptor or name == "hc_frames":
            continue
        if name in ("query", "window"):
            locations = ((owner, owner // 30, owner % 30) for owner in sorted({x for g in FA_GROUPS for x in g}))
        else:
            count = {
                "projected_query": 64,
                "rotation": 64,
                "qr_input": 64,
                "qr_scales": 64,
                "kv_shards": 32,
                "kv_rotation": 32,
                "kv_codes": 40,
                "kv_scales": 40,
                "kv_sum": 40,
            }.get(name, 80)
            locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(count))
        result[name] = {
            owner: dict(
                tensor=descriptor["windows"][child][core],
                child=child,
                core=core,
                device_id=binding["device_ids"][child],
            )
            for owner, child, core in locations
        }
    return result
