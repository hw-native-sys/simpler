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

from .....common.deployment import FA_GROUPS, core_lists, pack_core_list
from .....common.fixed_global_regions import claim
from .....common.host_binding import tensor_endpoint
from .....common.orchestration.native_arguments import NativeBindings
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
    for row in binding["qkv"]["windows"]:
        for tensor in row:
            args.add_tensor(tensor, TensorArgType.INOUT)
    if kind == "hidden":
        args.add_tensor(binding["hc"]["tables"][child], TensorArgType.INPUT)
    elif kind == "qr":
        for row in binding["qa"]["windows"]:
            for tensor in row:
                args.add_tensor(tensor, TensorArgType.INPUT)
        args.add_tensor(binding["qr_table"], TensorArgType.INOUT)
    else:
        args.add_tensor(binding["query_table"], TensorArgType.INOUT)
    group = binding["group_ids"][0 if kind == "qr" else 1]
    for value in (child, group, *binding["device_ids"]):
        args.add_scalar(value)
    rows = binding["qa"]["cores"] if kind == "qr" else (binding["qa"]["cores"][child],)
    if kind == "hidden":
        rows = (*rows, binding["qkv"]["kv_cores"][child])
    for row in rows:
        for word in pack_core_list(row):
            args.add_scalar(word)
    return args


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    global_offset=0,
    group_ids=(2, 4, 7),
    rms_epsilon=1e-20,
    window_rms_epsilon=1e-20,
    qa_cores=None,
    kv_cores=None,
):
    """Prepare original MLA dependencies and native pending delivery storage."""
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    qa_cores = core_lists(qa_cores, 20)
    kv_cores = core_lists(kv_cores, 10, first_core=20)
    if any(set(qa) & set(kv) for qa, kv in zip(qa_cores, kv_cores, strict=True)):
        raise ValueError("MLA QA normalization and KV projection require disjoint Core groups")
    front, qr_gamma = inputs["hc"], inputs["qa_gamma"]
    hc = hc_qa.prepare(
        worker,
        front,
        device_ids=device_ids,
        global_offset=global_offset,
        rms_epsilon=rms_epsilon,
        cores=qa_cores,
        group_id=group_ids[0],
    )
    hc["dependencies"] = tuple(inputs.get("dependencies", ()))
    qa = qa_norm.prepare(
        worker,
        dict(qa=hc["outputs"]["qa"], gamma=qr_gamma),
        device_ids=device_ids,
        publish_bf16=False,
        cores=hc["cores"],
    )
    qkv = window_qkv.prepare(
        worker,
        inputs["qkv"],
        device_ids=device_ids,
        query_cores=tuple(row[:16] for row in hc["cores"]),
        kv_cores=kv_cores,
        group_id=group_ids[2],
        compensated=bool(inputs.get("compensated_wq_b", False)),
    )
    cache = window_cache.prepare(
        worker,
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
    home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor = hc["next_global_offset"]
    for child_binding in (qa, qkv, cache):
        child_binding["next_global_offset"] = cursor
    qr_address, query_address = home + cursor, home + cursor + 640
    claim(
        worker,
        [
            ("MLA QA address directory", qr_address.base, 640),
            ("MLA projected-query address directory", query_address.base, 512),
        ],
    )
    result = Binding(
        worker=worker,
        hc=hc,
        qa=qa,
        qkv=qkv,
        cache=cache,
        device_ids=tuple(device_ids),
        group_ids=tuple(group_ids),
        qr_table=qr_address.tensor((80,), DataType.UINT64),
        query_table=query_address.tensor((64,), DataType.UINT64),
        next_global_offset=cursor + 1152,
        dependencies=tuple(inputs.get("dependencies", ())),
    )
    compact = dict(
        windows=tuple(
            tuple((address + 785792).tensor((32, 512), DataType.BFLOAT16) for address in row)
            for row in qkv["allocations"]
        ),
        device_ids=tuple(device_ids),
        layout="fa_source_owner_order",
        pending=True,
    )
    result["outputs"] = dict(
        hc["outputs"],
        query=compact,
        window=cache["outputs"]["window"],
        rotation=qkv["outputs"]["rotation"]["windows"][0][qkv["query_cores"][0][0]],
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
        front_offsets=dict(residual=0, coefficients=160768),
    )
    for name, shape in (("qr_input", (8, 1280)), ("qr_scales", (8, 40))):
        result["outputs"][name] = dict(
            windows=tuple(
                tuple((address + FIELDS[name][0]).tensor(shape, DataType.UINT8) for address in row)
                for row in qkv["allocations"]
            ),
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
    def next_global_offset(self):
        return self["next_global_offset"]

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
