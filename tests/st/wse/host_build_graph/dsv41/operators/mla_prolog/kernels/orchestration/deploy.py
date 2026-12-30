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

from .....common.deployment import FA_GROUPS, allocate_frames, logical_core_rows
from .....common.host_binding import physical_core_words, tensor_endpoint
from .....common.orchestration.native_arguments import NativeBindings
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES, physical_core_id, region_owner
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


def _delivery_arguments(binding, kind):
    args = TaskArgs()
    for values, tag in zip(binding["delivery"][kind], (TensorArgType.INOUT, TensorArgType.INPUT), strict=True):
        for tensor in values:
            args.add_tensor(tensor, tag)
    for tensor in binding["delivery_frames"][kind]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    group = binding["group_ids"][0 if kind == "qr" else 1]
    if kind == "qr":
        default = tuple(physical_core_id(region_owner(shard, i)) for shard in range(4) for i in range(20))
        selected = tuple(core for shard in range(4) for core in binding["qr_cores"][shard])
    else:
        default = tuple(physical_core_id(region_owner(shard, i)) for shard in range(4) for i in range(30))
        selected = tuple(binding["physical_cores"])
    words = () if selected == default else physical_core_words(selected)
    if kind == "hidden" and not binding["delivery"]["hidden"][0]:
        expected_kv = tuple(binding["physical_cores"][region_owner(r % 4, 20 + r // 4)] for r in range(40))
        kv_cores = tuple(binding["qkv"]["kv_cores"])
        if kv_cores != expected_kv:
            words = physical_core_words(selected) + physical_core_words(kv_cores)
    for value in (group, *words):
        args.add_scalar(value)
    return args


def _front_sites(worker, device_ids, core_ids, qa_cores, query_cores, kv_cores):
    physical = tuple(physical_core_id(owner, core_ids) for owner in range(CORES))
    qa = logical_core_rows(qa_cores, 20)
    query = logical_core_rows(tuple(row[:16] for row in qa) if query_cores is None else query_cores, 16)
    kv = logical_core_rows(kv_cores, 10, first_core=20)
    if any(set(a) & set(k) or not set(q) <= set(a) for a, q, k in zip(qa, query, kv, strict=True)):
        raise ValueError("MLA requires Query on QA Cores and disjoint KV Cores")
    qa_cores, query_cores, kv_cores = (
        tuple(tuple(physical[region_owner(shard, k)] for k in row) for shard, row in enumerate(rows))
        for rows in (qa, query, kv)
    )
    child_memories = (worker.device_memory(),)
    return physical, qa_cores, query_cores, kv_cores, child_memories


def _bind_root(result):
    native = NativeBindings(result["worker"], result["device_ids"], core_ids=result["physical_cores"])
    native.add("hc", hc_qa.arguments(result["hc"]))
    native.add("qa", qa_norm.arguments(result["qa"], 0))
    native.add("qkv", window_qkv.arguments(result["qkv"]))
    native.add("cache", window_cache.arguments(result["cache"]))
    for kind in ("hidden", "qr", "query"):
        native.add(kind, _delivery_arguments(result, kind))
    result["bindings"] = native


def delivery_storage(batch, core_ids):
    """Reserve the reusable collective workspaces for a standard MLA placement."""
    memory = batch.worker.device_memory()
    all_cores = tuple(core_ids[region_owner(shard, i)] for shard in range(4) for i in range(30))
    fa_cores = tuple(core_ids[region_owner(shard, i)] for shard in range(4) for i in range(30) if i % 3 != 2)
    q_branch = memory.alloc_local(all_cores, shape=(100352,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, q_branch)
    hidden = memory.alloc_local(all_cores, shape=(4096,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, hidden)
    q_map = dict(zip(all_cores, q_branch, strict=True))
    return {
        "q_branch": q_map,
        "hidden": dict(zip(all_cores, hidden, strict=True)),
        "query": {core: q_map[core] for core in fa_cores},
    }


def prepare(
    batch,
    inputs,
    *,
    device_ids=(0,),
    group_ids=(2, 4, 7),
    rms_epsilon=1e-20,
    window_rms_epsilon=1e-20,
    qa_cores=None,
    query_cores=None,
    kv_cores=None,
    core_ids=None,
):
    """Prepare original MLA dependencies and native pending delivery storage."""
    worker = batch.worker
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    query_layout = tuple(row[:16] for row in logical_core_rows(qa_cores, 20)) if query_cores is None else query_cores
    kv_layout = kv_cores
    physical, qa_cores, query_cores, kv_cores, child_memories = _front_sites(
        worker, device_ids, core_ids, qa_cores, query_cores, kv_cores
    )
    qr_cores = tuple(
        query + tuple(core for core in qa if core not in query) for query, qa in zip(query_cores, qa_cores, strict=True)
    )

    def allocate(rows, size):
        flat, cleanup = allocate_frames(batch, tuple(core for row in rows for core in row), size)
        count = len(rows[0])
        return tuple(flat[i : i + count] for i in range(0, len(flat), count)), cleanup

    front, qr_gamma = inputs["hc"], inputs["qa_gamma"]
    hc_placement = tuple(
        core
        for shard, row in enumerate(qa_cores)
        for core in (*row, *(c for c in physical[region_owner(shard, 0) : region_owner(shard + 1, 0)] if c not in row))
    )
    hc = hc_qa.prepare(
        batch,
        front,
        device_ids=device_ids,
        rms_epsilon=rms_epsilon,
        cores=hc_placement,
        group_id=group_ids[0],
        pending_x=inputs["pending_x"],
    )
    hc["dependencies"] = tuple(inputs.get("dependencies", ()))
    qa = qa_norm.prepare(
        batch,
        dict(qa=hc["outputs"]["qa"], gamma=qr_gamma),
        device_ids=device_ids,
        publish_bf16=False,
        cores=hc_placement,
    )
    graph_inputs = inputs.get("graph_inputs", False)
    qkv = window_qkv.prepare(
        batch,
        inputs["qkv"],
        graph_inputs=graph_inputs,
        device_ids=device_ids,
        query_cores=query_layout,
        kv_cores=kv_layout,
        core_ids=core_ids,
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
        valid_rows=inputs["valid_rows"],
        cores=core_ids,
        compute_cores=tuple(qkv["kv_cores"][shard::4][:8] for shard in range(4)),
    )
    cleanup = hc["cleanup"]
    for child in (qa, qkv, cache):
        cleanup.callback(child["cleanup"].pop_all().close)
    receivers = cache["outputs"]["window"]["cores"]
    compact = dict(cores=receivers, device_ids=tuple(device_ids), layout="fa_source_owner_order", pending=True)
    if graph_inputs:
        # K216 publishes in reticle-interleaved rank order. Attention chooses
        # its source rank even when a reader is placed on a different Core.
        compact["ranks"] = {core: 4 * i + shard for shard, row in enumerate(receivers) for i, core in enumerate(row)}
    else:
        compact_frames, release = allocate(receivers, 32768)
        cleanup.callback(release.pop_all().close)
        views = [{} for _ in receivers]
        for shard, row in enumerate(receivers):
            for core, address in zip(row, compact_frames[shard], strict=True):
                target = batch.view(address.tensor((32, 512), DataType.BFLOAT16), child=0, core=core, address=address)
                batch.output(target)
                views[shard][core] = target
        compact.update(windows=tuple({k: v.tensor for k, v in row.items()} for row in views), operands=views)
    delivery = {}
    delivery_tables = inputs.get("delivery_tables")

    delivery_frames = {}
    q_branch_bytes = 100352
    if delivery_tables is None:
        q_branch_allocs, q_branch_release = allocate((physical,), q_branch_bytes)
        cleanup.callback(q_branch_release.pop_all().close)
        q_branch_addrs = q_branch_allocs[0]
    else:
        q_branch_addrs = tuple(delivery_tables["q_branch"][core] for core in physical)
    q_branch_ws = {}
    for core, address in zip(physical, q_branch_addrs, strict=True):
        tensor = address.tensor((q_branch_bytes,), DataType.UINT8)
        batch.workspace(batch.view(tensor, child=0, core=core, address=address), data=0)
        q_branch_ws[core] = tensor

    def gather(name, sources, targets):
        if name == "qr":
            delivery_frames[name] = tuple(q_branch_ws[core] for row in qr_cores for core in row)
        elif name == "query":
            delivery_frames[name] = tuple(q_branch_ws[core] for core in physical)
        else:
            frame_bytes = 4096
            if delivery_tables is None:
                frames, release = allocate((physical,), frame_bytes)
                cleanup.callback(release.pop_all().close)
                hidden_addrs = frames[0]
            else:
                hidden_addrs = tuple(delivery_tables["hidden"][core] for core in physical)
            workspaces = []
            for core, address in zip(physical, hidden_addrs, strict=True):
                tensor = address.tensor((frame_bytes,), DataType.UINT8)
                batch.workspace(batch.view(tensor, child=0, core=core, address=address), data=0)
                workspaces.append(tensor)
            delivery_frames[name] = tuple(workspaces)
        delivery[name] = (targets, tuple(source.tensor for source in sources))

    def ranked(rows, windows):
        return [windows[r % 4][rows[r % 4][r // 4]] for r in range(4 * len(rows[0]))]

    def sources(stage, field, rows, length):
        result = []
        for rank, base in enumerate(ranked(rows, stage["allocations"])):
            start = base + field
            shard = rank % 4
            child = 0
            result.append(
                batch.view(
                    start.tensor((length,), DataType.UINT8), child=child, core=rows[shard][rank // 4], address=start
                )
            )
        return result

    gather(
        "hidden",
        sources(hc, hc_qa.FIELDS["norm"][0], qa_cores, 1024),
        [x.tensor for x in qkv["activations"]["hidden"]],
    )
    qr_sources = [
        batch.view(
            (base + qa_norm.FIELDS["qr_codes"][0]).tensor((132,), DataType.UINT8),
            child=0,
            core=qa.site(rank)[1],
            address=base + qa_norm.FIELDS["qr_codes"][0],
        )
        for rank, base in enumerate(qa.arenas)
    ]
    gather(
        "qr",
        qr_sources,
        [v.address.tensor((10560,), DataType.UINT8) for v in qkv["activations"]["qr_input"]],
    )
    qkv_query_sources = [
        batch.view(
            (qkv["allocations"][core] + (FIELDS["query"][0] - qkv["prefix"][core])).tensor((8192,), DataType.UINT8),
            child=0,
            core=core,
            address=qkv["allocations"][core] + (FIELDS["query"][0] - qkv["prefix"][core]),
        )
        for core in qkv["query_cores"]
    ]
    gather(
        "query",
        qkv_query_sources,
        () if graph_inputs else ranked(receivers, compact["windows"]),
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
        physical_cores=physical,
        delivery=delivery,
        delivery_frames=delivery_frames,
        dependencies=tuple(inputs.get("dependencies", ())),
    )
    result["outputs"] = dict(
        hc["outputs"],
        query=dict(compact, physical_cores=physical),
        window=dict(cache["outputs"]["window"], physical_cores=physical),
        rotation=dict(endpoints=tuple(qkv["rotations"]), host=inputs["qkv"]["rotation"]),
        projected_query=qkv["outputs"]["query"],
        qr_codes=qa["outputs"]["qr_codes"],
        qa_scales=qa["outputs"]["qr_scales"],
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
        if graph_inputs:
            continue
        operands = {}
        for core, operand in zip(qkv["query_cores"], qkv["activations"][name], strict=True):
            start = operand.address
            operands[core] = batch.view(start.tensor(shape, DataType.UINT8), child=0, core=core, address=start)
        result["outputs"][name] = dict(
            windows=({core: v.tensor for core, v in operands.items()},),
            operands=(operands,),
            cores=(qkv["query_cores"],),
            device_ids=tuple(device_ids),
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    result["hc_frames"] = result["outputs"]["hc_frames"]
    result["front_offsets"] = result["outputs"]["front_offsets"]
    _bind_root(result)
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
            locations = (
                (owner, owner // 30, (binding["physical_cores"][owner]))
                for owner in sorted({x for g in FA_GROUPS for x in g})
            )
        elif len(descriptor["cores"]) == 1:
            locations = ((rank, 0, core) for rank, core in enumerate(descriptor["cores"][0]))
        else:
            count = 32 if name == "kv_shards" else 80
            locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(count))
        result[name] = {
            owner: dict(
                tensor=descriptor["windows"][child][core],
                child=(0),
                core=core,
                device_id=binding["device_ids"][(0)],
            )
            for owner, child, core in locations
        }
    return result


def prepare_context_kv(batch, projection, window, *, device, cores, valid_rows):
    """Only K18 and the cache use the legacy argument format."""
    devices = (device,)
    qkv = window_qkv.prepare(batch, projection, device_ids=devices, core_ids=cores, kv_only=True, group_id=7)
    cache = window_cache.prepare(
        batch,
        dict(window, kv_sum=qkv["outputs"]["kv_sum"], rotation=qkv["outputs"]["kv_rotation"]),
        device_ids=devices,
        cores=cores,
        group_id=4,
        rms_epsilon=1e-20,
        valid_rows=valid_rows,
    )
    bindings = NativeBindings(batch.worker, devices, core_ids=cores)
    bindings.add("history_qkv", window_qkv.arguments(qkv))
    bindings.add("history_cache", window_cache.arguments(cache))
    bindings.seal(batch)
    members = tuple(physical_core_id(region_owner(rank % 4, rank // 4), cores) for rank in range(120))
    memory = batch.worker.device_memory()
    buffers = memory.alloc_local(members, shape=(2048,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, buffers)
    workspace = tuple(
        batch.workspace(base.tensor((base.nbytes,), DataType.UINT8), address=base, child=0, core=core, data=0)
        for core, base in zip(members, buffers, strict=True)
    )
    return dict(bindings=bindings, qkv=qkv, cache=cache, workspace=workspace)
