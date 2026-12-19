# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resident binding of the fixed-source HC -> QR/Q and KV/cache composition.

This is a component chain, not a complete DSv4.1 layer. No numerical intermediate
is copied to the Host or rebuilt on the Host between native operator calls.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from simpler.task_interface import DataType, TaskHandle
from simpler.worker import RunHandle

from .....common import host_binding
from .....common.deployment import FA_GROUPS, core_lists, require_die
from .....common.exchange.native import prepare as prepare_gathers
from .....common.operator_tasks import Pipeline
from .....common.tensor_transfer import Endpoint
from ....hc_qa import program as hc_qa
from ....qa_norm import program as qa_norm
from ....window_cache import program as window_cache
from ....window_qkv import program as window_qkv


@dataclass
class Binding:
    worker: object
    front: object
    qa: object
    qkv: object
    cache: object
    submission: object
    query: dict
    outputs: dict
    compensated: bool
    next_global_offset: int
    input_dependencies: tuple = ()
    deferred_input: bool = False

    def launch(self, orch, config, *, dependencies=()):
        return self.submission.launch(self, orch, config, dependencies)


def _pipeline(program, front, qa, qkv, cache, hidden, qr_input, gathered, metadata, query_mode):  # noqa: PLR0913
    plan = Pipeline(front.device_ids, program)
    plan.transfer(front.resident_transfer)
    plan.retain.extend((front.peers, qkv.peers))
    for child, chip in enumerate(plan.chips):
        chip.cover(metadata[child], write=False)

    # Each allreduce reads partials across the die, then reads reduced stripes from their owners.
    for phase in (0, 1, 2):
        front.add_phase(plan, phase)
        plan.fence()

    plan.fork()
    plan.gather(hidden)
    plan.other()
    front.add_phase(plan, 3)
    plan.join()
    plan.fence()
    front.add_phase(plan, 4)
    plan.fence()
    front.add_phase(plan, 5)

    # The QA and KV branches occupy disjoint Core sets until the full-die output gathers.
    plan.fork()
    qa.add_norm(plan)
    plan.other()
    qkv.add_kv(plan, 0)
    plan.join()
    plan.fence()

    plan.fork()
    for gather in qr_input:
        plan.gather(gather)
    qkv.add_query(plan, query_mode)
    plan.other()
    qkv.add_kv(plan, 1)
    plan.join()
    plan.fence()

    qkv.add_kv(plan, 2)
    cache.add_prepare(plan)
    plan.fence()
    plan.gather(gathered)
    plan.gather(cache.replicas)
    return plan, {mode: program.kernels[mode] for mode in (1, 14, 18, 20, query_mode)}


def norm_source(norm, ready):
    """Describe rank-ordered resident normalized hidden shards for Indexer weights.

    ``norm`` maps each original logical owner to its native Endpoint in original
    rank order. ``ready`` is the actual producer RunHandle or native TaskHandle;
    binding the descriptor neither waits for completion nor moves any payload.
    """
    if not isinstance(ready, (RunHandle, TaskHandle, host_binding.LayerStage)):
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
    if not isinstance(ready, (RunHandle, TaskHandle, host_binding.LayerStage)):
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
    if isinstance(ready, host_binding.LayerStage):
        ready = ready.index
    return dict(shape=[tokens, 1280], scale_shape=[tokens, 40], shards=shards, ready_after_task=ready)


def gather_window_q(worker, query, memories, *, device_ids, workspace_offset, global_offset):
    outputs = {}
    references = {}
    spans_by_owner = {}
    for child in range(4):
        for core in range(30):
            address = memories[child].get_base_addr(coreid=core) + workspace_offset
            references[30 * child + core] = Endpoint(address, 32 * 512 * 2, child, core, device_ids[child])
    for group, members in enumerate(FA_GROUPS):
        token, half = divmod(group, 2)
        spans = [(half * 32 + head, token * 512 * 2, head * 512 * 2, 512 * 2) for head in range(32)]
        for owner in members:
            outputs[owner] = references[owner]
            spans_by_owner[owner] = spans
    sources = tuple(query[owner] if owner < 64 else query[0] for owner in range(120))
    receivers = tuple(
        (owner, reference, reference, spans_by_owner.get(owner, ())) for owner, reference in references.items()
    )
    return outputs, prepare_gathers(
        worker,
        [dict(kind="segments", sources=sources, receivers=receivers)],
        memories,
        device_ids=device_ids,
        global_offset=global_offset,
        local_barriers=False,
    )


def deploy(  # noqa: PLR0913
    worker,
    inputs,
    *,
    built,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    global_offset=160 * 1024 * 1024,
    rms_epsilon=1e-6,
    window_rms_epsilon=1e-20,
    qa_cores=None,
    kv_cores=None,
    graph=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    operands = inputs["front"]
    front_inputs = dict(
        zip(("x", "pre_mix", "fn", "gamma", "scales", "base", "wqa", "wscale"), operands[0], strict=True)
    )
    if inputs.get("resident"):
        expected = {"pre_mix"} if isinstance(front_inputs["x"], dict) else {"x", "pre_mix"}
        if set(inputs["resident"]) != expected or not all(isinstance(v, dict) for v in inputs["resident"].values()):
            raise ValueError("MLA requires one residual source and a resident pre_mix descriptor")
        front_inputs.update(inputs["resident"])
    sources, _ = hc_qa.bind_resident_inputs(front_inputs)
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("MLA composition workspace must be nonnegative and aligned")
    qa_cores = core_lists(qa_cores, 20)
    kv_cores = core_lists(kv_cores, 10, first_core=20)
    if any(set(qa) & set(kv) for qa, kv in zip(qa_cores, kv_cores, strict=True)):
        raise ValueError("MLA QA normalization and KV projection require disjoint Core groups")
    # Each caller reserves six MiB per Core for this composition's private writes.
    writes = [
        (
            f"MLA composition frame Device {device} Core {core}",
            Endpoint(
                memories[child].get_base_addr(coreid=core) + workspace_offset,
                6 * 1024 * 1024,
                child,
                core,
                device,
            ),
        )
        for child, device in enumerate(device_ids)
        for core in range(30)
    ]
    host_binding.validate(
        memories,
        device_ids,
        live=[
            (f"{name}[{rank}]", endpoint)
            for name, endpoints in sources.items()
            for rank, endpoint in enumerate(endpoints)
        ],
        writes=writes,
    )
    front = hc_qa.deploy(
        worker,
        front_inputs,
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        global_offset=global_offset,
        composed=True,
        rms_epsilon=rms_epsilon,
        cores=qa_cores,
    )
    qa = qa_norm.prepare_resident(
        worker,
        operands[1],
        qa_endpoints=front.output_endpoints["qa"],
        device_ids=device_ids,
        workspace_offset=workspace_offset + 1024 * 1024,
        publish_bf16=False,
        cores=qa_cores,
    )
    q, kv, rotation = window_qkv.capture_projection_inputs(inputs["options"])
    qkv = window_qkv.prepare_resident(
        worker,
        dict(**q, **kv, rotation=rotation),
        device_ids=device_ids,
        workspace_offset=workspace_offset + 2 * 1024 * 1024,
        global_offset=front.next_global_offset,
        query_cores=tuple(row[:16] for row in qa_cores),
        kv_cores=kv_cores,
    )
    opts = inputs["options"]
    capture_dir = opts.get("rotated_cache_by_layer", {}).get(str(opts.get("layer")), opts["cache_capture"])
    initial = window_cache.cache_inputs(dict(opts, cache_capture=capture_dir))
    cache = window_cache.prepare_resident(
        worker,
        dict(initial, gamma=window_cache.cache_gamma(opts)),
        resident={
            name: dict(endpoints={rank: qkv.output_endpoints[field][rank] for rank in range(32)}, completion=None)
            for name, field in (("kv_sum", "kv_sum"), ("rotation", "kv_rotation"))
        },
        device_ids=device_ids,
        workspace_offset=workspace_offset + 4 * 1024 * 1024,
        global_offset=qkv.next_global_offset,
        composed=True,
        rms_epsilon=window_rms_epsilon,
        cores=tuple(row[:8] for row in kv_cores),
    )
    cursor = cache.replicas.next_global_offset

    hidden_groups = []
    for rank in range(40):
        target = qkv.input_endpoints["hidden"][rank]
        hidden_groups.append(
            dict(
                kind="rows",
                sources=(
                    target,
                    front.output_endpoints["norm"][2 * rank],
                    front.output_endpoints["norm"][2 * rank + 1],
                ),
                receivers=((0, target, target, (0, 0, 1024, 2048)),),
                rows=1,
                destination_rank=0,
            )
        )
    hidden = prepare_gathers(
        worker, hidden_groups, memories, device_ids=device_ids, global_offset=cursor, local_barriers=False
    )
    cursor = hidden.next_global_offset
    qr_input = []
    for source_name, target_name, width in (("qr_codes", "qr_input", 128), ("qr_scales", "qr_scales", 4)):
        sources = tuple(qa.output_endpoints[source_name][rank] for rank in range(80))
        receivers = tuple(
            (
                rank,
                sources[rank],
                qkv.input_endpoints[target_name][rank] if rank < 64 else sources[rank],
                tuple(width * i for i in range(81)),
            )
            for rank in range(80)
        )
        plan = prepare_gathers(
            worker,
            [dict(kind="rows", sources=sources, receivers=receivers, rows=1, limit=64)],
            memories,
            device_ids=device_ids,
            global_offset=cursor,
            local_barriers=False,
        )
        cursor = plan.next_global_offset
        qr_input.append(plan)
    qr_input = tuple(qr_input)
    query, gathered = gather_window_q(
        worker,
        qkv.output_endpoints["query"],
        memories,
        device_ids=device_ids,
        workspace_offset=workspace_offset + 5 * 1024 * 1024,
        global_offset=cursor,
    )
    cursor = gathered.next_global_offset
    # The private GM range holds only read-only peer tables and gather descriptors.
    start = cache.replicas.next_global_offset
    metadata = tuple(
        (memory.get_base_addr(memory="global") + start).tensor(shapes=(cursor - start,), dtype=DataType.UINT8)
        for memory in memories
    )
    compensated = bool(inputs.get("compensated_wq_b", False))
    outputs = (
        front.output_endpoints
        | qkv.output_endpoints
        | dict(
            query=query,
            projected_query=qkv.output_endpoints["query"],
            window=cache.output_endpoints["window"],
            kv_shards=cache.output_endpoints["shard"],
            qr_codes=qa.output_endpoints["qr_codes"],
            qr_input=qkv.input_endpoints["qr_input"],
            qr_scales=qkv.input_endpoints["qr_scales"],
        )
    )
    plan, kernels = _pipeline(
        built, front, qa, qkv, cache, hidden, qr_input, gathered, metadata, 137 if compensated else 17
    )
    binding = Binding(worker, front, qa, qkv, cache, None, query, outputs, compensated, cursor)
    if graph is None:
        binding.input_dependencies = front.dependencies
        binding.submission = plan.register(binding, worker, kernels)
    else:
        graph.append("front", plan, kernels, dependencies=front.dependencies)
    return binding


def prepare_resident(worker, inputs, **kwargs):
    return deploy(worker, inputs, **kwargs)


def launch(worker, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, config))
