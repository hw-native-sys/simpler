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

from simpler.task_interface import TaskHandle
from simpler.worker import RunHandle

from .....common import host_binding
from .....common.deployment import FA_GROUPS, require_die
from .....common.exchange.native import prepare as prepare_gathers
from .....common.tensor_transfer import Edge, Endpoint
from .....common.tensor_transfer import prepare as prepare_transfers
from ....hc_qa import program as hc_qa
from ....qa_norm import program as qa_norm
from ....window_cache import program as window_cache
from ....window_qkv import program as window_qkv


@dataclass
class Binding:
    front: object
    qa: object
    qkv: object
    cache: object
    hidden: object
    qa_input: object
    qr_input: object
    cache_input: object
    gathered_q: object
    transfer_handles: dict
    gather_handles: dict
    query: dict
    outputs: dict
    compensated: bool
    next_global_offset: int

    def _transfer(self, orch, plan, config, dependencies):
        return plan.launch(orch, self.transfer_handles, config, dependencies=dependencies)

    def hc_qa(self, orch, handles, config, *, dependencies=()):
        norm = self.front.launch_prepare_norm(orch, handles["hc_qa"], config, dependencies=dependencies)
        gathered = self.hidden.launch(orch, self.gather_handles, config, dependencies=(norm,))
        return self.front.launch_finish(orch, handles["hc_qa"], config, dependencies=gathered)

    def run_window_q(self, orch, handles, config, *, dependencies=(), compensated=False):
        qa_ready = self._transfer(orch, self.qa_input, config, dependencies)
        qr_ready = self.qa.launch(orch, handles["qa_norm"], config, dependencies=qa_ready)
        codes = self.qr_input[0].launch(orch, self.gather_handles, config, dependencies=(qr_ready,))
        gathered = self.qr_input[1].launch(orch, self.gather_handles, config, dependencies=codes)
        return self.qkv.launch_query(
            orch, handles["window_qkv"], config, dependencies=gathered, compensated=compensated
        )

    def window_q(self, orch, handles, config, *, dependencies=()):
        return self.run_window_q(orch, handles, config, dependencies=dependencies)

    def window_q_compensated(self, orch, handles, config, *, dependencies=()):
        return self.run_window_q(orch, handles, config, dependencies=dependencies, compensated=True)

    def window_kv(self, orch, handles, config, *, dependencies=()):
        projected = self.qkv.launch_kv(orch, handles["window_qkv"], config, dependencies=dependencies)
        bound = self._transfer(orch, self.cache_input, config, (projected,))
        return self.cache.launch_prepare(orch, handles["window_cache"], config, dependencies=bound)

    def launch(self, orch, handles, config, *, dependencies=()):
        front = self.hc_qa(orch, handles, config, dependencies=dependencies)
        # The two original entries are independent after the fused front entry.
        kv = self.window_kv(orch, handles, config, dependencies=(front,))
        q = (self.window_q_compensated if self.compensated else self.window_q)(
            orch, handles, config, dependencies=(front,)
        )
        query = self.gathered_q.launch(orch, self.gather_handles, config, dependencies=(q,))
        window = self.cache.launch_replicas(orch, config, dependencies=(kv,))
        return (*query, *window)

    def verify_routes(self, worker):
        return [
            plan.verify(worker)
            for plan in (
                *((self.front.resident_transfer,) if self.front.resident_transfer is not None else ()),
                self.hidden,
                self.qa_input,
                *self.qr_input,
                self.cache_input,
                self.gathered_q,
                self.cache.replicas,
            )
        ]


def norm_source(norm, ready):
    """Describe rank-ordered resident normalized hidden shards for Indexer weights.

    ``norm`` maps each original logical owner to its native Endpoint in original
    rank order. ``ready`` is the actual producer RunHandle or native TaskHandle;
    binding the descriptor neither waits for completion nor moves any payload.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("normalized hidden source requires an actual RunHandle or native TaskHandle")
    if not isinstance(norm, Mapping) or len(norm) != 80:
        raise ValueError("normalized hidden source requires eighty rank-ordered Endpoint shards")
    shards = []
    for b, (owner, endpoint) in enumerate(norm.items()):
        if (
            type(owner) is not int
            or owner < 0
            or not isinstance(endpoint, Endpoint)
            or endpoint.nbytes < 8 * 128
            or endpoint.address.base % 2
        ):
            raise ValueError("normalized hidden source requires bounded BF16 [8,64] Endpoint shards")
        shards.append(dict(owner=owner, column=64 * b, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128))
    return dict(shape=[8, 5120], dtype="bf16", shards=shards, completion=ready)


def qr_source(codes, scales, ready):
    """Publish paired Endpoint owners in token, then K128 order.

    Both mappings retain the original logical-owner insertion order. Integer
    source task indices are diagnostic metadata and cannot fence native work.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("QR source requires an actual RunHandle or native TaskHandle")
    if (
        not isinstance(codes, Mapping)
        or not isinstance(scales, Mapping)
        or tuple(codes) != tuple(scales)
        or len(codes) % 10
        or not 10 <= len(codes) <= 80
    ):
        raise ValueError("QR needs ten paired K128 shards per token")
    tokens = len(codes) // 10
    shards = []
    for b, ((owner, code), scale) in enumerate(zip(codes.items(), scales.values(), strict=True)):
        if (
            type(owner) is not int
            or owner < 0
            or not isinstance(code, Endpoint)
            or not isinstance(scale, Endpoint)
            or code.nbytes != 128
            or scale.nbytes != 4
            or (code.child, code.core, code.device_id) != (scale.child, scale.core, scale.device_id)
        ):
            raise ValueError("QR requires paired 128-byte payload and 4-byte scale Endpoints on each owner")
        shards.append(dict(owner=owner, row=b // 10, column=128 * (b % 10), payload=code, scale=scale))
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
        group_base=4,
        local_barriers=True,
    )


def deploy(
    worker,
    inputs,
    *,
    built,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    global_offset=160 * 1024 * 1024,
    rms_epsilon=1e-6,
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
        built_transfers=built["transfers"],
        rms_epsilon=rms_epsilon,
    )
    qa = qa_norm.prepare_resident(
        worker, operands[1], device_ids=device_ids, workspace_offset=workspace_offset + 1024 * 1024
    )
    q, kv, rotation = window_qkv.capture_projection_inputs(inputs["options"])
    qkv = window_qkv.prepare_resident(
        worker,
        dict(**q, **kv, rotation=rotation),
        device_ids=device_ids,
        workspace_offset=workspace_offset + 2 * 1024 * 1024,
        kv_core_offset=20,
        global_offset=front.next_global_offset,
    )
    opts = inputs["options"]
    capture_dir = opts.get("rotated_cache_by_layer", {}).get(str(opts.get("layer")), opts["cache_capture"])
    initial = window_cache.cache_inputs(dict(opts, cache_capture=capture_dir))
    cache = window_cache.prepare_resident(
        worker,
        dict(initial, kv_sum=None, gamma=window_cache.cache_gamma(opts), rotation=rotation),
        device_ids=device_ids,
        workspace_offset=workspace_offset + 4 * 1024 * 1024,
        producer_core_offset=20,
        global_offset=qkv.peers.next_global_offset,
        gather_program=built["exchange"],
    )
    cursor = cache.replicas.next_global_offset

    def connect(edges):
        nonlocal cursor
        plan = prepare_transfers(worker, edges, memories, device_ids=device_ids, global_offset=cursor)
        cursor = plan.next_global_offset
        return plan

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
    qa_input = connect([Edge(front.output_endpoints["qa"][rank], qa.input_endpoints["qa"][rank]) for rank in range(80)])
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
            group_base=4,
            local_barriers=True,
        )
        cursor = plan.next_global_offset
        qr_input.append(plan)
    qr_input = tuple(qr_input)
    cache_input = connect(
        [Edge(qkv.output_endpoints["kv_sum"][rank], cache.input_endpoints["kv_sum"][rank]) for rank in range(32)]
    )
    query, gathered = gather_window_q(
        worker,
        qkv.output_endpoints["query"],
        memories,
        device_ids=device_ids,
        workspace_offset=workspace_offset + 5 * 1024 * 1024,
        global_offset=cursor,
    )
    cursor = gathered.next_global_offset
    counts = set().union(qa_input.counts, cache_input.counts)
    handles = built["transfers"].register(worker, counts)
    gather_counts = set().union(hidden.counts, *(plan.counts for plan in qr_input), gathered.counts)
    gather_handles = built["exchange"].register(worker, gather_counts)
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
    return Binding(
        front,
        qa,
        qkv,
        cache,
        hidden,
        qa_input,
        qr_input,
        cache_input,
        gathered,
        handles,
        gather_handles,
        query,
        outputs,
        bool(inputs.get("compensated_wq_b", False)),
        cursor,
    )


def prepare_resident(worker, inputs, *, reservations=None, **kwargs):
    if reservations is None:
        return deploy(worker, inputs, **kwargs)
    devices = kwargs.get("device_ids", (0, 1, 2, 3))
    reservations.check_devices(devices)
    if "workspace_offset" in kwargs or "global_offset" in kwargs:
        raise ValueError("reserved preparation owns its SRAM and GM offsets")
    base = reservations.reserve(
        "front",
        6 * 1024 * 1024,
        tuple((child, core) for child in range(4) for core in range(30)),
        reason="original MLA Host contract reserves six MiB; internal gaps retained",
    )
    native = deploy(worker, inputs, workspace_offset=base, global_offset=reservations.global_offset, **kwargs)
    outputs = dict(native.outputs)
    for name in ("query", "window"):
        outputs[name] = {
            (*divmod(group, 2), lane): native.outputs[name][owner]
            for group, owners in enumerate(FA_GROUPS)
            for lane, owner in enumerate(owners)
        }
    for name, count in (("rotation", 64), ("x", 80), ("coefficients", 80)):
        outputs[name] = tuple(native.outputs[name][rank] for rank in range(count))
    outputs["window_replicas"] = tuple(native.outputs["window"][owner] for owner in sorted(native.outputs["window"]))
    return reservations.finish(native, outputs)


def launch(worker, handles, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handles, config))
