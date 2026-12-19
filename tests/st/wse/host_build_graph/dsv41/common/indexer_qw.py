# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose independent Indexer projections and supply local scan inputs."""

import hashlib
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import CallConfig, TaskHandle
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import core_lists, require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k_program
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.latent_binding import validate_latent_source
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q_program
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import (
    GUARD,
    NATIVE_FIELDS,
    Q_DIRECT,
    Q_HADAMARD,
    pack_initial_states,
    placement_of,
)
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.qa_norm_input import (
    validate_source as validate_qr,
)
from tests.st.wse.host_build_graph.dsv41.operators.weights import program as weights_program
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration import layout as weights_layout
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.deploy import OWNER as WEIGHT_OWNER
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.deploy import mapping as weight_mapping
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.upstream_input import (
    validate_source as validate_norm,
)

from .exchange import native as exchange
from .frontend_plan import default_plan
from .peer_binding import Region
from .topology import CORES, LI_GROUPS

QW_IDS = dict(q=130, weights=131, gather=120)
KERNEL_IDS = dict(QW_IDS, k=132)
HADAMARD_SCALE = np.float32(1 / np.sqrt(128))


def bf16(values):
    values = np.asarray(values)
    if values.dtype == np.uint16:
        return np.ascontiguousarray(values, dtype="<u2")
    bits = np.asarray(values, dtype="<f4").view("<u4")
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def hadamard(options):
    if "li_hadamard_transpose" in options:
        ht = np.asarray(options["li_hadamard_transpose"])
        if ht.shape != (128, 128) or ht.dtype != np.uint16:
            raise ValueError("li_hadamard_transpose requires BF16 uint16 [128,128]")
        return bf16(ht)
    h = np.ones((1, 1), np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return bf16(h.T)


def index_quant_mode(options):
    """2: direct post-RoPE MXFP4. 0: explicit normalized-Hadamard experiment."""
    return (
        Q_HADAMARD if "li_hadamard_transpose" in options or options.get("index_transform") == "hadamard" else Q_DIRECT
    )


def index_transform_operand(options):
    return hadamard(options) if index_quant_mode(options) == Q_HADAMARD else np.zeros((128, 128), "<u2")


def index_cache_basis(options):
    """Version the on-device representation, independently of page placement."""
    if index_quant_mode(options) == Q_DIRECT:
        return "rope-mxfp4-fused-k-v1" if options.get("index_ratio") == 2 else "rope-mxfp4-rne-v1"
    return "normalized-hadamard-fp4-v1:" + hashlib.sha256(hadamard(options).tobytes()).hexdigest()


def require_index_cache_basis(basis, options):
    expected = index_cache_basis(options)
    if basis != expected:
        raise ValueError(f"index K history must be rebuilt for {expected} (received {basis!r})")


def linked_inputs(inputs, front, options):
    return dict(inputs, qr_source=front["qr_source"], weight_source=front["weight_source"], options=options)


def make_qw_inputs(inputs, cores, *, fused_q=False):
    """Adapt the eight-token Q/W model operands or the standalone logical fixture."""
    chained = "qr_source" in inputs
    if chained != ("weight_source" in inputs):
        raise ValueError("chained Q/W requires both QR and normalized-X bindings")
    plan = default_plan(qr_cores=tuple(range(80)) if chained else None, li_receivers=LI_GROUPS)
    phase_bytes = max(max(e.source_bytes, e.destination_bytes) for e in plan.exchanges())
    stride = ((max(phase_bytes, 64 * (1280 + 40), 8 * 64 * 128 * 2) + 128 + 511) // 512) * 512
    source = np.full((cores, 4 * stride), GUARD, np.uint8)
    source[:, stride + 64 : stride + 64 + 8 * 4096 * 2] = 0
    if not chained:
        qr, scales = (np.asarray(inputs[n]) for n in ("qr", "qs"))
        if qr.shape != (8, 1280) or scales.shape != (8, 40) or qr.dtype != np.uint8 or scales.dtype != np.uint8:
            raise ValueError("standalone Q/W requires prequantized QR [8,1280] and scales [8,40]")
        for task in plan.qr_tasks:
            b, e = task.channels
            for r in range(*task.rows):
                start = 64 + r * 1280 + b
                source[task.core, start : start + e - b] = qr[r, b:e]
                start = 64 + 8 * 1280 + r * 40 + b // 32
                source[task.core, start : start + (e - b) // 32] = scales[r, b // 32 : e // 32]
    cos_sin = np.asarray(inputs["cs"], dtype="<f4").reshape(8, 32, 2)
    sine = np.zeros((64, 64), "<f4")
    cosine = np.zeros_like(sine)
    sine[:8] = np.repeat(cos_sin[:, :, 1], 2, axis=1)
    cosine[:8] = np.repeat(cos_sin[:, :, 0], 2, axis=1)
    options = inputs.get("options", {})
    mode = index_quant_mode(options)
    sine[8, 0] = HADAMARD_SCALE if mode == Q_HADAMARD else 1
    weights, scales = zip(*inputs["qweights"], strict=True)
    q = dict(
        plan=plan,
        mode=1,
        quant_mode=mode,
        phase_stride=stride,
        sources=source,
        weight_payload=np.concatenate(weights),
        weight_scales=np.concatenate(scales),
        sine=sine,
        cosine=cosine,
        hadamard_transpose=index_transform_operand(options),
        fused_q=fused_q,
    )
    if chained:
        q["qr_source"] = inputs["qr_source"]
    x = np.zeros((8, 5120), "<u2") if chained else bf16(inputs["x"])
    w = bf16(inputs["ww"])
    shards = [dict(x=x[:, k : k + 64], w=w[:, k : k + 64].T) for k in range(0, 5120, 64)]
    return dict(q_inputs=q, weight_inputs=shards, weight_source=inputs.get("weight_source"))


def q_arguments(inputs, ids=QW_IDS):
    return dict(
        inputs["q_inputs"],
        kernel_id=ids["q"],
        gather_kernel_id=ids["gather"],
        auxiliary_routes=False,
    )


def weight_arguments(inputs, ids=QW_IDS, *, scope_owners):
    members = tuple(inputs.get("weight_members", scope_owners[:80]))
    if len(members) != 80 or not set(members) <= set(scope_owners):
        raise ValueError("weights require 80 members")
    return dict(
        fixtures=inputs["weight_inputs"],
        mode="projection_pipeline",
        kernel_id=ids["weights"],
        # W places ordered logical participants across all four Devices.
        weight_members=tuple(scope_owners.index(owner) for owner in members),
        weight_owner=scope_owners.index(inputs.get("weight_owner", members[WEIGHT_OWNER])),
        input_source=inputs.get("weight_source"),
        gather_kernel_id=ids["gather"],
    )


SCAN_RECORD_BYTES = 2176


DEFAULT_OFFSETS = dict(q=0x200000, weights=0x800000, k=0xC00000, scan=0xE00000)


def _aligned(value):
    return (value + 63) // 64 * 64


def _wait_sources(qr_source, weight_source, k_source):
    completions = []
    if qr_source is not None:
        completions.append(qr_source.get("ready_after_task"))
    if weight_source is not None:
        completions.append(weight_source.get("completion", weight_source.get("producer_stage")))
    if k_source is not None:
        records = k_source.get("row_records")
        if records is None:
            completions.append(k_source.get("ready_after_task"))
        else:
            completions.extend(record.get("ready_after_task") for record in records)
    waited = []
    for completion in completions:
        if isinstance(completion, RunHandle):
            if not any(completion is previous for previous in waited):
                completion.wait()
                waited.append(completion)
        elif not isinstance(completion, TaskHandle) and not (type(completion) is int and completion >= 0):
            raise TypeError("resident LI inputs require a RunHandle, TaskHandle or diagnostic producer stage")


def _q_fields(inputs, owners):
    states = pack_initial_states(inputs, owners)
    sizes = {name: max(128, *(len(state.get(name, b"")) for state in states)) for name in NATIVE_FIELDS}
    cursor = 0
    fields = []
    for name in NATIVE_FIELDS:
        fields.append((name, cursor, sizes[name]))
        cursor += _aligned(sizes[name])
    return (*fields, ("layout", cursor, 8 * len(NATIVE_FIELDS)))


def _k_fields(inputs):
    from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.deploy import (  # noqa: PLC0415
        pipeline_field_sizes,
    )

    members = tuple(inputs.get("k_members", range(8)))
    owner = inputs.get("k_owner", members[0])
    result = {}
    for rank, member in enumerate(members):
        cursor = 0
        fields = []
        for name, size in pipeline_field_sizes(inputs, member=member, owner=owner, rows=len(inputs["x"])):
            fields.append((name, cursor, size))
            cursor += _aligned(size)
        result[rank] = tuple(fields)
    return result


def _preflight(memories, devices, owners, q_inputs, weight_members, k_inputs, offsets, live, q_cores, k_cores):
    writes = []
    ledger = []

    def append(stage, owner, child, core, fields):
        window = memories[child].get_base_addr(coreid=core)
        for name, relative, size in fields:
            endpoint = Endpoint(window + offsets[stage] + relative, size, child, core, devices[child])
            writes.append((f"{stage}.{owner}.{name}", endpoint))
            ledger.append(
                dict(
                    stage=stage,
                    owner=owner,
                    field=name,
                    child=child,
                    core=core,
                    device_id=devices[child],
                    offset=offsets[stage] + relative,
                    bytes=size,
                )
            )

    fields = _q_fields(q_inputs, owners)
    extent = fields[-1][1] + fields[-1][2]
    for owner, slot in enumerate(q_inputs["scope_owners"]):
        child, block = placement_of(slot, owners)
        core = q_cores[child][block]
        append("q", owner, child, core, (("arena_and_layout", 0, extent),))
        for name, relative, size in fields:
            ledger.append(
                dict(
                    stage="q",
                    owner=owner,
                    field=name,
                    child=child,
                    core=core,
                    device_id=devices[child],
                    offset=offsets["q"] + relative,
                    bytes=size,
                )
            )
    for owner in weight_members:
        append("weights", owner, owner % 4, owner // 4, (("arena", 0, weights_layout.ARENA),))
    if k_inputs is not None:
        members = tuple(k_inputs.get("k_members", range(8)))
        for rank, fields in _k_fields(k_inputs).items():
            append("k", members[rank], 0, k_cores[0][rank], fields)
    host_binding.validate(memories, devices, live=live, writes=writes)
    for left, (left_name, left_endpoint) in enumerate(writes):
        for right_name, right_endpoint in writes[left + 1 :]:
            if (left_endpoint.child, left_endpoint.core) != (right_endpoint.child, right_endpoint.core):
                continue
            if max(left_endpoint.address.base, right_endpoint.address.base) < min(
                left_endpoint.address.base + left_endpoint.nbytes, right_endpoint.address.base + right_endpoint.nbytes
            ):
                raise ValueError(f"LI writable fields overlap: {left_name} and {right_name}")
    return tuple(ledger)


def _task_dependencies(values, name):
    values = tuple(values)
    if any(not isinstance(value, TaskHandle) for value in values):
        raise TypeError(name + " must contain actual native TaskHandles")
    return values


@dataclass
class Registrations:
    worker: object
    q: dict
    gathers: dict
    weights: object
    weight_transfers: object
    k: dict
    k_delivery: dict
    k_writeback: dict
    owned: list = field(default_factory=list)
    retired: bool = False

    @property
    def ledger(self):
        roles = dict(
            q=self.q,
            gathers=self.gathers,
            weights=self.weights,
            weight_transfers=self.weight_transfers,
            k=self.k,
            k_delivery=self.k_delivery,
            k_writeback=self.k_writeback,
        )
        return tuple(
            dict(role=role, count=count, handle=repr(handle))
            for role, value in roles.items()
            if value is not None
            for count, handle in (value.items() if isinstance(value, dict) else ((None, value),))
        )

    def retire(self, completion):
        """Retire this registration lease after its real successful run fence."""
        if self.retired:
            raise RuntimeError("LI registration lease is already retired")
        if not isinstance(completion, RunHandle):
            raise TypeError("LI retirement requires the real Worker RunHandle")
        completion.wait()
        for handle in reversed(self.owned):
            self.worker.unregister(handle)
        self.retired = True


@dataclass
class Binding:
    worker: object
    q_binding: object
    weight_binding: object
    k_binding: object
    owners: tuple
    kernel_ids: dict
    offsets: dict
    next_global_offset: int
    frames: tuple
    source_endpoints: tuple
    q: dict
    q_receivers: tuple
    weight: Endpoint
    weight_rank: int

    @property
    def placement(self):
        return dict(
            q=self.q_binding.placement,
            weights=self.weight_binding.placement,
            k=self.k_binding.placement if self.k_binding is not None else (),
        )

    def register(self, built, *, build_dir, pto_isa_root=None):
        owned = []

        def keep(value):
            owned.extend(value.values() if isinstance(value, dict) else (value,))
            return value

        try:
            q_handles = keep(built.q.register(self.worker, self.q_binding.counts, kernel_id=self.kernel_ids["q"]))
            counts = set().union(*(plan.counts for plan in self.q_binding.gathers))
            gathers = keep(built.exchange.register(self.worker, counts, kernel_id=self.kernel_ids["gather"]))
            weight_handle = keep(built.weights.register(self.worker, kernel_id=self.kernel_ids["weights"]))
            weight_transfers = self.weight_binding.register_transport()
            if weight_transfers is not None:
                keep(weight_transfers)
            k_handles, delivery, writeback = {}, {}, {}
            if self.k_binding is not None:
                k_handles = keep(
                    built.k.register(self.worker, (len(self.k_binding.members),), kernel_id=self.kernel_ids["k"])
                )
                delivery, writeback = self.k_binding.register_transport(
                    self.worker, build_dir=build_dir, pto_isa_root=pto_isa_root
                )
                keep(delivery)
                keep(writeback)
        except BaseException:
            for handle in reversed(owned):
                self.worker.unregister(handle)
            raise
        return Registrations(
            self.worker, q_handles, gathers, weight_handle, weight_transfers, k_handles, delivery, writeback, owned
        )

    def launch_into(
        self,
        orch,
        registration,
        config=None,
        *,
        dependencies=(),
        qr_dependencies=(),
        weight_dependencies=(),
        k_dependencies=(),
    ):
        """Append Q, Weights and K with their own real producer dependencies."""
        if registration.worker is not self.worker or registration.retired:
            raise ValueError("LI needs a live registration lease owned by the same Worker")
        config = config or CallConfig()
        dependencies = _task_dependencies(dependencies, "dependencies")
        qr_dependencies = _task_dependencies(qr_dependencies, "qr_dependencies")
        weight_dependencies = _task_dependencies(weight_dependencies, "weight_dependencies")
        k_dependencies = _task_dependencies(k_dependencies, "k_dependencies")
        if self.q_binding.deferred_input and not qr_dependencies:
            raise ValueError("diagnostic QR stage requires actual QR producer TaskHandles")
        if self.weight_binding.deferred_input and not weight_dependencies:
            raise ValueError("diagnostic weights stage requires actual norm producer TaskHandles")
        if self.k_binding is not None and self.k_binding.deferred_input and not k_dependencies:
            raise ValueError("diagnostic K stage requires actual latent producer TaskHandles")
        ready = self.q_binding.launch(
            orch, registration.q, registration.gathers, config, dependencies=(*dependencies, *qr_dependencies)
        )
        ready = self.weight_binding.launch_into(
            orch,
            registration.weights,
            config,
            dependencies=ready,
            producer_dependencies=weight_dependencies,
            transfer_handles=registration.weight_transfers,
        )
        if self.k_binding is None:
            return ready
        return self.k_binding.launch(
            orch,
            registration.k,
            config,
            dependencies=(*ready, *k_dependencies),
            delivery_handles=registration.k_delivery,
            writeback_handles=registration.k_writeback,
        )


def prepare(  # noqa: PLR0912, PLR0913
    worker,
    inputs,
    *,
    built,
    offsets=None,
    global_offset=0x50000000,
    device_ids=(0, 1, 2, 3),
    resident_cores=None,
    scope_owners=None,
    q_placement=None,
    k_placement=None,
    build_dir=None,
    pto_isa_root=None,
):
    with_k = "k_inputs" in inputs
    if with_k and built.k is None:
        raise ValueError("Indexer K inputs need a pipeline build")
    roles = KERNEL_IDS if with_k else QW_IDS
    ids = roles | inputs.get("kernel_ids", {})
    if (
        set(ids) != set(roles)
        or len(set(ids.values())) != len(roles)
        or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in ids.values())
    ):
        raise ValueError("Indexer kernel role IDs must be distinct nonnegative integers")
    q_inputs = q_arguments(inputs, ids)
    qr_source = q_inputs.get("qr_source")
    weight_source = inputs.get("weight_source")
    k_source = inputs.get("k_source")
    chained = qr_source is not None
    if chained != (weight_source is not None) or (with_k and chained) != (k_source is not None):
        raise ValueError("resident Indexer inputs require QR, normalized-X and any K latent source together")
    _wait_sources(qr_source, weight_source, k_source)
    owners = len(q_inputs["sources"]) if resident_cores is None else resident_cores
    if type(owners) is not int or not 80 <= owners <= 120 or owners % 4:
        raise ValueError("Indexer requires 80..120 resident owners in the selected four-Device model")
    scope_owners = tuple(range(owners)) if scope_owners is None else tuple(scope_owners)
    if (
        len(scope_owners) != owners
        or any(type(owner) is not int for owner in scope_owners)
        or set(scope_owners) != set(range(owners))
        or len(q_inputs["sources"]) != owners
    ):
        raise ValueError("Indexer block owners must be a complete permutation of resident cores")
    q_inputs["scope_owners"] = scope_owners
    plan = q_inputs["plan"]
    plan.validate()
    if plan.heads != 32:
        raise ValueError("QLI requires 32 Q heads")
    offsets = DEFAULT_OFFSETS | ({} if offsets is None else dict(offsets))
    if set(offsets) != set(DEFAULT_OFFSETS) or any(
        type(value) is not int or value < 0 or value % 64 for value in offsets.values()
    ):
        raise ValueError("LI offsets must use aligned q/weights/k/scan keys")
    devices = tuple(device_ids)
    memories = tuple(require_die(worker, devices))
    live = []
    if chained:
        validated_qr = validate_qr(memories, qr_source, plan.query_count, members=scope_owners, device_ids=devices)
        validated_norm = validate_norm(worker, weight_source)
        validated_latent_rows = validate_latent_source(k_source, len(inputs["k_inputs"]["x"])) if with_k else ()
        live.extend((f"qr[{owner}]", endpoint) for owner, endpoint in validated_qr["allocations"])
        live.extend((f"norm[{rank}]", shard["endpoint"]) for rank, shard in enumerate(validated_norm["shards"]))
        live.extend((f"latent[{row}]", record["endpoint"]) for row, record in enumerate(validated_latent_rows))
    q_inputs["resident_cores"] = owners
    weight_inputs = weight_arguments(inputs, ids, scope_owners=scope_owners)
    weight_inputs["resident_cores"] = owners
    k_inputs = None
    if with_k:
        k_inputs = dict(inputs["k_inputs"], resident_cores=owners, kernel_id=ids["k"], gather_kernel_id=ids["gather"])
        for name in ("k_members", "k_owner"):
            if name in inputs:
                k_inputs[name] = inputs[name]
        if chained:
            k_inputs["latent_source"] = k_source
        for name, value in (k_inputs.get("index_cache") or {}).items():
            if isinstance(value, dict):
                live.extend(
                    (f"index_cache.{name}[{owner}]", endpoint) for owner, endpoint in value.get("endpoints", {}).items()
                )
        k_members = tuple(k_inputs.get("k_members", range(8)))
        if (
            len(k_members) != 8
            or len(set(k_members)) != 8
            or any(type(owner) is not int or not 0 <= owner < owners for owner in k_members)
            or k_inputs.get("k_owner", k_members[0]) not in k_members
        ):
            raise ValueError("K requires eight distinct resident ordered members and its member owner")
    members, weight_rank = weight_mapping(weight_inputs)
    if any(owner >= owners for owner in members):
        raise ValueError("weight member outside LI resident scope")
    if any(sum(owner % 4 == child for owner in members) != 20 for child in range(4)):
        raise ValueError("source weights membership requires twenty owners on each Device")
    q_cores = core_lists(q_placement, owners // 4)
    k_cores = core_lists(k_placement, (8 if with_k else 0, 0, 0, 0))
    frames = _preflight(memories, devices, owners, q_inputs, members, k_inputs, offsets, live, q_cores, k_cores)
    q_binding = q_program.prepare(
        worker,
        q_inputs,
        placement=q_cores,
        memories=memories,
        device_ids=devices,
        global_offset=global_offset,
        arena_offset=offsets["q"],
    )
    weight_binding = weights_program.prepare(
        worker,
        weight_inputs,
        device_ids=devices,
        global_offset=q_binding.next_global_offset,
        arena_offset=offsets["weights"],
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
    )
    cursor = weight_binding.next_global_offset
    k_binding = None
    if with_k:
        protected = [endpoint for _name, endpoint in live]
        protected.extend(q_binding.fields.values())
        protected.extend(
            Endpoint(address, weights_layout.ARENA, child, core, devices[child])
            for address, (child, core) in zip(weight_binding.addresses, weight_binding.placement, strict=True)
        )
        k_binding = k_program.prepare(
            worker,
            k_inputs,
            memories=memories,
            device_ids=devices,
            global_offset=cursor,
            workspace_offset=offsets["k"],
            live_endpoints=protected,
            placement=k_cores,
        )
        cursor = k_binding.next_global_offset
    query_endpoints = tuple(
        q_binding.fields[receivers[0], "records"].slice(64 + query * plan.heads * 68, plan.heads * 68)
        for query, receivers in enumerate(plan.li_receivers)
    )
    return Binding(
        worker,
        q_binding,
        weight_binding,
        k_binding,
        scope_owners,
        ids,
        offsets,
        cursor,
        frames,
        tuple(live),
        dict(
            records={rank: q_binding.fields[rank, "records"] for rank in range(owners)},
            queries=query_endpoints,
            **{f"query_{row}": endpoint for row, endpoint in enumerate(query_endpoints)},
        ),
        tuple(plan.li_receivers),
        weight_binding.weight,
        weight_rank,
    )


def _owners(groups):
    tokens = {owner: (token, stripe) for token, group in enumerate(groups) for stripe, owner in enumerate(group)}
    if (
        len(groups) != 8
        or any(not group for group in groups)
        or set(tokens) != set(range(CORES))
        or sum(map(len, groups)) != CORES
    ):
        raise ValueError("scan groups must partition 120 owners into eight nonempty token groups")
    return tuple(tokens[owner] for owner in range(CORES))


def local_scan_q(records, groups=LI_GROUPS):
    """Expose the one live token row on every logical owner without moving payloads."""
    return tuple(
        records[token, stripe].slice(token * SCAN_RECORD_BYTES, SCAN_RECORD_BYTES) for token, stripe in _owners(groups)
    )


def local_scan_weights(weights, groups=LI_GROUPS):
    return tuple(weights[key] for key in _owners(groups))


def prepare_scan(
    worker,
    projection,
    memories,
    *,
    device_ids,
    global_offset,
    scan_offset=39 * 1024**2,
    groups=LI_GROUPS,
    q_receivers=None,
):
    """Gather one BF16 row per owner, including only missing L20 Q records."""
    groups = tuple(map(tuple, groups))
    if projection.worker is not worker or len(projection.owners) != CORES or projection.weight.nbytes != 512:
        raise ValueError("scan requires resident Q and one BF16 [8,32] weight producer")
    if q_receivers is None:
        q_receivers = groups
    if tuple(map(tuple, q_receivers)) != projection.q_receivers or len(q_receivers) != 8:
        raise ValueError("scan Q receivers must match the Q projection")
    source = projection.weight

    # Segment coordinates are relative to the actual SRAM window of each physical member.
    def offset(endpoint):
        return endpoint.address.base - memories[endpoint.child].get_base_addr(coreid=endpoint.core).base

    member = projection.weight_rank
    regions = [Region(member, offset(source), source)]
    supplied = set()
    queries, weights, receivers = {}, {}, []
    live = [("weight", source), *projection.source_endpoints]
    writes = []
    for owner, (token, stripe) in enumerate(_owners(groups)):
        child, core, _ = projection.q_binding.placement[owner]
        record = projection.q["records"][owner]
        if (record.child, record.core, record.device_id) != (child, core, device_ids[child]):
            raise ValueError("scan Q must be local to its placed scan owner")
        query = record.slice(64, 8 * SCAN_RECORD_BYTES)
        window = memories[child].get_base_addr(coreid=core)
        weight = Endpoint(window + scan_offset, 64, child, core, device_ids[child])
        queries[token, stripe] = query
        weights[token, stripe] = weight
        live.append((f"query[{owner}]", query))
        writes.append((f"weight[{owner}]", weight))
        destination = weight
        spans = []
        if owner not in q_receivers[token]:
            root = q_receivers[token][0]
            row = projection.q["queries"][token]
            if token not in supplied:
                regions.append(Region(root, offset(row), row))
                supplied.add(token)
            target = query.slice(token * SCAN_RECORD_BYTES, SCAN_RECORD_BYTES)
            # One segment list can write two disjoint intervals. The gap has no segment.
            start = min(offset(target), scan_offset)
            stop = max(offset(target) + target.nbytes, scan_offset + 64)
            destination = Endpoint(window + start, stop - start, child, core, device_ids[child])
            spans.append((root, offset(row), offset(target) - start, SCAN_RECORD_BYTES))
        spans.append((member, offset(source) + token * 64, scan_offset - offset(destination), 64))
        receivers.append((owner, record, destination, tuple(spans)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    plan = exchange.prepare_regions(
        worker,
        regions,
        receivers,
        memories,
        members=CORES,
        device_ids=device_ids,
        global_offset=global_offset,
        kernel_id=projection.kernel_ids["gather"],
    )
    return dict(scan_q=queries, scan_weights=weights, query_rows=8), plan


def scan_inputs(binding, projection, *, built, name="scan_inputs", q_receivers=None):
    """Deliver scan inputs after the actual projected outputs are ready."""
    binding.completion.wait()
    memories = require_die(binding.worker, binding.device_ids)
    scan, plan = prepare_scan(
        binding.worker,
        projection,
        memories,
        device_ids=binding.device_ids,
        global_offset=binding.next_global_offset,
        scan_offset=binding.offset("scan", 39 * 1024**2),
        q_receivers=q_receivers,
    )
    handles = built.exchange.register(binding.worker, plan.counts, kernel_id=plan.kernel_id)
    config = binding.config_for(name)
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: plan.launch(orch, handles, config)),
        registrations=tuple(handles.values()),
    )
    binding.stages[name] = plan
    binding.next_global_offset = plan.next_global_offset
    return scan
