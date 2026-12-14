# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native LI composition for standalone and resident layer callers."""

from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import CallConfig, TaskHandle
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k_program
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.latent_binding import validate_latent_source
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q_program
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import (
    NATIVE_FIELDS,
    pack_initial_states,
)
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.qa_norm_input import (
    validate_source as validate_qr,
)
from tests.st.wse.host_build_graph.dsv41.operators.weights import program as weights_program
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration import layout as weights_layout
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.deploy import mapping as weight_mapping
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.upstream_input import (
    validate_source as validate_norm,
)

DEFAULT_OFFSETS = dict(q=0x200000, weights=0x800000, k=0xC00000, scan=0xE00000)
DEFAULT_KERNEL_IDS = dict(q=0, gather=1, weights=2, k=3)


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
    return (*fields, ("layout", cursor, 96))


def _k_fields(inputs):
    rows = len(inputs["x"])
    members = tuple(inputs.get("k_members", range(8)))
    owner = inputs.get("k_owner", members[0])
    result = {}
    for rank, member in enumerate(members):
        sizes = [("x", 128 * 64 * 2), ("wk", 128 * 64 * 2), ("partial", 128 * 128 * 4)]
        for name in ("gamma", "sine", "cosine", "ht"):
            sizes.append((name, np.asarray(inputs[name]).nbytes if member == owner else 128))
        for name, size in (
            ("norm", rows * 256),
            ("rope", rows * 256),
            ("output", rows * 256),
            ("cube", rows * 512),
            ("records", rows * 68),
        ):
            sizes.append((name, size if member == owner else 128))
        sizes.extend((("metadata", 128), ("routes", 4 * 8 * 56)))
        cursor = 0
        fields = []
        for name, size in sizes:
            fields.append((name, cursor, size))
            cursor += _aligned(size)
        result[rank] = tuple(fields)
    return result


def _preflight(memories, devices, owners, q_inputs, weight_members, k_inputs, offsets, live):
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
    for owner in range(owners):
        append("q", owner, owner % 4, owner // 4, (("arena_and_layout", 0, extent),))
        for name, relative, size in fields:
            ledger.append(
                dict(
                    stage="q",
                    owner=owner,
                    field=name,
                    child=owner % 4,
                    core=owner // 4,
                    device_id=devices[owner % 4],
                    offset=offsets["q"] + relative,
                    bytes=size,
                )
            )
    for owner in weight_members:
        append("weights", owner, owner % 4, owner // 4, (("arena", 0, weights_layout.ARENA),))
    members = tuple(k_inputs.get("k_members", range(8)))
    for rank, fields in _k_fields(k_inputs).items():
        append("k", members[rank], 0, rank, fields)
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
    k: dict
    k_outputs: dict

    @property
    def outputs(self):
        return {
            "chain_q_records": self.q["queries"],
            "chain_weights": (self.weight,),
            **{"k_pipeline_" + name: (endpoint,) for name, endpoint in self.k_outputs.items()},
        }

    @property
    def placement(self):
        return dict(q=self.q_binding.placement, weights=self.weight_binding.placement, k=self.k_binding.placement)

    def register(self, built, *, build_dir, pto_isa_root=None):
        owned = []

        def keep(value):
            owned.extend(value.values() if isinstance(value, dict) else (value,))
            return value

        try:
            q_handles = keep(built.q.register(self.worker, self.q_binding.counts, kernel_id=self.kernel_ids["q"]))
            counts = set().union(*(plan.counts for plan in self.q_binding.gathers[:2]))
            gathers = keep(built.exchange.register(self.worker, counts, kernel_id=self.kernel_ids["gather"]))
            weight_handle = keep(built.weights.register(self.worker))
            weight_transfers = self.weight_binding.register_transport()
            if weight_transfers is not None:
                keep(weight_transfers)
            k_handles = keep(built.k.register(self.worker, (len(self.k_binding.members),)))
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
        if self.k_binding.deferred_input and not k_dependencies:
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
        return self.k_binding.launch(
            orch,
            registration.k,
            config,
            dependencies=(*ready, *k_dependencies),
            delivery_handles=registration.k_delivery,
            writeback_handles=registration.k_writeback,
        )


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    built,
    offsets=None,
    global_offset=0x50000000,
    device_ids=(0, 1, 2, 3),
    resident_cores=None,
    scope_owners=None,
    build_dir=None,
    pto_isa_root=None,
):
    q_inputs = dict(inputs["q_inputs"])
    qr_source = q_inputs.get("qr_source")
    if "weight_source" in inputs and "input_source" in inputs and inputs["weight_source"] is not inputs["input_source"]:
        raise ValueError("choose one normalized-X source binding")
    weight_source = inputs.get("weight_source", inputs.get("input_source"))
    k_source = inputs.get("k_source")
    chained = qr_source is not None
    if chained and (weight_source is None or k_source is None):
        raise ValueError("resident LI requires QR, normalized-X and K latent sources")
    if not chained and (weight_source is not None or k_source is not None):
        raise ValueError("upstream sources require a QR source")
    _wait_sources(qr_source, weight_source, k_source)
    owners = len(q_inputs["sources"]) if resident_cores is None else resident_cores
    if type(owners) is not int or not 80 <= owners <= 120 or owners % 4:
        raise ValueError("LI requires 80..120 resident identity owners in the selected four-Device model")
    scope_owners = tuple(range(owners)) if scope_owners is None else tuple(scope_owners)
    if scope_owners != tuple(range(owners)) or len(q_inputs["sources"]) != owners:
        raise ValueError("LI source scope must preserve every resident identity owner")
    plan = q_inputs["plan"]
    plan.validate()
    if plan.heads != 32:
        raise ValueError("QLI requires 32 Q heads")
    offsets = DEFAULT_OFFSETS | ({} if offsets is None else dict(offsets))
    if set(offsets) != set(DEFAULT_OFFSETS) or any(
        type(value) is not int or value < 0 or value % 64 for value in offsets.values()
    ):
        raise ValueError("LI offsets must use aligned q/weights/k/scan keys")
    ids = DEFAULT_KERNEL_IDS | inputs.get("kernel_ids", {})
    if (
        set(ids) != set(DEFAULT_KERNEL_IDS)
        or len(set(ids.values())) != 4
        or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in ids.values())
    ):
        raise ValueError("LI kernel role IDs must be distinct nonnegative integers")
    devices = tuple(device_ids)
    memories = tuple(require_die(worker, devices))
    live = []
    if chained:
        validated_qr = validate_qr(memories, qr_source, plan.query_count, members=scope_owners, device_ids=devices)
        validated_norm = validate_norm(worker, weight_source)
        validated_latent_rows = validate_latent_source(k_source, len(inputs["k_inputs"]["x"]))
        live.extend((f"qr[{owner}]", endpoint) for owner, endpoint in validated_qr["allocations"])
        live.extend((f"norm[{rank}]", shard["endpoint"]) for rank, shard in enumerate(validated_norm["shards"]))
        live.extend((f"latent[{row}]", record["endpoint"]) for row, record in enumerate(validated_latent_rows))
    q_inputs.update(resident_cores=owners, auxiliary_routes=False, kernel_id=ids["q"], gather_kernel_id=ids["gather"])
    weight_inputs = dict(fixtures=inputs["weight_inputs"], mode="projection_pipeline")
    for name in ("weight_members", "weight_owner"):
        if name in inputs:
            weight_inputs[name] = inputs[name]
    if chained:
        weight_inputs["input_source"] = weight_source
    k_inputs = dict(inputs["k_inputs"], kernel_id=4)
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
    members, _owner = weight_mapping(weight_inputs)
    if any(owner >= owners for owner in members):
        raise ValueError("weight member outside LI resident scope")
    if any(sum(owner % 4 == child for owner in members) != 20 for child in range(4)):
        raise ValueError("source weights membership requires twenty owners on each Device")
    k_members = tuple(k_inputs.get("k_members", range(8)))
    if (
        len(k_members) != 8
        or len(set(k_members)) != 8
        or any(type(owner) is not int or not 0 <= owner < owners for owner in k_members)
        or k_inputs.get("k_owner", k_members[0]) not in k_members
    ):
        raise ValueError("K requires eight distinct resident ordered members and its member owner")
    frames = _preflight(memories, devices, owners, q_inputs, members, k_inputs, offsets, live)
    q_binding = q_program.prepare(
        worker, q_inputs, memories=memories, device_ids=devices, global_offset=global_offset, arena_offset=offsets["q"]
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
    cursor = weight_binding.binding.next_global_offset
    if weight_binding.transfers is not None:
        cursor = weight_binding.transfers.next_global_offset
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
    )
    query_endpoints = tuple(
        q_binding.fields[receivers[0], "records"].slice(64 + query * plan.heads * 68, plan.heads * 68)
        for query, receivers in enumerate(plan.li_receivers)
    )
    weight_address, weight_size = weight_binding.output_bindings()["weights"][0]
    weight_rank = weight_binding.options["owner"]
    child, core = weight_binding.placement[weight_rank]
    weight = Endpoint(weight_address, weight_size, child, core, devices[child])
    k_outputs = k_binding.outputs
    record = k_outputs["records"]
    k_public = dict(
        owner=k_binding.owner,
        members=list(k_binding.members),
        rows=k_binding.rows,
        endpoint=record,
        row_records=tuple(record.slice(68 * row, 68) for row in range(k_binding.rows)),
    )
    return Binding(
        worker,
        q_binding,
        weight_binding,
        k_binding,
        scope_owners,
        ids,
        offsets,
        k_binding.next_global_offset,
        frames,
        tuple(live),
        dict(
            records={owner: q_binding.fields[owner, "records"] for owner in scope_owners},
            queries=query_endpoints,
            **{f"query_{row}": endpoint for row, endpoint in enumerate(query_endpoints)},
        ),
        tuple(plan.li_receivers),
        weight,
        k_public,
        k_outputs,
    )


def deploy_projections(worker, inputs, **kwargs):
    return prepare(worker, inputs, **kwargs)


def deploy(worker, inputs, **kwargs):
    return deploy_projections(worker, inputs, **kwargs)


def launch_into(orch, binding, registration, config=None, **dependencies):
    return binding.launch_into(orch, registration, config, **dependencies)
