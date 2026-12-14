# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source Q private wire packing and native deployment."""

import struct
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.common.frontend_plan import FrontendPlan, default_plan
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import Region
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint

from .qa_norm_input import transfers as input_transfers
from .qa_norm_input import validate_source

FIELDS = (
    "header",
    "tasks",
    "segments",
    "source",
    "destination",
    "groups",
    "qr_input",
    "qb_input",
    "qb_weights",
    "qb_scales",
    "projection",
    "rope",
    "sine",
    "cosine",
    "hadamard",
    "had_input",
    "had_output",
    "normalized",
    "records",
    "progress",
)
OFFSETS = FIELDS
GUARD = 0xA5
ARGS_BYTES = 184


def make_inputs(case, spec=None):
    if case not in ("routes_small", "routes_default", "q_small"):
        raise ValueError("unknown frontend case " + case)
    spec = {} if spec is None else spec
    if set(spec) - {"plan", "seed", "quant_mode"}:
        raise ValueError("unknown frontend input field")
    if "plan" in spec:
        plan = FrontendPlan.from_dict(spec["plan"])
    elif case == "routes_default":
        plan = default_plan()
    else:
        plan = default_plan(
            query_count=2,
            qr_width=128,
            heads=1,
            qr_cores=(3, 1, 6),
            qb_cores=(5, 2),
            k_token_owners=(6, 1),
            wk_cores=(6, 2, 4, 0),
            li_receivers=((0, 7), (4, 3)),
            weights_owner=5,
        )
    quant_mode = spec.get("quant_mode", 0)
    if quant_mode not in (0, 1):
        raise ValueError("quant_mode must be 0 or 1")
    seed = spec.get("seed", 20261125)
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid seed")
    return dict(
        plan=plan,
        mode=int(case.startswith("q_")),
        quant_mode=quant_mode,
        seed=seed,
        input_spec=dict(plan=plan.to_dict(), seed=seed, quant_mode=quant_mode),
    )


def core_count(inputs):
    p = inputs["plan"]
    # This executor covers Q arithmetic and four exchanges; weights projection
    # and SUM use the separate eighty-core executable. Count only resident roles.
    roles = [t.core for ts in (p.qr_tasks, p.qb_tasks, p.wk_tasks) for t in ts] + [p.weights_owner]
    return 1 + max(roles + list(p.k_token_owners) + [c for row in p.li_receivers for c in row])


def landing_spans(plan, phase, offset, count):
    """Yield logical offsets, padded destination offsets and contiguous lengths."""
    end = offset + count
    while offset < end:
        if phase == 0:
            boundary = plan.query_count * plan.qr_width
            physical = offset if offset < boundary else 64 * plan.qr_width + offset - boundary
            stop = min(end, boundary) if offset < boundary else end
        elif phase == 1:
            query_bytes = plan.q_width * 2
            query, within = divmod(offset, query_bytes)
            physical = query * 64 * 128 * 2 + within
            stop = min(end, (query + 1) * query_bytes)
        else:
            physical, stop = offset, end
        yield offset, physical, stop - offset
        offset = stop


def pack_initial_states(inputs, cores):
    """Pack logical arrays into the device ABI without computing expected outputs."""
    p = inputs["plan"]
    p.validate()
    q, k, _n = p.query_count, p.qr_width, p.q_width
    exchanges = p.exchanges()
    stride = inputs["phase_stride"]
    members = inputs["members"]
    wp = inputs["weight_payload"]
    ws = inputs["weight_scales"]
    sine = inputs["sine"]
    cosine = inputs["cosine"]
    initial_sources = inputs["sources"]
    states = []
    for c in range(cores):
        qt = []  # Legacy Plan qr_tasks now describe prequantized input placement only.
        bt = []
        for t in p.qb_tasks:
            if t.core == c:
                bt.extend((t.rows, (b, b + 64)) for b in range(t.channels[0], t.channels[1], 64))
        posts = [qi for qi, receivers in enumerate(p.li_receivers) if c in receivers]
        task_bytes = b"".join(struct.pack("<4I", *t.rows, *t.channels) for t in qt)
        task_bytes += b"".join(struct.pack("<4I", *rows, *channels) for rows, channels in bt)
        task_bytes += b"".join(struct.pack("<4I", qi, qi + 1, 0, p.heads) for qi in posts)
        wires = [e.wire(c, members) for e in exchanges]
        header = struct.pack(
            "<14I",
            1,
            inputs["mode"],
            q,
            k,
            p.heads,
            inputs["quant_mode"],
            len(qt),
            len(bt),
            len(posts),
            stride,
            *[len(w) // 16 for w in wires],
        )
        wb = b"".join(wp[b:en].tobytes() for rows, (b, en) in bt)
        sb = b"".join(ws[b:en].tobytes() for rows, (b, en) in bt)
        destination = np.full(4 * stride, GUARD, np.uint8)
        destination[64 : 64 + 64 * k] = 0
        destination[64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
        destination[stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
        record_bytes = np.full(128 + q * p.heads * 68, GUARD, np.uint8)
        initial = dict(
            header=header,
            tasks=task_bytes,
            segments=b"".join(wires),
            source=initial_sources[c].tobytes(),
            destination=destination.tobytes(),
            qb_weights=wb,
            qb_scales=sb,
            sine=sine.tobytes(),
            cosine=cosine.tobytes(),
            hadamard=inputs["hadamard_transpose"].tobytes(),
            records=record_bytes.tobytes(),
            progress=bytes(4),
        )
        states.append(initial)
    return states


NATIVE_FIELDS = (
    "header",
    "tasks",
    "segments",
    "source",
    "destination",
    "qb_weights",
    "qb_scales",
    "sine",
    "cosine",
    "hadamard",
    "records",
    "progress",
)


@dataclass
class Binding:
    arguments: tuple
    fields: dict
    gathers: tuple
    counts: tuple
    placement: tuple
    next_global_offset: int
    inputs: dict
    qr_source: object
    input_dependencies: tuple
    deferred_input: bool
    allocations: tuple

    def launch(self, orch, handles, gather_handles, config, *, dependencies=()):
        if self.deferred_input and not dependencies:
            raise ValueError("QR declared producer stage requires actual TaskHandle dependencies")
        ready = (*dependencies, *self.input_dependencies)
        for stage in range(4):
            if stage:
                invocations = []
                for args in self.arguments[stage]:
                    for dependency in ready:
                        args.add_dep(dependency)
                    invocations.append(args)
                ready = (
                    orch.submit_next_level_group(handles[self.counts[0]], invocations, config, workers=list(range(4))),
                )
            for phase in (0,) if stage == 0 else (1,) if stage == 1 else (2, 3) if stage == 2 else ():
                if phase >= 2 and not self.inputs.get("auxiliary_routes", True):
                    continue
                ready = self.gathers[phase].launch(orch, gather_handles, config, dependencies=ready)
        return ready


def prepare(worker, inputs, *, memories=None, device_ids=(0, 1, 2, 3), global_offset=0x50000000, arena_offset=0x10000):  # noqa: PLR0912
    raw_source = inputs.get("qr_source")
    if "qr_source" in inputs and not isinstance(raw_source, dict):
        raise ValueError("Q requires an explicit QR source")
    kernel_id = inputs.get("kernel_id", 0)
    if type(kernel_id) is not int or not 0 <= kernel_id <= 0xFFFFFFFF:
        raise ValueError("invalid frontend kernel ID")
    gather_kernel_id = inputs.get("gather_kernel_id", 1)
    if type(gather_kernel_id) is not int or not 0 <= gather_kernel_id <= 0xFFFFFFFF:
        raise ValueError("invalid gather kernel ID")
    if raw_source is not None and isinstance(raw_source.get("ready_after_task"), RunHandle):
        raw_source["ready_after_task"].wait()
    devices = tuple(device_ids)
    memories = tuple(memories or (worker.device_memory(worker_id=c) for c in range(4)))
    cores = inputs.get("resident_cores", max(8, core_count(inputs)))
    if cores % 4 or cores > 128:
        raise ValueError("Q resident owners must map evenly to four Devices, at most 128 owners")
    count = cores // 4
    for memory in memories:
        memory.get_base_addr(coreid=count - 1)
    qr_source = None
    if raw_source is not None:
        if inputs["plan"].qr_width != 1280 or inputs["mode"] != 1:
            raise ValueError("QR input requires arithmetic mode and width1280")
        qr_source = validate_source(
            memories, raw_source, inputs["plan"].query_count, members=range(cores), device_ids=devices
        )
    if type(arena_offset) is not int or arena_offset < 0 or arena_offset % 64:
        raise ValueError("Q private arena offset must be nonnegative and 64-byte aligned")
    occupied = {}
    for _owner, endpoint in () if qr_source is None else qr_source["allocations"]:
        window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        start = endpoint.address.base - window.base
        occupied.setdefault((endpoint.child, endpoint.core), []).append((start, start + endpoint.nbytes))
    states = pack_initial_states(inputs, cores)
    sizes = {name: max(128, *(len(initial.get(name, b"")) for initial in states)) for name in NATIVE_FIELDS}
    offsets = {}
    extent = 0
    for name in NATIVE_FIELDS:
        offsets[name] = extent
        extent += (sizes[name] + 63) // 64 * 64
    fields = {}
    arenas = []
    metadata = []
    placement = []
    allocations = []
    uploads = []
    for rank, initial in enumerate(states):
        child, core = rank % 4, rank // 4
        placement.append((child, core, devices[child]))
        start = arena_offset
        for left, right in sorted(occupied.get((child, core), ())):
            if start + extent + 96 <= left:
                break
            if start < right and left < start + extent + 96:
                start = (right + 63) // 64 * 64
        base = memories[child].get_base_addr(coreid=core) + start
        allocations.append(
            dict(owner=rank, child=child, core=core, device=devices[child], address=base.base, bytes=extent + 96)
        )
        payload = bytearray(extent)
        for name in NATIVE_FIELDS:
            raw = initial.get(name, b"")
            payload[offsets[name] : offsets[name] + len(raw)] = raw
            fields[rank, name] = Endpoint(base + offsets[name], sizes[name], child, core, devices[child])
        uploads.append((base, bytes(payload)))
        arenas.append((base.tensor(shapes=(extent,), dtype=DataType.UINT8), child))
        layout = base + extent
        uploads.append((layout, struct.pack("<12Q", *(offsets[name] for name in NATIVE_FIELDS))))
        metadata.append(layout.tensor(shapes=(96,), dtype=DataType.UINT8))
    for address, payload in uploads:
        exchange.upload(worker, address, payload)
    arguments = []
    for stage in range(4):
        by_child = []
        for child in range(4):
            args = TaskArgs()
            for rank in range(child, cores, 4):
                args.add_tensor(arenas[rank][0], TensorArgType.INOUT)
                args.add_tensor(metadata[rank], TensorArgType.INPUT)
            args.add_scalar(count)
            args.add_scalar(stage)
            args.add_scalar(inputs.get("kernel_id", 0))
            by_child.append(args)
        arguments.append(tuple(by_child))
    gathers = []
    members = tuple(range(cores))
    ranks = {owner: rank for rank, owner in enumerate(members)}
    for phase, plan in enumerate(inputs["plan"].exchanges()):
        if phase == 0 and qr_source is not None:
            receivers = tuple(dict.fromkeys(task.core for task in inputs["plan"].qb_tasks))
            transfer_lists = input_transfers(qr_source, receivers, cores, 64, 64 + 64 * 1280)
            regions = []
            for shard in qr_source["shards"]:
                regions.extend(
                    (
                        Region(ranks[shard["owner"]], shard["payload_offset"], shard["payload"]),
                        Region(ranks[shard["owner"]], shard["scale_offset"], shard["scale"]),
                    )
                )
            gather = exchange.prepare_regions(
                worker,
                regions,
                [
                    (
                        ranks[owner],
                        fields[owner, "source"],
                        fields[owner, "destination"],
                        [(ranks[source], a, b, size) for source, a, b, size in transfer_lists[owner]],
                    )
                    for owner in members
                ],
                memories,
                members=cores,
                device_ids=devices,
                global_offset=global_offset,
                local_barriers=True,
                kernel_id=gather_kernel_id,
            )
            global_offset = gather.next_global_offset
            gathers.append(gather)
            continue
        by_receiver = {rank: [] for rank in range(cores)}
        for segment in plan.segments:
            if not segment.count:
                continue
            for logical, physical, size in landing_spans(
                inputs["plan"], phase, segment.destination_offset, segment.count
            ):
                by_receiver[segment.receiver].append(
                    (
                        ranks[segment.source],
                        phase * inputs["phase_stride"]
                        + 64
                        + segment.source_offset
                        + logical
                        - segment.destination_offset,
                        phase * inputs["phase_stride"] + 64 + physical,
                        size,
                    )
                )
        group = dict(
            kind="segments",
            sources=[fields[owner, "source"] for owner in members],
            receivers=[
                (ranks[owner], fields[owner, "source"], fields[owner, "destination"], by_receiver[owner])
                for owner in members
            ],
        )
        gather = exchange.prepare(
            worker,
            [group],
            memories,
            device_ids=devices,
            global_offset=global_offset,
            local_barriers=True,
            kernel_id=gather_kernel_id,
        )
        global_offset = gather.next_global_offset
        gathers.append(gather)
    ready = () if qr_source is None else (qr_source["ready_after_task"],)
    dependencies = tuple(handle for handle in ready if isinstance(handle, TaskHandle))
    deferred = any(type(handle) is int for handle in ready)
    return Binding(
        tuple(arguments),
        fields,
        tuple(gathers),
        (count,) * 4,
        tuple(placement),
        global_offset,
        inputs,
        qr_source,
        dependencies,
        deferred,
        tuple(allocations),
    )
