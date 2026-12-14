# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original K slicing, ordered local SUM, resident input delivery and cache publication."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.index_cache_binding import index_record_edges, index_target_addresses
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import prepare_peers as bind_peers
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Edge, Endpoint

from .latent_binding import validate_latent_source

POST_NAMES = (
    "reduced",
    "gamma",
    "sine",
    "cosine",
    "ht",
    "norm",
    "rope",
    "output",
    "cube",
    "records",
    "payload",
    "scales",
)
PIPE_NAMES = ("x", "wk", "partial", "gamma", "sine", "cosine", "ht", "norm", "rope", "output", "cube", "records")


@dataclass
class Binding:
    arguments: object
    fields: dict
    peers: object
    pipeline: bool
    members: tuple
    owner: int
    device_ids: tuple
    next_global_offset: int
    delivery: object
    writeback: object
    input_dependencies: tuple
    deferred_input: bool
    rows: int
    diagnostics: bool

    @property
    def placement(self):
        return {member: (0, rank, self.device_ids[0]) for rank, member in enumerate(self.members)}

    @property
    def outputs(self):
        rank = self.members.index(self.owner)
        if self.pipeline:
            return {
                name: self.fields[rank, name].slice(
                    0, self.rows * (68 if name == "records" else 128 * (4 if name == "partial" else 2))
                )
                for name in ("partial", "rope", "output", "records")
            }
        return {
            name: self.fields[rank, name] for name in POST_NAMES if self.diagnostics or name not in ("norm", "cube")
        }

    def launch(self, orch, handles, config, *, dependencies=(), delivery_handles=None, writeback_handles=None):
        if self.deferred_input and not dependencies:
            raise ValueError("K latent stage readiness requires actual producer TaskHandle dependencies")
        ready = (*dependencies, *self.input_dependencies)
        if self.delivery is not None:
            if delivery_handles is None:
                raise ValueError("resident K input requires registered common transfer handles")
            ready = self.delivery.launch(orch, delivery_handles, config, dependencies=ready)
        for dependency in ready:
            self.arguments.add_dep(dependency)
        completed = (orch.submit_next_level(handles[len(self.members)], self.arguments, config, worker=0),)
        if self.writeback is not None:
            if self.writeback.counts and writeback_handles is None:
                raise ValueError("foreign cache publication requires common writeback handles")
            return self.writeback.launch(orch, writeback_handles or {}, config, dependencies=completed)
        return completed

    def register_transport(self, worker, *, build_dir, pto_isa_root=None):
        """Compile/register required common transport before the Worker becomes busy."""
        build_dir = Path(build_dir)
        delivery = {}
        writeback = {}
        if self.delivery is not None:
            delivery = tensor_transfer.build(build_dir=build_dir / "delivery", pto_isa_root=pto_isa_root).register(
                worker, self.delivery.counts
            )
        if self.writeback is not None and self.writeback.counts:
            writeback = tensor_transfer.build(build_dir=build_dir / "writeback", pto_isa_root=pto_isa_root).register(
                worker, self.writeback.counts
            )
        return delivery, writeback


def prepare(  # noqa: PLR0912,PLR0913,PLR0915
    worker,
    inputs,
    *,
    memories=None,
    device_ids=(0, 1, 2, 3),
    global_offset=0x60000000,
    workspace_offset=0x10000,
    live_endpoints=(),
):
    devices = tuple(device_ids)
    pipeline = "wk" in inputs
    members = tuple(inputs.get("k_members", range(8))) if pipeline else (0,)
    owner = inputs.get("k_owner", members[0])
    if pipeline and (
        len(members) != 8
        or len(set(members)) != 8
        or any(type(member) is not int or not 0 <= member < 120 for member in members)
        or owner not in members
    ):
        raise ValueError("K requires eight ordered distinct logical members and one member owner")
    x_shape = np.asarray(inputs["x"]).shape if pipeline else ()
    rows = x_shape[0] if len(x_shape) == 2 else 0 if pipeline else 3
    if pipeline and not 1 <= rows <= 8:
        raise ValueError("K pipeline requires 1..8 rows")
    mode = inputs.get("quant_mode", 0)
    if mode not in (0, 1):
        raise ValueError("invalid K quantization mode")
    required = dict(gamma=((128,), "<u2"), sine=((rows, 64), "<f4"), cosine=((rows, 64), "<f4"), ht=((128, 128), "<u2"))
    if not pipeline:
        required["reduced"] = ((3, 128), "<f4")
    else:
        required.update(x=((rows, 512), "<u2"), wk=((128, 512), "<u2"))
    for name, (shape, dtype) in required.items():
        if name not in inputs:
            raise ValueError("missing required K input: " + name)
        value = np.asarray(inputs[name])
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError("invalid K input shape or dtype: " + name)
        finite = (value.astype(np.uint32) << 16).view(np.float32) if dtype == "<u2" else value
        if not np.isfinite(finite).all():
            raise ValueError("nonfinite K input: " + name)
    external = inputs.get("input_bindings")
    latent = inputs.get("latent_source")
    if external is not None and latent is not None:
        raise ValueError("choose K input_bindings or latent_source")
    if external is not None and set(external) != set(members):
        raise ValueError("external K input bindings must cover exactly the ordered members")
    source_records = validate_latent_source(latent, rows) if latent is not None else None
    for record in source_records or ():
        if isinstance(record["ready_after_task"], RunHandle):
            record["ready_after_task"].wait()
    memories = tuple(memories or (worker.device_memory(worker_id=child) for child in range(4)))
    if type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("K workspace_offset must be nonnegative and 64-byte aligned")
    if len(memories) != 4 or len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("K requires four distinct actual Device memory views")
    protected = [*live_endpoints, *(record["endpoint"] for record in source_records or ())]
    protected.extend((external or {}).values())
    for value in (inputs.get("index_cache") or {}).values():
        if isinstance(value, dict):
            protected.extend(value.get("endpoints", {}).values())
    windows = {}

    def validate_endpoint(endpoint):
        if not isinstance(endpoint, Endpoint) or endpoint.device_id != devices[endpoint.child]:
            raise ValueError("K endpoint physical Device differs from its child binding")
        location = endpoint.child, endpoint.core
        if location not in windows:
            windows[location] = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        window = windows[location]
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError("K endpoint exceeds its actual Core application SRAM")

    for endpoint in protected:
        validate_endpoint(endpoint)
    fields = {}
    cursor = {rank: workspace_offset for rank in range(len(members))}
    edges = []
    uploads = []

    def allocate(rank, name, size, payload=None):
        if (rank, name) in fields:
            endpoint = fields[rank, name]
            if endpoint.nbytes != size:
                raise ValueError("K field preflight and binding sizes differ")
            return endpoint
        offset = cursor[rank]
        cursor[rank] += (size + 63) // 64 * 64
        address = memories[0].get_base_addr(coreid=rank) + offset
        endpoint = Endpoint(address, size, 0, rank, devices[0])
        validate_endpoint(endpoint)
        for source in protected:
            if (source.child, source.core) == (endpoint.child, endpoint.core) and max(
                source.address.base, endpoint.address.base
            ) < min(source.address.base + source.nbytes, endpoint.address.base + endpoint.nbytes):
                raise ValueError("K workspace overlaps a live resident Endpoint; choose a disjoint workspace_offset")
        fields[rank, name] = endpoint
        uploads.append((address, bytes(size) if payload is None else payload))
        return endpoint

    for rank, source_owner in enumerate(members):
        if pipeline:
            x = np.asarray(inputs["x"])
            wk = np.asarray(inputs["wk"])
            if (
                x.shape != (rows, 512)
                or wk.shape != (128, 512)
                or x.dtype != np.dtype("<u2")
                or wk.dtype != np.dtype("<u2")
            ):
                raise ValueError("K pipeline requires BF16 X[rows,512] and WK[128,512]")
            padded = np.pad(x[:, rank * 64 : (rank + 1) * 64], ((0, 128 - rows), (0, 0)))
            target = allocate(
                rank, "x", 128 * 64 * 2, None if external is not None or latent is not None else padded.tobytes()
            )
            if external is not None:
                source = external[source_owner]
                if not isinstance(source, Endpoint) or source.nbytes != target.nbytes:
                    raise ValueError("K external X must bind a complete padded native Endpoint")
                edges.append(Edge(source, target))
            if source_records is not None:
                for row, record in enumerate(source_records):
                    edges.append(Edge(record["endpoint"].slice(128 * rank, 128), target.slice(128 * row, 128)))
            allocate(rank, "wk", 128 * 64 * 2, np.ascontiguousarray(wk[:, rank * 64 : (rank + 1) * 64]).tobytes())
            allocate(rank, "partial", 128 * 128 * 4)
        else:
            allocate(rank, "reduced", 3 * 128 * 4, np.asarray(inputs["reduced"], "<f4").tobytes())
        for name in ("gamma", "sine", "cosine", "ht"):
            value = np.ascontiguousarray(inputs[name])
            allocate(
                rank,
                name,
                128 if pipeline and source_owner != owner else value.nbytes,
                None if pipeline and source_owner != owner else value.tobytes(),
            )
        for name, size in (
            ("norm", rows * 128 * 2),
            ("rope", rows * 128 * 2),
            ("output", rows * 128 * 2),
            ("cube", rows * 128 * 4),
            ("records", rows * 68),
        ):
            allocate(rank, name, 128 if pipeline and source_owner != owner else size)
        if not pipeline:
            allocate(rank, "payload", rows * 64)
            allocate(rank, "scales", rows * 4)
        allocate(rank, "metadata", 128)
        allocate(rank, "routes", 4 * 8 * 56)
    cache = inputs.get("index_cache")
    if cache is not None:
        if not pipeline:
            raise ValueError("index cache publication belongs to the K pipeline")
        index_target_addresses(worker, cache, inputs["start"], rows)
    for address, payload in uploads:
        upload(worker, address, payload)
    peers = None
    delivery = None
    writeback = None
    dependencies = ()
    deferred_input = False
    if pipeline:
        peers = bind_peers(
            worker,
            [fields[rank, "partial"] for rank in range(8)],
            memories,
            consumer_devices=(devices[0],),
            global_offset=global_offset,
            device_ids=devices,
        )
        global_offset = peers.next_global_offset
    if source_records is not None:
        dependencies = tuple(
            record["ready_after_task"]
            for record in source_records
            if isinstance(record["ready_after_task"], TaskHandle)
        )
        deferred_input = any(type(record["ready_after_task"]) is int for record in source_records)
    if inputs.get("index_cache") is not None:
        if not pipeline:
            raise ValueError("index cache publication belongs to the K pipeline")
        records = fields[members.index(owner), "records"]
        writeback = tensor_transfer.prepare(
            worker,
            index_record_edges(
                worker, inputs["index_cache"], inputs["start"], [records.slice(68 * row, 68) for row in range(rows)]
            ),
            memories,
            device_ids=devices,
            global_offset=global_offset,
        )
        global_offset = writeback.next_global_offset
    if edges:
        delivery = tensor_transfer.prepare(worker, edges, memories, global_offset=global_offset, device_ids=devices)
        global_offset = delivery.next_global_offset
    args = TaskArgs()
    for rank in range(len(members)):
        names = PIPE_NAMES if pipeline else POST_NAMES
        for index, name in enumerate(names):
            input_fields = {0, 1, 3, 4, 5, 6} if pipeline else {0, 1, 2, 3, 4}
            args.add_tensor(
                fields[rank, name].tensor(), TensorArgType.INPUT if index in input_fields else TensorArgType.INOUT
            )
        args.add_tensor(peers.endpoints[0] if pipeline else fields[rank, "metadata"].tensor(), TensorArgType.INPUT)
        args.add_tensor(fields[rank, "routes"].tensor(), TensorArgType.INOUT)
    for scalar in (
        len(members),
        int(pipeline),
        rows,
        mode,
        members.index(owner),
        inputs.get("kernel_id", 4) if pipeline else 0,
    ):
        args.add_scalar(scalar)
    return Binding(
        args,
        fields,
        peers,
        pipeline,
        members,
        owner,
        devices,
        global_offset,
        delivery,
        writeback,
        dependencies,
        deferred_input,
        rows,
        bool(inputs.get("diagnostics", False)),
    )
