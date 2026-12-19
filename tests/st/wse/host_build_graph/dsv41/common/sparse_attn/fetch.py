# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and launch KV Fetch and sparse attention with an optional selection gather."""

from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable, DataType, TaskArgs, Tensor, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

from ...operators.sparse_attn.kernels.orchestration.deploy import (
    bind_chained,
    placement,
    upload,
    validate_fetch_inputs,
)
from ...operators.sparse_attn.kernels.orchestration.layout import FIELDS as ATTENTION_FIELDS
from ...operators.sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from ...operators.sparse_attn.program import build_core as build_attention
from .. import host_binding
from ..deployment import require_die
from ..exchange import native as exchange
from ..index_scan_inputs import SELECTION, bind_id_rows, query_groups
from ..operator_tasks import Pipeline
from ..peer_binding import Region
from ..tensor_transfer import Endpoint
from ..topology import CORES_PER_DEVICE, FA_GROUPS, scope_placement


def _operands(task, index, fields):
    # The native kernels address contiguous payloads in bytes. Share exact views
    # across stages, including the count and record slots written by Fetch.
    start = index * len(fields)
    tensors = []
    for position in range(start, start + len(fields)):
        tensor = task.tensor(position)
        size = prod(tensor.shapes) * int(get_element_size(tensor.dtype))
        tensors.append(Tensor(tensor.buffer, tensor.byte_offset, (size,), (1,), DataType.UINT8))
    return tensors


@dataclass
class Program:
    fetch: object
    attention: object
    gather: bool
    pto_isa_root: object
    platform: str = "wsesim"

    def register(self, worker, deployment):
        plan, kernels = self.native_tasks(deployment)
        return plan.register(deployment, worker, kernels)

    def native_tasks(self, deployment):
        plan = Pipeline(deployment.device_ids, self)
        if deployment.selection is not None:
            if not self.gather:
                raise ValueError("selection requires a gather-enabled Fetch program")
            plan.gather(deployment.selection)
        for child, chip in enumerate(plan.chips):
            fetch = deployment.fetch_args[child]
            attention = deployment.attention.task_args_by_device[child]
            sizes = fetch.scalar(0), fetch.scalar(1)
            reads, consumers = [], []
            for index, core in enumerate(deployment.cores[child]):
                group, lane = divmod(index, 5)
                reads.append((core, _operands(fetch, index, FIELDS), sizes))
                consumers.append((core, _operands(attention, index, ATTENTION_FIELDS), (lane, group)))
            chip.add(56, reads, writes=(2, 3))
            chip.add(134, consumers, writes=(0,), groups=4, group_width=5)
        return plan, {56: self.fetch, 134: self.attention}


def build_program(work_dir, *, pto_isa_root=None, gather=False):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    compiler = KernelCompiler("wsesim")
    core = CoreCallable.build(
        signature=[D.IN] * 2 + [D.INOUT] * 2 + [D.IN] * 2 + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(here / "fetch.cpp"),
            core_type="",
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(work_dir),
        ),
    )
    attention = build_attention(work_dir / "attention", pto_isa_root=pto_isa_root)
    return Program(core, attention, gather, pto_isa_root)


HEADER_BYTES = SELECTION * 4
FIELDS = ("role", "selection", "records", "count", "pages", "pool")


@dataclass
class Deployment:
    worker: object
    fetch_args: tuple
    cores: list
    attention: object
    device_ids: tuple
    endpoints: dict
    next_global_offset: int
    selection: object = None

    @property
    def outputs(self):
        return self.attention.outputs

    @property
    def output_endpoints(self):
        return self.attention.output_endpoints

    def launch(self, orch, handles, config, *, dependencies=()):
        return handles.launch(self, orch, config, dependencies)[0]


def _pool_views(worker, inputs, memories, devices, offset, *, allow_views_only):
    if type(offset) is not int or offset < 0:
        raise ValueError("Fetch GM offset must be a nonnegative byte offset")
    resident = inputs.get("pool_binding")
    if resident is None:
        data = np.asarray(inputs["pool"])
        if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != 320:
            raise ValueError("Fetch requires a byte pool of 320-byte KV records")
        slots = len(data)
        start = offset
    else:
        data = None
        if len(resident) != len(devices) or any(not isinstance(view, Tensor) for view in resident):
            raise ValueError("Fetch requires one pool view per child")
        slots = inputs["pool_slots"]
        start = resident[0].byte_offset
        pool = inputs.get("pool")
        if not isinstance(pool, dict):
            if not allow_views_only:
                raise ValueError("resident C1 Fetch requires the producer pool metadata")
        elif (
            pool["global_offset"] != start
            or pool["worker"] is not worker
            or tuple(pool["device_ids"]) != devices
            or pool["memory"] != "global"
            or pool["nbytes"] != slots * 320
            or tuple(pool["shape"]) != (slots, 320)
        ):
            raise ValueError("Fetch must retain its producer pool in this Worker")
    if type(slots) is not int or slots <= 0 or type(start) is not int or start < 0:
        raise ValueError("invalid Fetch pool capacity or address")
    windows = [memory.get_base_addr(memory="global") for memory in memories]
    if any(start > window.nbytes or slots * 320 > window.nbytes - start for window in windows):
        raise ValueError("Fetch pool exceeds a selected home GM window")
    views = tuple((window + start).tensor(shapes=(slots, 320), dtype=DataType.UINT8) for window in windows)
    if resident is not None and tuple(resident) != views:
        raise ValueError("Fetch pool views must name the same payload on every child")
    return views, (windows[0] + start, data), max(offset, (start + slots * 320 + 63) // 64 * 64)


def _resident(fields, name, endpoint, owner, nbytes, live, *, allow_prefix=False):
    child, core = divmod(owner, CORES_PER_DEVICE)
    if (
        not isinstance(endpoint, Endpoint)
        or (endpoint.child, endpoint.core) != (child, core)
        or endpoint.nbytes < nbytes
        or (not allow_prefix and endpoint.nbytes != nbytes)
    ):
        raise ValueError(f"{name} needs its complete local SRAM binding on Core {owner}")
    fields[name] = endpoint if endpoint.nbytes == nbytes else endpoint.slice(0, nbytes)
    live.append((f"{name}[{owner}]", endpoint))


def selection_headers(ids):
    """Check ID range before bind_id_rows narrows the values to signed 32-bit words."""
    rows = tuple(np.asarray(row) for row in ids)
    for row in rows:
        if row.size and (row.dtype.kind not in "iu" or np.any(row < 0) or np.any(row > 0x7FFFFFFF)):
            raise ValueError("invalid selection_fa row")
    shards = bind_id_rows("selection_fa", SELECTION, rows, 2)
    return tuple(shards[group[0]] for group in query_groups(2))


def _local_headers(selection, groups):
    """Check independently supplied C1 replicas and yield one header per token."""
    for receivers in groups:
        first = np.asarray(selection[receivers[0]])
        if first.shape != (1, SELECTION) or first.dtype != np.dtype("<i4"):
            raise ValueError("selection_fa requires one i32[1,513] header per receiver")
        count = int(first[0, 0])
        if not 0 <= count < SELECTION or np.any(first[0, 1 + count :] != -1):
            raise ValueError("invalid selection_fa count or padding")
        ids = first[0, 1 : 1 + count]
        if np.any(ids < 0) or len(np.unique(ids)) != count:
            raise ValueError("selection_fa requires distinct nonnegative IDs")
        for owner in receivers[1:]:
            row = np.asarray(selection[owner])
            if row.dtype != first.dtype or not np.array_equal(row, first):
                raise ValueError("selection_fa requires consistent rows across receivers")
        yield first


def _selection_sources(inputs, memories, devices, owners, workspace_offset):
    resident = inputs.get("selection_sources")
    if "selection_offset" in inputs or (resident is not None and "roots" in inputs):
        raise ValueError("provide Host ids with optional roots, or resident selection_sources")
    if resident is not None:
        if len(resident) != 8 or any(not isinstance(e, Endpoint) or e.nbytes < HEADER_BYTES for e in resident):
            raise ValueError("selection requires eight complete token-root Endpoints")
        if len({(e.child, e.core) for e in resident}) != 8:
            raise ValueError("selection sources must occupy eight distinct physical Cores")
        return tuple(resident), None

    roots = tuple(inputs.get("roots", [group[0] for group in FA_GROUPS[::2]]))
    if len(roots) != 8 or any(type(r) is not int or not 0 <= r < len(owners) for r in roots) or len(set(roots)) != 8:
        raise ValueError("roots must name eight distinct logical Cores")
    headers = selection_headers(inputs["ids"])
    sources = []
    for root in roots:
        child, core = divmod(owners[root], CORES_PER_DEVICE)
        address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
        sources.append(Endpoint(address, HEADER_BYTES, child, core, devices[child]))
    return tuple(sources), headers


def _gather_selection(worker, fetch, sources, headers, memories, owners, workspace_offset):
    """Deliver one header per token to the local SRAM views consumed by Fetch."""
    devices = fetch.device_ids
    regions = []
    for token, source in enumerate(sources):
        if headers is not None:
            upload(worker, source.address, headers[token])
        # Keep the full source live through preflight. Only the header is distributed.
        source = source.slice(0, HEADER_BYTES)
        window = memories[source.child].get_base_addr(coreid=source.core)
        member = owners.index(CORES_PER_DEVICE * source.child + source.core)
        regions.append(Region(member, source.address.base - window.base, source))

    targets = {}
    for (token, half, lane), fields in fetch.endpoints.items():
        region = regions[token]
        rank = FA_GROUPS[2 * token + half][lane]
        destination = fields["selection"]
        targets[rank] = destination, ((region.member, region.offset, 0, HEADER_BYTES),)
    members = 1 + max(*targets, *(region.member for region in regions))
    receivers = []
    for rank in range(members):
        if rank in targets:
            destination, spans = targets[rank]
        else:
            child, core = divmod(owners[rank], CORES_PER_DEVICE)
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            destination = Endpoint(base, 1, child, core, devices[child])
            spans = ()
        receivers.append((rank, destination, destination, spans))
    fetch.selection = exchange.prepare_regions(
        worker,
        regions,
        receivers,
        memories,
        members=members,
        device_ids=devices,
        global_offset=fetch.next_global_offset,
        local_barriers=True,
    )
    fetch.next_global_offset = fetch.selection.next_global_offset


def fetch_attention(  # noqa: PLR0912, PLR0915
    worker,
    inputs,
    selection=None,
    *,
    device_ids,
    workspace_offset=0,
    global_offset=0,
    gather=False,
    extra_live=(),
    extra_writes=(),
):
    """Use local selection headers or gather one header per token into the Fetch inputs."""
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    physical = scope_placement(inputs.get("scope_owners"))
    if gather and (type(global_offset) is not int or global_offset < 0 or global_offset % 64):
        raise ValueError("selection GM offset must be a nonnegative aligned byte offset")
    pool, (pool_address, data), next_offset = _pool_views(
        worker, inputs, memories, devices, global_offset, allow_views_only=gather
    )
    slots = pool[0].shapes[0]
    if gather and data is None and pool[0].byte_offset <= global_offset < pool[0].byte_offset + slots * 320:
        raise ValueError("selection gather GM offset overlaps the live pool")
    pages = inputs.get("page_bindings")
    if pages is None:
        table = np.asarray(inputs["table"])
        if (
            table.ndim != 1
            or table.dtype.kind not in "ui"
            or np.any(table < 0)
            or np.any(table >= (slots + 127) // 128)
        ):
            raise ValueError("invalid Fetch page table for the selected pool")
        table = table.astype("<u4")
        page_count = len(table)
    else:
        page_count = inputs["page_count"]
    if type(page_count) is not int or page_count <= 0:
        raise ValueError("Fetch needs a nonempty page table")
    query = validate_fetch_inputs(inputs)
    visible = np.asarray(inputs["visible"], "<i4")
    sink = np.asarray(inputs["sink"], "<f4").reshape(64)
    cache = inputs.get("cache_bindings")
    if cache is None:
        window = np.asarray(inputs["window"], "u1").reshape(256, 544)
    groups = query_groups(2)
    owners = {owner for group in groups for owner in group}
    keys = {(token, half, lane) for token in range(8) for half in range(2) for lane in range(5)}
    if selection is None:
        selection = inputs.get("selection_fa")
    if gather:
        selection_sources, headers = _selection_sources(inputs, memories, devices, physical, workspace_offset)
        if headers is not None:
            roots = [(f"root[{i}]", e) for i, e in enumerate(selection_sources)]
            extra_writes = [*extra_writes, *roots]
    elif selection is None:
        headers = selection_headers(inputs["ids"])
    elif set(selection) == owners:
        headers = tuple(_local_headers(selection, groups))
    elif set(selection) == keys:
        headers = None
    else:
        raise ValueError("Fetch requires 80 local selection headers")
    if pages is not None and set(pages) != keys:
        raise ValueError("Fetch requires 80 local page tables")
    if headers is not None:
        for row in headers:
            ids = row[0, 1 : 1 + int(row[0, 0])]
            if np.any(ids // 128 >= page_count) or (
                pages is None and np.any(128 * table[ids // 128].astype("i8") + ids % 128 >= slots)
            ):
                raise ValueError("selected ID exceeds page table or pool capacity")
    live, writes, incoming = [], [], list(extra_live)
    if gather:
        incoming.extend((f"selection_source[{i}]", e) for i, e in enumerate(selection_sources))
    uploads, bindings, workspaces, endpoints = [], {}, {}, {}
    tasks = [TaskArgs() for _ in devices]
    cores = [[] for _ in devices]
    for token, receivers in enumerate(groups):
        child = token // 2
        for stripe, owner in enumerate(receivers):
            half, lane = divmod(stripe, 5)
            key = token, half, lane
            _, core = placement(*key, devices, physical)
            cores[child].append(core)
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            workspaces[key] = base
            writes.append((f"attention_workspace{key}", Endpoint(base, WORKSPACE_BYTES, child, core, devices[child])))
            fields = {}
            cursor = WORKSPACE_BYTES

            def reserve(name, nbytes, source=None):
                nonlocal cursor
                endpoint = Endpoint(base + cursor, nbytes, child, core, devices[child])
                cursor += (nbytes + 63) // 64 * 64
                fields[name] = endpoint
                if source is None or not host_binding.same_span(source.slice(0, nbytes), endpoint):
                    writes.append((f"{name}{key}", endpoint))
                return endpoint

            def alloc(name, payload):
                endpoint = reserve(name, payload.nbytes)
                uploads.append((endpoint.address, payload))

            if cache is None:
                compact = True
                alloc("query", query[token, 32 * half : 32 * (half + 1)])
                alloc("window", window)
            else:
                compact = cache[key].get("query_compact", True)
                for name, size in (("query", (32 if compact else 128) * 512 * 2), ("window", 256 * 544)):
                    _resident(fields, name, cache[key][name], physical[owner], size, live, allow_prefix=gather)
            alloc("sink", sink[32 * half : 32 * (half + 1)])
            alloc("role", np.array([token, lane], "<u4"))
            if gather:
                reserve("selection", HEADER_BYTES, source=selection_sources[token])
            elif headers is not None:
                alloc("selection", headers[token])
            else:
                _resident(fields, "selection", selection[key], physical[owner], HEADER_BYTES, incoming)
            alloc("visible", visible[token])
            if pages is None:
                alloc("pages", table)
            else:
                _resident(fields, "pages", pages[key], physical[owner], page_count * 4, live)
            header = fields["selection"].tensor(shapes=(SELECTION,), dtype=DataType.INT32)
            bindings[key] = dict(
                query=fields["query"].tensor(shapes=(32 if compact else 128, 512), dtype=DataType.BFLOAT16),
                query_compact=compact,
                chained=True,
                window=fields["window"].tensor(shapes=(256, 544)),
                sink=fields["sink"].tensor(shapes=(32,), dtype=DataType.FLOAT32),
                visible=fields["visible"].tensor(shapes=(128,), dtype=DataType.INT32),
                cache=pool[child],
                cache_rows=slots,
                selection=header,
            )
            if lane:
                reserve("records", 128 * 320)
                reserve("count", 4)
                records = fields["records"].tensor(shapes=(128, 320))
                count = fields["count"].tensor(shapes=(1,), dtype=DataType.UINT32)
                bindings[key].update(records=records, lengths=count)
            else:
                # The uniform Core ABI requires two unused, disjoint writable placeholders on the window lane.
                reserve("unused", 8)
                records = fields["unused"].slice(0, 4).tensor()
                count = fields["unused"].slice(4, 4).tensor(shapes=(1,), dtype=DataType.UINT32)
                bindings[key]["unused"] = records, count
            tensors = (
                fields["role"].tensor(shapes=(2,), dtype=DataType.UINT32),
                header,
                records,
                count,
                fields["pages"].tensor(shapes=(page_count,), dtype=DataType.UINT32),
                pool[child],
            )
            for name, tensor in zip(FIELDS, tensors):
                tasks[child].add_tensor(
                    tensor, TensorArgType.INOUT if name in ("records", "count") else TensorArgType.INPUT
                )
            endpoints[key] = fields
    # A Scan-produced selection is a view inside its writer's arena.
    host_binding.validate(memories, devices, live=live + writes, writes=extra_writes)
    host_binding.validate(memories, devices, live=live + incoming, writes=writes)
    if data is not None:
        upload(worker, pool_address, data)
    for address, payload in uploads:
        upload(worker, address, payload)
    for task in tasks:
        task.add_scalar(page_count)
        task.add_scalar(slots)
    attention = bind_chained(worker, bindings, workspaces=workspaces, device_ids=devices, scope_owners=physical)
    fetch = Deployment(worker, tuple(tasks), cores, attention, devices, endpoints, next_offset)
    if gather:
        _gather_selection(worker, fetch, selection_sources, headers, memories, physical, workspace_offset)
    return fetch
