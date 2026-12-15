# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native fetch and public sparse-attention compilation/registration."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...operators.sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload, validate_fetch_inputs
from ...operators.sparse_attn.kernels.orchestration.layout import FIELDS as ATTENTION_FIELDS
from ...operators.sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from ...operators.sparse_attn.program import build_program as build_attention
from .. import host_binding
from ..deployment import require_die
from ..index_scan_inputs import SELECTION, query_groups
from ..tensor_transfer import Endpoint


@dataclass
class Program:
    fetch: object
    attention: object

    def register(self, worker, deployment):
        return dict(
            fetch=worker.register(self.fetch),
            attention=worker.register(self.attention),
        )


def build_program(work_dir, *, pto_isa_root=None):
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
    fetch = ChipCallable.build(
        signature=([D.IN] * 2 + [D.INOUT] * 2 + [D.IN] * 2) * 20 + [D.SCALAR] * 2,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(here / "fetch_orchestration.cpp"), build_dir=str(work_dir)
        ),
        children=[(56, core)],
    )
    return Program(
        fetch,
        build_attention(work_dir / "attention", pto_isa_root=pto_isa_root),
    )


FIELDS = ("role", "selection", "records", "count", "pages", "pool")


@dataclass
class Deployment:
    fetch_args: tuple
    attention: object
    device_ids: tuple
    endpoints: dict
    next_global_offset: int
    pool: tuple

    @property
    def outputs(self):
        return self.attention.outputs

    @property
    def output_addresses(self):
        return self.attention.output_addresses

    def launch(self, orch, handles, config, *, dependencies=()):
        tasks = [host_binding.invocation_args(blueprint, dependencies) for blueprint in self.fetch_args]
        fetched = orch.submit_next_level_group(handles["fetch"], tasks, config, workers=list(range(4)))
        return self.attention.launch(orch, handles["attention"], config, dependencies=(fetched,))

    def verify(self, worker):
        per_device, readers = [0] * 4, [0] * 4
        for key, fields in self.endpoints.items():
            token, half, lane = key
            child = token // 2
            index = 10 * (token % 2) + 5 * half + lane
            fetch = self.fetch_args[child]
            attention = self.attention.task_args_by_device[child]
            args = {name: fetch.tensor(len(FIELDS) * index + i) for i, name in enumerate(FIELDS)}
            fa = {name: attention.tensor(len(ATTENTION_FIELDS) * index + i) for i, name in enumerate(ATTENTION_FIELDS)}
            if args["pool"] != self.pool[child] or args["pool"] != fa["cache"]:
                raise AssertionError("Fetch and FA must bind the same home GM pool")
            expected = dict(
                role=fields["role"].tensor(shapes=(2,), dtype=DataType.UINT32),
                selection=fields["selection"].tensor(shapes=(SELECTION,), dtype=DataType.INT32),
                pages=fields["pages"].tensor(shapes=(fetch.scalar(0),), dtype=DataType.UINT32),
            )
            if lane:
                expected.update(
                    records=fields["records"].tensor(shapes=(128, 320)),
                    count=fields["count"].tensor(shapes=(1,), dtype=DataType.UINT32),
                )
                if fa["records"] != expected["records"] or fa["lengths"] != expected["count"]:
                    raise AssertionError("FA must consume the local Fetch records and count")
                readers[child] += 1
            if fa["selection"] != expected["selection"] or any(
                args[name] != tensor for name, tensor in expected.items()
            ):
                raise AssertionError("Fetch slot differs from its original owner or byte extent")
            per_device[child] += 1
        if per_device != [20] * 4 or readers != [16] * 4:
            raise AssertionError("C1 requires 80 selection receivers and 64 Fetch readers")
        return dict(active_cores_per_device=per_device, fetch_readers_per_device=readers)


def _pool_views(worker, inputs, memories, devices, offset):
    if type(offset) is not int or offset < 0:
        raise ValueError("Fetch GM offset must be a nonnegative byte offset")
    resident = inputs.get("pool_binding")
    if resident is None:
        data = np.asarray(inputs["pool"])
        if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != 320:
            raise ValueError("C1 requires a byte pool of 320-byte KV records")
        slots = len(data)
        start = offset
    else:
        data = None
        pool = inputs["pool"]
        slots = inputs["pool_slots"]
        start = pool["global_offset"]
        if (
            pool["worker"] is not worker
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


def _resident(fields, name, endpoint, owner, nbytes, live):
    child, core = divmod(owner, 30)
    if (
        not isinstance(endpoint, Endpoint)
        or (endpoint.child, endpoint.core) != (child, core)
        or endpoint.nbytes != nbytes
    ):
        raise ValueError(f"{name} needs its complete local SRAM binding on Core {owner}")
    fields[name] = endpoint
    live.append((f"{name}[{owner}]", endpoint))


def _check_host_selection(selection, groups, page_count, table, slots):
    for receivers in groups:
        first = selection[receivers[0]]
        for owner in receivers:
            row = np.asarray(selection[owner])
            if row.shape != (1, SELECTION) or row.dtype != np.dtype("<i4"):
                raise ValueError("selection_fa requires one i32[1,513] header per receiver")
            count = int(row[0, 0])
            if not 0 <= count < SELECTION or np.any(row[0, 1 + count :] != -1):
                raise ValueError("invalid selection_fa count or padding")
            ids = row[0, 1 : 1 + count]
            if np.any(ids < 0) or len(np.unique(ids)) != count or not np.array_equal(row, first):
                raise ValueError("selection_fa requires consistent rows of distinct nonnegative IDs")
            if np.any(ids // 128 >= page_count) or (
                table is not None and np.any(128 * table[ids // 128].astype("i8") + ids % 128 >= slots)
            ):
                raise ValueError("selected C1 ID exceeds page table or pool capacity")


def fetch_attention(  # noqa: PLR0912, PLR0915
    worker, inputs, selection, *, device_ids, workspace_offset, global_offset, extra_live=(), extra_writes=()
):
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    pool, (pool_address, data), next_offset = _pool_views(worker, inputs, memories, devices, global_offset)
    slots = pool[0].shapes[0]
    pages = inputs.get("page_bindings")
    if pages is None:
        table = np.asarray(inputs["table"])
        if (
            table.ndim != 1
            or table.dtype.kind not in "ui"
            or np.any(table < 0)
            or np.any(table >= (slots + 127) // 128)
        ):
            raise ValueError("invalid C1 page table for the selected pool")
        table = table.astype("<u4")
        page_count = len(table)
    else:
        page_count = inputs["page_count"]
    if type(page_count) is not int or page_count <= 0:
        raise ValueError("Fetch needs a nonempty page table")
    validate_fetch_inputs(inputs)
    visible = np.asarray(inputs["visible"], "<i4")
    sink = np.asarray(inputs["sink"], "<f4").reshape(64)
    cache = inputs.get("cache_bindings")
    if cache is None:
        query = np.asarray(inputs["q"], "<u2").reshape(8, 64, 512)
        window = np.asarray(inputs["window"], "u1").reshape(256, 544)
    groups = query_groups(2)
    owners = {owner for group in groups for owner in group}
    keys = {(token, half, lane) for token in range(8) for half in range(2) for lane in range(5)}
    host_selection = set(selection) == owners
    if (not host_selection and set(selection) != keys) or (pages is not None and set(pages) != keys):
        raise ValueError("C1 requires 80 local selections and page tables")
    if host_selection:
        _check_host_selection(selection, groups, page_count, table if pages is None else None, slots)
    live, writes, incoming = [], [], list(extra_live)
    uploads, bindings, workspaces, endpoints = [], {}, {}, {}
    tasks = [TaskArgs() for _ in devices]
    for token, receivers in enumerate(groups):
        child = token // 2
        for stripe, owner in enumerate(receivers):
            half, lane = divmod(stripe, 5)
            key = token, half, lane
            _, core = placement(*key, devices)
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            workspaces[key] = base
            writes.append((f"attention_workspace{key}", Endpoint(base, WORKSPACE_BYTES, child, core, devices[child])))
            fields = {}
            cursor = WORKSPACE_BYTES

            def alloc(name, payload):
                nonlocal cursor
                endpoint = Endpoint(base + cursor, payload.nbytes, child, core, devices[child])
                cursor += (payload.nbytes + 63) // 64 * 64
                fields[name] = endpoint
                writes.append((f"{name}{key}", endpoint))
                uploads.append((endpoint.address, payload))

            if cache is None:
                compact = True
                alloc("query", query[token, 32 * half : 32 * (half + 1)])
                alloc("window", window)
            else:
                compact = cache[key].get("query_compact", True)
                _resident(fields, "query", cache[key]["query"], owner, (32 if compact else 128) * 512 * 2, live)
                _resident(fields, "window", cache[key]["window"], owner, 256 * 544, live)
            alloc("sink", sink[32 * half : 32 * (half + 1)])
            alloc("role", np.array([token, lane], "<u4"))
            if host_selection:
                alloc("selection", selection[owner])
            else:
                _resident(fields, "selection", selection[key], owner, SELECTION * 4, incoming)
            alloc("visible", visible[token])
            if pages is None:
                alloc("pages", table)
            else:
                _resident(fields, "pages", pages[key], owner, page_count * 4, live)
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
                alloc("records", np.full((128, 320), 0xA5, "u1"))
                alloc("count", np.full((1,), 0xFFFFFFFF, "<u4"))
                records = fields["records"].tensor(shapes=(128, 320))
                count = fields["count"].tensor(shapes=(1,), dtype=DataType.UINT32)
                bindings[key].update(records=records, lengths=count)
            else:
                # The uniform Core ABI requires two unused, disjoint writable placeholders on the window lane.
                alloc("unused", np.zeros(2, "<u4"))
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
            for name, tensor in zip(FIELDS, tensors, strict=True):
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
    attention = bind_chained(worker, bindings, workspaces=workspaces, device_ids=devices, online=True)
    return Deployment(tuple(tasks), attention, devices, endpoints, next_offset, pool)
