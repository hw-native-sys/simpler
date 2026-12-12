# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gather selected IDs, fetch real compressed records, then call resident attention."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.operators.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.operators.common.index_cache_binding import bind_page_table
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.deploy import (
    WORKSPACE_BYTES,
    bind_chained,
    placement,
    upload,
)

from . import layout as L


@dataclass
class Deployment:
    arenas: list
    pools: list
    attention: object
    device_ids: tuple
    ledger: dict

    @property
    def outputs(self):
        return self.attention.outputs

    @property
    def output_addresses(self):
        return self.attention.output_addresses

    def _arguments(self, dependency=None):
        tasks = []
        for arenas, pool in zip(self.arenas, self.pools, strict=True):
            task = TaskArgs()
            for arena in arenas:
                task.add_tensor(arena, TensorArgType.INOUT)
                task.add_tensor(pool, TensorArgType.INPUT)
            if dependency is not None:
                task.add_dep(dependency)
            tasks.append(task)
        return tasks

    def launch(self, orch, handles, config):
        gathered = orch.submit_next_level_group(handles.gather, self._arguments(), config, workers=list(range(4)))
        fetched = orch.submit_next_level_group(handles.fetch, self._arguments(gathered), config, workers=list(range(4)))
        return self.attention.launch(orch, handles.attention, config, dependencies=(fetched,))


def prepare_standalone(worker, inputs, *, device_ids=(0, 1, 2, 3), workspace_offset=0, global_offset=0):
    """Native counterpart of the source C1 standalone deployment.

    Input slicing binds original Host payloads. The gather and fetch intermediates
    remain in their producing Core's SRAM and are passed as real device Tensors.
    """
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    table_image = bytearray(L.TABLE + np.asarray(inputs["table"]).size * 4)
    page_count = bind_page_table([table_image], L.TABLE, inputs["table"])
    table_payload = np.frombuffer(table_image, dtype="u1", count=page_count * 4, offset=L.TABLE)
    query = np.asarray(inputs["q"], "<u2").reshape(8, 64, 512)
    window = np.asarray(inputs["window"], "u1").reshape(-1, 544)
    pool = np.asarray(inputs["pool"], "u1").reshape(-1, 320)
    visible = np.asarray(inputs["visible"], "<i4").reshape(8, 128)
    sink = np.asarray(inputs["sink"], "<f4").reshape(64)
    headers = np.full((8, 513), -1, "<i4")
    for row, ids in zip(headers, inputs["ids"], strict=True):
        ids = np.asarray(ids, "<i4")
        if len(ids) > 512 or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid selected compressed positions")
        row[0] = len(ids)
        row[1 : 1 + len(ids)] = ids

    arena_layout = L.arena_layout(page_count, window.nbytes, WORKSPACE_BYTES)
    pool_address = memories[0].get_base_addr(memory="global") + global_offset
    upload(worker, pool_address, pool)
    pool_tensors = [
        (memory.get_base_addr(memory="global") + global_offset).tensor(shapes=pool.shape, dtype=DataType.UINT8)
        for memory in memories
    ]
    arenas, bindings, workspaces, owners = [], {}, {}, []
    for child, memory in enumerate(memories):
        device_arenas = []
        for core in range(30):
            arena = memory.get_base_addr(coreid=core) + workspace_offset
            if arena.nbytes < arena_layout["bytes"]:
                raise ValueError("C1 arena exceeds its owning Core SRAM window")
            device_arenas.append(arena.tensor(shapes=(arena_layout["bytes"],), dtype=DataType.UINT8))
            local_token, column = divmod(core % 6, 3)
            lane = core // 6 if column < 2 else 5
            token = 2 * child + local_token
            upload(worker, arena + L.ROLE, np.array([token, lane], "<u4"))
            upload(worker, arena + L.PAGE_COUNT, np.array([page_count, len(pool), int(lane < 5)], "<u8"))
            if core in (0, 3):
                upload(worker, arena + L.SELECTION_SOURCE, headers[token])
            if lane >= 5:
                continue
            half = column
            key = token, half, lane
            assert placement(*key, device_ids) == (device_ids[child], core)
            upload(
                worker,
                arena + L.SPANS,
                np.array([3 * local_token, L.SELECTION_SOURCE, L.SELECTION, L.SELECTION_BYTES], "<u4"),
            )
            upload(worker, arena + L.VISIBLE, visible[token])
            upload(worker, arena + L.TABLE, table_payload)
            upload(worker, arena + arena_layout["query"], query[token, half * 32 : (half + 1) * 32])
            upload(worker, arena + arena_layout["sink"], sink[half * 32 : (half + 1) * 32])
            upload(worker, arena + arena_layout["window"], window)
            workspaces[key] = arena + arena_layout["workspace"]
            bindings[key] = dict(
                query=(arena + arena_layout["query"]).tensor(shapes=(32, 512), dtype=DataType.BFLOAT16),
                query_compact=True,
                sink=(arena + arena_layout["sink"]).tensor(shapes=(32,), dtype=DataType.FLOAT32),
                window=(arena + arena_layout["window"]).tensor(shapes=window.shape, dtype=DataType.UINT8),
                visible=(arena + L.VISIBLE).tensor(shapes=(128,), dtype=DataType.INT32),
                records=(arena + L.RECORDS).tensor(shapes=(128, 320), dtype=DataType.UINT8),
                lengths=(arena + L.LENGTHS).tensor(shapes=(2,), dtype=DataType.UINT32),
                has_selection=1,
            )
            owners.append(dict(token=token, half=half, lane=lane, device_id=device_ids[child], core=core))
        arenas.append(device_arenas)
    attention = bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, online=True)
    return Deployment(
        arenas,
        pool_tensors,
        attention,
        device_ids,
        dict(
            owners=owners,
            arena=arena_layout,
            selection_roots=[30 * (token // 2) + 3 * (token % 2) for token in range(8)],
            gather_cores_per_device=30,
            fetch_cores_per_device=30,
            attention_cores_per_device=20,
            phases=["gather_segments", "fetch_sparse_shard", "execute_sparse_attn_online"],
            source_entry="execute_sparse_attn",
            online_compile_mode=True,
        ),
    )
