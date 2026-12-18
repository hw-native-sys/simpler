# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Engram table placement, HC shards and native publication dependencies."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.deployment import CORES, pack_core_list, place_blocks, require_die
from .....common.exchange.native import upload
from .....common.peer_binding import prepare_peers
from .....common.tensor_transfer import Endpoint
from . import layout as L

TOKENS = 8
STREAMS = 4
HIDDEN = 5120
OWNERS = 80
LOOKUP_OWNERS = 4
LOOKUP_TOKENS = TOKENS // LOOKUP_OWNERS
SHARD = HIDDEN // OWNERS
HASH_COLS = 24
ROW_WIDTH = 256
INPUT_WIDTH = HASH_COLS * ROW_WIDTH
OUTPUT_WIDTH = (STREAMS + 1) * HIDDEN
LOCAL_OUTPUT = (STREAMS + 1) * SHARD
MX_GROUP = 32
LOOKUP_ROW_BYTES = INPUT_WIDTH + INPUT_WIDTH // MX_GROUP


def prepare_lookup(inputs):
    windows = np.asarray(inputs["windows"])
    multipliers = np.asarray(inputs["multipliers"])
    buckets = np.asarray(inputs["buckets"])
    table_ids = np.asarray(inputs["table_ids"])
    if windows.shape != (TOKENS, 4) or windows.dtype != np.int32 or np.any(windows < 0):
        raise ValueError("Engram windows must be nonnegative INT32 [8,4]")
    if multipliers.shape != (4,) or multipliers.dtype != np.int64 or np.any(multipliers <= 0):
        raise ValueError("Engram multipliers must be positive INT64 [4]")
    if any(
        int(token) * int(multiplier) > np.iinfo(np.int64).max
        for token, multiplier in zip(windows.max(axis=0), multipliers, strict=True)
    ):
        raise ValueError("Engram hash product exceeds INT64")
    if buckets.shape != (3, 8) or buckets.dtype != np.int32 or np.any(buckets <= 0):
        raise ValueError("Engram buckets must be positive INT32 [3,8]")
    sizes = buckets.reshape(-1)
    total = sizes.sum(dtype=np.int64)
    if total > np.iinfo(np.int32).max + 1:
        raise ValueError("Engram bucket offsets exceed INT32")
    offsets = (np.cumsum(sizes, dtype=np.int64) - sizes).astype("<i4")
    if (
        table_ids.ndim != 1
        or table_ids.dtype != np.int32
        or table_ids.size == 0
        or table_ids[0] < 0
        or table_ids[-1] >= total
        or np.any(table_ids[:-1] >= table_ids[1:])
    ):
        raise ValueError("Engram resident row IDs must be sorted, distinct INT32 IDs within the table")

    # The standalone input supplies the resident subset. Check coverage before
    # launch, while the device computes its own row IDs and performs the lookup.
    mixed = np.bitwise_xor.accumulate(windows.astype(np.int64) * multipliers, axis=1)[:, 1:]
    rows = (mixed[..., None] % buckets).reshape(TOKENS, HASH_COLS) + offsets
    slots = np.searchsorted(table_ids, rows)
    if np.any(slots == table_ids.size) or np.any(table_ids[slots] != rows):
        raise ValueError("Engram resident table is missing a requested row")
    return windows, multipliers, buckets, offsets, table_ids, slots


def _prepare_weights(inputs):
    codes = np.asarray(inputs["wkv_codes"])
    scales = np.asarray(inputs["wkv_scales"])
    weight = np.asarray(inputs["gate_weight"], dtype=np.float32)
    if codes.shape != (OUTPUT_WIDTH, INPUT_WIDTH) or codes.dtype != np.uint8:
        raise ValueError("Expected WKV codes uint8 [25600,6144]")
    if scales.shape != (OUTPUT_WIDTH, INPUT_WIDTH // MX_GROUP) or scales.dtype != np.uint8:
        raise ValueError("Expected WKV scales uint8 [25600,192]")
    if weight.shape != (STREAMS, HIDDEN):
        raise ValueError("Expected fused gate weight [4,5120]")
    return codes, scales, weight


def bind_residual(arenas, x):
    size = TOKENS * STREAMS * SHARD * 2
    if isinstance(x, dict):
        endpoints = x["endpoints"]
        if not isinstance(endpoints, tuple) or len(endpoints) != OWNERS:
            raise ValueError("Expected 80 rank-ordered HC residual shards")
        seen = set()
        for arena, endpoint in zip(arenas, endpoints, strict=True):
            identity = (endpoint.device_id, endpoint.child, endpoint.core, endpoint.address.base)
            if (
                not isinstance(endpoint, Endpoint)
                or endpoint.nbytes != size
                or endpoint.device_id != arena.device_id
                or (endpoint.child, endpoint.core) != (arena.child, arena.core)
                or identity in seen
            ):
                raise ValueError("Resident residual must be the contiguous BF16 shard on its logical HC owner")
            seen.add(identity)
        return endpoints, ()
    if not isinstance(x, np.ndarray) and hasattr(x, "data"):
        x = x.data
    x = np.asarray(x)
    if x.shape != (TOKENS, STREAMS, HIDDEN):
        raise ValueError("Expected input residual [8,4,5120] with token, stream and hidden axes")
    endpoints = tuple(Endpoint(a.address + L.ARENA, size, a.child, a.core, a.device_id) for a in arenas)
    return endpoints, tuple(host_binding.encode_bf16(shard) for shard in np.split(x, OWNERS, axis=-1))


@dataclass
class Deployment:
    worker: object
    arenas: tuple
    residual: tuple
    outputs: dict
    peers: object
    next_global_offset: int
    all_masked: bool
    write_lookup: bool
    dependencies: tuple
    upstream: object

    def _phase(self, orch, entry, config, phase, dependencies):
        arguments = []
        for child in range(4):
            args = TaskArgs()
            ranks = [r for r, a in enumerate(self.arenas) if a.child == child]
            for r in ranks:
                args.add_tensor(self.arenas[r].tensor(), TensorArgType.INOUT)
                args.add_tensor(self.residual[r].tensor(), TensorArgType.INPUT)
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INOUT)
            args.add_scalar(phase)
            args.add_scalar(int(self.write_lookup))
            for r in ranks:
                args.add_scalar(r)
            for word in pack_core_list(self.arenas[r].core for r in ranks):
                args.add_scalar(word)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

    def launch(self, entry, *, config=None):
        if self.peers is None:
            return self.upstream
        config = config or CallConfig()

        def orchestration(orch, _args, _config):
            lookup = self._phase(orch, entry, config, 0, self.dependencies)
            partials = self._phase(orch, entry, config, 1, (lookup,))
            reduced = self._phase(orch, entry, config, 2, (partials,))
            self._phase(orch, entry, config, 3, (reduced,))

        return self.worker.submit(orchestration)

    def resident_output(self, completion):
        descriptor = dict(endpoints=self.outputs["y"], completion=completion)
        if self.peers is None and completion is None:
            descriptor["host_initialized"] = True
        return descriptor


def _placement(owners):
    owners = tuple(range(CORES)) if owners is None else tuple(owners)
    if sorted(owners) != list(range(CORES)):
        raise ValueError("Expected a permutation of all 120 die owners")
    placement = tuple((owner % 4, owner // 4) for owner in owners[:OWNERS])
    if (
        any(sum(c == child for c, _ in placement) != 20 for child in range(4))
        or len({c for c, _ in placement[:LOOKUP_OWNERS]}) != 4
    ):
        raise ValueError("Engram needs 20 HC owners and one lookup source per Device")
    return placement


def _producer_inputs(inputs):
    """Keep host-initialized residuals out of the global completion checker."""
    x = inputs.get("x")
    if not isinstance(x, dict) or x.get("host_initialized") is not True:
        return inputs
    if set(x) != {"endpoints", "completion", "host_initialized"} or x["completion"] is not None:
        raise ValueError("host-initialized Engram residual cannot name a device predecessor")
    if not isinstance(x["endpoints"], tuple) or len(x["endpoints"]) != OWNERS:
        raise ValueError("Expected 80 rank-ordered HC residual shards")
    return {key: value for key, value in inputs.items() if key != "x"}


def deploy(
    worker,
    inputs,
    *,
    owners=None,
    device_ids=(0, 1, 2, 3),
    placement=None,
    arena_offset=0,
    global_offset=0,
    live=(),
    lookup_outputs=False,
):
    dependencies = host_binding.resident_dependencies(_producer_inputs(inputs))
    memories = require_die(worker, device_ids)
    if arena_offset < 0 or arena_offset % 64:
        raise ValueError("Engram arena must be 64-byte aligned")
    placement = place_blocks(_placement(owners), placement)
    arenas = tuple(
        Endpoint(memories[child].get_base_addr(coreid=core) + arena_offset, L.ARENA, child, core, device_ids[child])
        for child, core in placement
    )
    mask = np.asarray(inputs["image_mask"])
    if mask.shape != (TOKENS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean image mask [8]")
    all_masked = bool(mask.all())
    x, initial = bind_residual(arenas, inputs["x"])
    writes = [] if all_masked else [(f"Engram[{r}]", a) for r, a in enumerate(arenas)]
    sources = list(live)
    for r, endpoint in enumerate(x):
        (writes if initial else sources).append((f"x[{r}]", endpoint))
    host_binding.validate(memories, device_ids, live=sources, writes=writes)
    if all_masked:
        for r, payload in enumerate(initial):
            upload(worker, x[r].address, payload)
        upstream = None if initial else inputs["x"]["completion"]
        return Deployment(worker, arenas, x, {"y": x}, None, global_offset, True, False, dependencies, upstream)

    windows, multipliers, buckets, offsets, table_ids, slots = prepare_lookup(inputs)
    table_codes = np.asarray(inputs["table_codes"])
    table_scales = np.asarray(inputs["table_scales"])
    if table_codes.shape != (table_ids.size, ROW_WIDTH) or table_codes.dtype != np.uint8:
        raise ValueError(f"table_codes: expected uint8 [{table_ids.size},{ROW_WIDTH}]")
    if table_scales.shape != (table_ids.size, ROW_WIDTH // MX_GROUP) or table_scales.dtype != np.uint8:
        raise ValueError(f"table_scales: expected uint8 [{table_ids.size},{ROW_WIDTH // MX_GROUP}]")
    codes, scales, weight = _prepare_weights(inputs)

    for r, payload in enumerate(initial):
        upload(worker, x[r].address, payload)
    for rank, owner in enumerate(arenas[:LOOKUP_OWNERS]):
        token_slice = slice(rank * LOOKUP_TOKENS, (rank + 1) * LOOKUP_TOKENS)
        needed = np.unique(slots[token_slice])
        for offset, value in (
            (L.WINDOWS, windows[token_slice]),
            (L.MULTIPLIERS, multipliers.astype("<i8")),
            (L.BUCKETS, buckets),
            (L.OFFSETS, offsets),
            (L.COUNT, np.array([needed.size], dtype="<u4")),
            (L.TABLE_IDS, table_ids[needed]),
            (L.TABLE_CODES, table_codes[needed]),
            (L.TABLE_SCALES, table_scales[needed]),
        ):
            upload(worker, owner.address + offset, value.tobytes())

    outputs = {}
    if lookup_outputs:
        outputs["rows"] = (arenas[0].slice(L.ROWS, TOKENS * HASH_COLS * 4),)
        outputs["codes"] = (arenas[0].slice(L.CODES, TOKENS * INPUT_WIDTH),)
        outputs["scales"] = (arenas[0].slice(L.SCALES, TOKENS * INPUT_WIDTH // MX_GROUP),)
    columns = np.arange(STREAMS + 1)[:, None] * HIDDEN + np.arange(SHARD)
    for rank, owner in enumerate(arenas):
        last_axis = slice(rank * SHARD, (rank + 1) * SHARD)
        output_rows = (columns + rank * SHARD).reshape(-1)
        upload(worker, owner.address + L.WEIGHT, codes[output_rows].T.tobytes())
        upload(worker, owner.address + L.WEIGHT_SCALES, scales[output_rows].tobytes())
        upload(worker, owner.address + L.GATE_WEIGHT, weight[:, last_axis].tobytes())
        upload(worker, owner.address + L.IMAGE_MASK, mask.astype("u1").tobytes())
    if lookup_outputs:
        outputs["kv"] = tuple(a.slice(L.KV, TOKENS * LOCAL_OUTPUT * 2) for a in arenas)
    outputs["y"] = tuple(a.slice(L.Y, TOKENS * STREAMS * SHARD * 2) for a in arenas)
    source_end = L.PACKET if lookup_outputs else L.SOURCE_ROWS
    peers = prepare_peers(
        worker,
        [a.slice(0, source_end if r < LOOKUP_OWNERS else L.SOURCE_PACKET) for r, a in enumerate(arenas)],
        memories,
        consumer_devices=device_ids,
        device_ids=device_ids,
        global_offset=global_offset,
        consumer_devices_by_source=[device_ids] * OWNERS,
    )
    return Deployment(
        worker, arenas, x, outputs, peers, peers.next_global_offset, False, lookup_outputs, dependencies, None
    )
