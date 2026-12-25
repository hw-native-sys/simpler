# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Engram table placement, HC shards and native publication dependencies."""

import numpy as np
from simpler.task_interface import TensorArgType

from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.deployment import CORES, allocate_frames
from .....common.host_binding import physical_core_words
from .....common.orchestration.native_arguments import StageViews
from .....common.peer_binding import SramPeerBinding, prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from .....common.topology import interleaved_owner, physical_core_id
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


def bind_residual(sites, x):
    size = TOKENS * STREAMS * SHARD * 2
    if isinstance(x, dict):
        endpoints = x["endpoints"]
        if not isinstance(endpoints, tuple) or len(endpoints) != OWNERS:
            raise ValueError("Expected 80 rank-ordered HC residual shards")
        for site, endpoint in zip(sites, endpoints, strict=True):
            if (
                not isinstance(endpoint, Endpoint)
                or endpoint.nbytes != size
                or (endpoint.child, endpoint.core, endpoint.device_id) != site
            ):
                raise ValueError("Resident residual must be the contiguous BF16 shard on its logical HC owner")
        return endpoints, ()
    if not isinstance(x, np.ndarray) and hasattr(x, "data"):
        x = x.data
    x = np.asarray(x)
    if x.shape != (TOKENS, STREAMS, HIDDEN):
        raise ValueError("Expected input residual [8,4,5120] with token, stream and hidden axes")
    return (), tuple(host_binding.encode_bf16(shard) for shard in np.split(x, OWNERS, axis=-1))


def _placement(owners):
    owners = tuple(range(CORES)) if owners is None else tuple(owners)
    if sorted(owners) != list(range(CORES)):
        raise ValueError("Expected a permutation of all 120 die owners")
    placement = tuple((owner % 4, owner // 4) for owner in owners[:OWNERS])
    if (
        any(sum(c == region for c, _ in placement) != 20 for region in range(4))
        or len({region for region, _ in placement[:LOOKUP_OWNERS]}) != 4
    ):
        raise ValueError("Engram needs 20 HC owners and one lookup source per logical region")
    return placement


def producer_inputs(inputs):
    """Keep host-initialized residuals out of the global completion checker."""
    x = inputs.get("x")
    if not isinstance(x, dict) or x.get("host_initialized") is not True:
        return inputs
    if set(x) != {"endpoints", "completion", "host_initialized"} or x["completion"] is not None:
        raise ValueError("host-initialized Engram residual cannot name a device predecessor")
    if not isinstance(x["endpoints"], tuple) or len(x["endpoints"]) != OWNERS:
        raise ValueError("Expected 80 rank-ordered HC residual shards")
    return {key: value for key, value in inputs.items() if key != "x"}


def image_mask(inputs):
    mask = np.asarray(inputs["image_mask"])
    if mask.shape != (TOKENS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean image mask [8]")
    return mask


def positions(owners, placement, device_ids):
    logical = _placement(owners)
    if len(device_ids) != 1:
        raise ValueError("Engram requires one Device")
    return tuple((0, physical_core_id(c * 30 + k, placement), device_ids[0]) for c, k in logical)


def _lookups(inputs):
    windows, multipliers, buckets, offsets, table_ids, slots = prepare_lookup(inputs)
    table_codes = np.asarray(inputs["table_codes"])
    table_scales = np.asarray(inputs["table_scales"])
    if table_codes.shape != (table_ids.size, ROW_WIDTH) or table_codes.dtype != np.uint8:
        raise ValueError(f"table_codes: expected uint8 [{table_ids.size},{ROW_WIDTH}]")
    if table_scales.shape != (table_ids.size, ROW_WIDTH // MX_GROUP) or table_scales.dtype != np.uint8:
        raise ValueError(f"table_scales: expected uint8 [{table_ids.size},{ROW_WIDTH // MX_GROUP}]")
    rows = []
    for rank in range(LOOKUP_OWNERS):
        tokens = slice(rank * LOOKUP_TOKENS, (rank + 1) * LOOKUP_TOKENS)
        needed = np.unique(slots[tokens])
        codes = L.table_codes(needed.size)
        fields = (
            (L.WINDOWS, windows[tokens]),
            (L.MULTIPLIERS, multipliers.astype("<i8")),
            (L.BUCKETS, buckets),
            (L.OFFSETS, offsets),
            (L.COUNT, np.array([needed.size], dtype="<u4")),
            (L.TABLE_IDS, table_ids[needed]),
            (codes, table_codes[needed]),
            (codes + ROW_WIDTH * needed.size, table_scales[needed]),
        )
        rows.append((needed.size, fields))
    return rows


def view(batch, endpoint, *, borrowed=False):
    return (batch.input if borrowed else batch.view)(
        endpoint.tensor(),
        child=endpoint.child,
        core=endpoint.core,
        address=None if borrowed else endpoint.address,
    )


def _arguments(arenas, x, peers, y, device_ids, group_id, observe):
    if len(device_ids) != 1:
        raise ValueError("Engram requires one Device")
    args = StageViews()
    for rank in range(OWNERS):
        args.add_tensor(arenas[rank].tensor(), TensorArgType.INOUT)
        args.add_tensor(x[rank].tensor(), TensorArgType.INPUT)
        args.add_tensor(peers.endpoints[rank], TensorArgType.INPUT)
        args.add_tensor(y[rank].tensor(), TensorArgType.INOUT)
    cores = tuple(arenas[r].core for r in range(OWNERS))
    baseline = tuple(physical_core_id(interleaved_owner(r)) for r in range(OWNERS))
    placement = () if cores == baseline else physical_core_words(cores)
    args.add_scalar(group_id, int(observe), *placement)
    return args


def _frames(batch, memories, sites, sizes, offset):
    if offset is not None:
        return tuple(memories[c].get_base_addr(coreid=k) + offset for c, k, _ in sites)
    frames, _ = allocate_frames(batch, tuple(k for _, k, _ in sites), sizes)
    return frames


def _outputs(batch, y, arenas, observe):
    outputs = {"y": y}
    if observe:
        outputs["rows"] = (arenas[0].slice(L.ROWS, TOKENS * HASH_COLS * 4),)
        outputs["codes"] = (arenas[0].slice(L.CODES, TOKENS * INPUT_WIDTH),)
        outputs["scales"] = (arenas[0].slice(L.SCALES, TOKENS * INPUT_WIDTH // MX_GROUP),)
        outputs["kv"] = tuple(a.slice(L.KV, TOKENS * LOCAL_OUTPUT * 2) for a in arenas)
        for key in ("rows", "codes", "scales", "kv"):
            for endpoint in outputs[key]:
                batch.output(view(batch, endpoint))

    return outputs


def _initialize(batch, frames, arenas, lookups, codes, scales, weight, mask, observe, initialized):
    columns = np.arange(STREAMS + 1)[:, None] * HIDDEN + np.arange(SHARD)
    sources, tables = [], []
    for r, arena in enumerate(arenas):
        batch.output(view(batch, arena.slice(0, L.WEIGHT)))
        extent = L.PACKET
        if r < LOOKUP_OWNERS:
            extent = L.WEIGHT
            if observe:
                extent = L.ROWS + LOOKUP_TOKENS * HASH_COLS * 4
                if r:
                    batch.workspace(view(batch, arena.slice(L.ROWS, extent - L.ROWS)))
            for start, data in lookups[r][1]:
                dest = arena.slice(L.lookup_base(r, observe) + start, data.nbytes)
                field = view(batch, dest)
                batch.input(field, data=data.tobytes())
                initialized.append(field)
        rows = (columns + r * SHARD).reshape(-1)
        for start, payload in (
            (L.WEIGHT, codes[rows].T.tobytes()),
            (L.WEIGHT_SCALES, scales[rows].tobytes()),
            (L.GATE_WEIGHT, weight[:, r * SHARD : (r + 1) * SHARD].tobytes()),
            (L.IMAGE_MASK, mask.astype("u1").tobytes()),
        ):
            field = view(batch, arena.slice(start, len(payload)))
            batch.input(field, data=payload)
            initialized.append(field)
        sources.append(view(batch, arena.slice(0, extent)))
        n = L.directory(r)
        tables.append(view(batch, frames[r].slice(frames[r].nbytes - n, n)))
    roots = prepare_sram_peers(batch, name="Engram reduction", sources=sources, targets=tables[:LOOKUP_OWNERS])
    readers = prepare_sram_peers(
        batch, name="Engram readers", sources=sources[:LOOKUP_OWNERS], targets=tables[LOOKUP_OWNERS:]
    )
    initialized.extend(tables)
    return SramPeerBinding(roots.endpoints + readers.endpoints)


def prepare(batch, inputs, sites, device_ids, *, offset, observe, live=(), targets=None, group_id=0, abi=None):
    """Register the selected shards and their last-use regions in a single SRAM batch."""
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("invalid Engram Group")
    memories = (batch.worker.device_memory(),)
    x, initial = bind_residual(sites, inputs["x"])
    mask = image_mask(inputs)
    lookups = _lookups(inputs)
    codes, scales, weight = _prepare_weights(inputs)
    lengths = tuple(L.arena_bytes(r, observe, lookups[r][0] if r < LOOKUP_OWNERS else 0) for r in range(OWNERS))
    extra = (L.SHARD if initial else 0) + (L.SHARD if targets is None else 0)
    sizes = tuple(n + L.directory(r) + extra for r, n in enumerate(lengths))
    bases = _frames(batch, memories, sites, sizes, offset)
    frames = tuple(Endpoint(a, n, *site) for a, n, site in zip(bases, sizes, sites, strict=True))
    arenas = tuple(frame.slice(0, n) for frame, n in zip(frames, lengths, strict=True))
    if targets is None:
        y = tuple(frame.slice(n, L.SHARD) for frame, n in zip(frames, lengths, strict=True))
    else:
        y, _ = bind_residual(sites, dict(endpoints=targets))
    if initial:
        x = tuple(frame.slice(frame.nbytes - L.directory(r) - L.SHARD, L.SHARD) for r, frame in enumerate(frames))
    protected = list(live)
    if not initial:
        protected.extend((f"x[{r}]", e) for r, e in enumerate(x))
    writes = [(f"Engram[{r}]", a) for r, a in enumerate(frames)]
    if targets is not None:
        writes.extend((f"HC[{r}]", e) for r, e in enumerate(y))
    host_binding.validate(memories, device_ids, live=protected, writes=writes)
    storage.preflight(batch.worker, (storage.region(name, e.address, e.nbytes) for name, e in writes))
    if abi is not None:
        views = [view(batch, frame) for frame in frames]
        if not initial:
            views.extend(view(batch, endpoint, borrowed=True) for endpoint in x)
        if targets is not None:
            views.extend(view(batch, endpoint) for endpoint in y)
        abi.bind_operands(batch, views)
    initialized = []
    if initial:
        for e, payload in zip(x, initial, strict=True):
            field = view(batch, e)
            batch.input(field, data=payload)
            initialized.append(field)
    elif abi is None:
        for e in x:
            view(batch, e, borrowed=True)
    if targets is None:
        for e in y:
            batch.output(view(batch, e))

    outputs = _outputs(batch, y, arenas, observe)
    peers = _initialize(batch, frames, arenas, lookups, codes, scales, weight, mask, observe, initialized)
    storage.hold_static(batch, "Engram", initialized)
    arguments = _arguments(arenas, x, peers, y, device_ids, group_id, observe)
    return frames, arenas, x, outputs, peers, arguments
