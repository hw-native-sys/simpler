# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Engram table placement, HC shards and native publication dependencies."""

import struct

import numpy as np
from simpler.task_interface import TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.deployment import CORES, allocate_frames, pack_core_list, place_blocks, require_die
from .....common.peer_binding import SramPeerBinding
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
        any(sum(c == child for c, _ in placement) != 20 for child in range(4))
        or len({c for c, _ in placement[:LOOKUP_OWNERS]}) != 4
    ):
        raise ValueError("Engram needs 20 HC owners and one lookup source per Device")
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
    rows = place_blocks(_placement(owners), placement)
    return tuple((c, k, device_ids[c]) for c, k in rows)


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
    local = tuple(tuple(i for i, a in enumerate(arenas) if a.child == child) for child in range(4))
    words = tuple(word for ranks in local for word in pack_core_list(arenas[r].core for r in ranks))
    arguments = []
    for ranks in local:
        args = TaskArgs()
        for rank in ranks:
            args.add_tensor(arenas[rank].tensor(), TensorArgType.INOUT)
            args.add_tensor(x[rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(peers.endpoints[rank], TensorArgType.INPUT)
            args.add_tensor(y[rank].tensor(), TensorArgType.INOUT)
        for scalar in (group_id, int(observe), *ranks, *device_ids, *words):
            args.add_scalar(scalar)
        arguments.append(args)
    return tuple(arguments)


def _frames(batch, memories, sites, sizes, offset):
    if offset is not None:
        return tuple(memories[c].get_base_addr(coreid=k) + offset for c, k, _ in sites)
    ranks = tuple(tuple(i for i, s in enumerate(sites) if s[0] == c) for c in range(4))
    cores = tuple(tuple(sites[r][1] for r in group) for group in ranks)
    lengths = tuple(tuple(sizes[r] for r in group) for group in ranks)
    frames, _ = allocate_frames(batch, memories, cores, lengths)
    addresses = {
        r: addr for group, frame in zip(ranks, frames, strict=True) for r, addr in zip(group, frame, strict=True)
    }
    return tuple(addresses[r] for r in range(OWNERS))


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


def _initialize(batch, memories, device_ids, sites, frames, arenas, lookups, weights, observe, initialized):
    codes, scales, weight, mask = weights
    columns = np.arange(STREAMS + 1)[:, None] * HIDDEN + np.arange(SHARD)
    tables = []
    for r, arena in enumerate(arenas):
        batch.output(view(batch, arena.slice(0, L.NOTIFY)))
        batch.workspace(view(batch, arena.slice(L.NOTIFY, L.NOTIFY_BYTES)), data=0)
        batch.output(view(batch, arena.slice(L.PACKET, L.WEIGHT - L.PACKET)))
        if r < LOOKUP_OWNERS:
            if observe and r:
                batch.workspace(view(batch, arena.slice(L.ROWS, LOOKUP_TOKENS * HASH_COLS * 4)))
            batch.workspace(view(batch, arena.slice(arena.nbytes - L.LOOKUP_EXTRA, L.LOOKUP_EXTRA)))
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
        n = L.directory(r)
        tables.append(view(batch, frames[r].slice(frames[r].nbytes - n, n)))
    members = sorted((device_ids[c], k) for c, k, _ in sites)
    indices = [4 * members.index((ep.device_id, ep.core)) for ep in arenas]
    bases = [ep.address.base - memories[ep.child].get_base_addr(coreid=ep.core).base for ep in arenas]
    ranks_bytes = struct.pack(f"<{OWNERS}I", *indices)
    stats_bufs = b"".join(
        struct.pack(
            "<8I",
            base + L.STATS_PARTIAL,
            1024,
            base + L.STATS_TOTAL,
            1024,
            base + L.STATS_SCRATCH,
            2048,
            base + L.NOTIFY + 64,
            13,
        )
        for base in bases
    )
    lookup_ranks = struct.pack(f"<{LOOKUP_OWNERS}I", *indices[:LOOKUP_OWNERS])
    pkt_ag_off = [arenas[r].nbytes - L.LOOKUP_EXTRA for r in range(LOOKUP_OWNERS)]
    pkt_ag_bufs = b"".join(
        reqs.pack_buffer(
            bases[r] + L.PACKET_SRC,
            12672,
            bases[r] + pkt_ag_off[r],
            50688,
            0,
            0,
            bases[r] + L.NOTIFY,
            2,
        )
        for r in range(LOOKUP_OWNERS)
    )
    bcast_by_dev = {}
    for c in range(4):
        root_r = next(r for r in range(LOOKUP_OWNERS) if sites[r][0] == c)
        dev_ranks = [root_r] + [r for r in range(OWNERS) if sites[r][0] == c and r != root_r]
        b_idx = struct.pack("<20I", *(indices[r] for r in dev_ranks))
        b_bufs = []
        for pos, r in enumerate(dev_ranks):
            if pos == 0:
                b_bufs.append(reqs.pack_buffer(bases[r] + pkt_ag_off[r], 50688, bases[r] + L.PACKET, 50688, 0, 0, 0, 0))
            else:
                b_bufs.append(reqs.pack_buffer(0, 0, bases[r] + L.PACKET, 50688, 0, 0, bases[r] + L.NOTIFY + 32, 1))
        bcast_by_dev[c] = b_idx + b"".join(b_bufs)
    rows_gather_bufs = b"".join(
        reqs.pack_buffer(
            bases[r] + L.ROW_SRC,
            192,
            bases[r] + L.ROWS if r == 0 else 0,
            768 if r == 0 else 0,
            bases[r] + pkt_ag_off[r] + 50688 if reqs.gather_requirements(4, r, 192)[0] else 0,
            reqs.gather_requirements(4, r, 192)[0],
            bases[r] + L.NOTIFY + 40 if reqs.gather_requirements(4, r, 192)[1] else 0,
            reqs.gather_requirements(4, r, 192)[1],
        )
        for r in range(LOOKUP_OWNERS)
    )
    for r, table in enumerate(tables):
        payload = ranks_bytes + stats_bufs + lookup_ranks + pkt_ag_bufs + bcast_by_dev[sites[r][0]] + rows_gather_bufs
        batch.input(table, data=payload)
        initialized.append(table)
    return SramPeerBinding(tuple(t.tensor for t in tables))


def prepare(batch, inputs, sites, device_ids, *, offset, observe, live=(), targets=None, group_id=0):
    """Register the selected shards and their last-use regions in a single SRAM batch."""
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("invalid Engram Group")
    memories = require_die(batch.worker, device_ids)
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
    initialized = []
    if initial:
        for e, payload in zip(x, initial, strict=True):
            field = view(batch, e)
            batch.input(field, data=payload)
            initialized.append(field)
    else:
        for e in x:
            view(batch, e, borrowed=True)
    if targets is None:
        for e in y:
            batch.output(view(batch, e))

    outputs = _outputs(batch, y, arenas, observe)
    peers = _initialize(
        batch, memories, device_ids, sites, frames, arenas, lookups, (codes, scales, weight, mask), observe, initialized
    )
    storage.hold_static(batch, "Engram", initialized)
    arguments = _arguments(arenas, x, peers, y, device_ids, group_id, observe)
    return arenas, x, outputs, peers, arguments
