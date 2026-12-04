# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static TP36 placement and checkpoint upload for the Qwen3-1.7B decode kernel."""

import ctypes as ct
import json
import time
from contextlib import ExitStack

import torch
from safetensors import safe_open

from .gate_projection import (
    DOWN_ROUND_STEP,
    FFN_SPILL_BYTES,
    GATE_COLUMN_SPLIT,
    PES,
    attention_tail_cores,
    down_collectors,
    down_group_cores,
    down_tail_cores,
    ffn_first_shards,
    ffn_widths,
    gate_partners,
    prefer_local_gate_publishers,
    retained_down_prefix,
)
from .output_projection import OUTPUT_COLUMN_CUTS, OUTPUT_TAIL_BYTES, QKV_COLUMN_CUTS, output_compute_ranks

CORES, LAYERS, HIDDEN, HEAD, KV_HEADS, CONTEXT = 36, 28, 2048, 128, 8, 512
KV_PAGE_ROWS = (CONTEXT + PES - 1) // PES
VOCAB = 151936
INTERMEDIATE = 6144
ARCHIVE_BYTES_PER_BLOCK = 49
CONTEXT_ARCHIVE_BYTES_PER_BLOCK = 53
FFN_ARCHIVE_BYTES_PER_BLOCK = 53
HIDDEN_ARCHIVE_RANK = 5
SYNC_ROLES = 29
METADATA_BYTES = 8192
SCRATCH_OFFSET = 96 << 20
PHASES = (
    "EMBED",
    "QKV",
    "ATTENTION",
    "O_FFN_DOWN",
    "VOCAB",
    "LOCAL_BEST",
    "GREEDY",
)
KV_BYTES = LAYERS * KV_HEADS * 2 * CONTEXT * HEAD * 2
QKV_CORES, OUTPUT_ROWS_PER_CORE = 32, 128
DOWN_ROWS = HIDDEN // 4


class LayerWeights(ct.Structure):
    _fields_ = [
        (name, ct.c_uint64)
        for name in "pre_norm post_norm q0 q1 k v output q_norm k_norm gate up down ffn_width".split()
    ]


class Metadata(ct.Structure):
    _fields_ = [
        ("local_base", ct.c_uint64 * CORES),
        ("vocab_offset", ct.c_uint64),
        ("vocab_first", ct.c_uint64),
        ("vocab_count", ct.c_uint64),
        ("final_norm", ct.c_uint64),
        ("layers", LayerWeights * LAYERS),
        ("initial_layer", ct.c_uint64),
        ("down_cuts", (ct.c_uint32 * 5) * LAYERS),
        ("gate_partners", (ct.c_int8 * CORES) * LAYERS),
        ("ffn_collectors", (ct.c_uint8 * 4) * LAYERS),
        ("down_ranks", ((ct.c_uint8 * PES) * PES) * LAYERS),
        ("down_position", ct.c_uint8 * LAYERS),
        ("ffn_first_shards", (ct.c_uint8 * 4) * LAYERS),
        ("down_prefixes", (ct.c_uint16 * 2) * LAYERS),
    ]


class Scratch(ct.Structure):
    _fields_ = (
        [
            (name, ct.c_uint16 * count)
            for name, count in (
                ("hidden", HIDDEN),
                ("normalized", HIDDEN),
                ("after_attention", HIDDEN),
                ("qkv_fragment", 128),
                ("gathered", 4 * HEAD),
                ("prepared", 4 * HEAD),
                ("context", 2 * HEAD),
                ("output_input", HIDDEN),
                ("output_shard", OUTPUT_ROWS_PER_CORE),
                ("ffn", 192),
                ("ffn_input", INTERMEDIATE),
            )
        ]
        + [(name, ct.c_float * count) for name, count in (("scores", 2 * CONTEXT), ("weighted", 4 * 2 * HEAD))]
        + [
            ("kv_page", ct.c_uint16 * (PES * KV_PAGE_ROWS * HEAD)),
            ("logits", ct.c_float * 4224),
            ("candidate", ct.c_uint64 * 4),
            ("best", ct.c_uint64),
            ("rms_partial", ct.c_float * 4),
            ("gemv_alignment", ct.c_uint8 * 8),
            ("gemv_store", ct.c_float * 128),
            ("ffn_tiles", ct.c_uint32 * (LAYERS * 4)),
            ("panel", ct.c_uint8 * (4 * 2 * 12288)),
            ("hidden_packet", ct.c_uint8 * (4 * 9 * 192 // 32 * FFN_ARCHIVE_BYTES_PER_BLOCK)),
            ("ffn_archive", ct.c_uint8 * (INTERMEDIATE // 32 * FFN_ARCHIVE_BYTES_PER_BLOCK)),
            ("context_archive", ct.c_uint8 * (2 * HEAD // 32 * CONTEXT_ARCHIVE_BYTES_PER_BLOCK)),
            ("attention_archive", ct.c_uint8 * (HIDDEN // 32 * ARCHIVE_BYTES_PER_BLOCK)),
            ("attention_fallback", ct.c_uint16 * HIDDEN),
            ("hidden_archive", ct.c_uint8 * (LAYERS * (HIDDEN // 32) * ARCHIVE_BYTES_PER_BLOCK)),
            ("hidden_fallback", ct.c_uint16 * (LAYERS * HIDDEN)),
            ("output_packet", ct.c_uint8 * (4 * ARCHIVE_BYTES_PER_BLOCK)),
            ("best_packet", ct.c_uint8 * 5),
            ("gate_carry", ct.c_uint16 * (2 * 384)),
            ("gate_records", ct.c_uint8 * (12 * 66)),
            ("gate_wire", ct.c_uint8 * 1536),
            ("gate_lengths", ct.c_uint16 * 4),
            ("output_column_input", ct.c_uint16 * HIDDEN),
            ("ffn_spill", ct.c_uint8 * (LAYERS * FFN_SPILL_BYTES)),
            ("output_tail_packet", ct.c_uint8 * (512 + OUTPUT_TAIL_BYTES)),
            ("score_max", ct.c_float * (PES * 2)),
        ]
    )


SCRATCH_BYTES = (ct.sizeof(Scratch) + 63) // 64 * 64
SINGLE_LAYER_SCRATCH_BYTES = (Scratch.best_packet.offset + Scratch.best_packet.size + 63) // 64 * 64


def root_core(layer):
    return (4 * layer + layer % 4) % CORES


def hidden_archive_core(layer, lane, column_groups=False):
    if column_groups:
        return down_tail_cores(layer, LAYERS - 1)[lane]
    return (root_core(layer) + lane * (QKV_CORES // 4) + HIDDEN_ARCHIVE_RANK) % CORES


def down_column_cuts(layer):
    widths = ffn_widths(layer)
    collector_edges = [sum(widths[:core]) for core in (9, 18, 27)]
    candidates = [[DOWN_ROUND_STEP * (5 * lane - (short < lane)) for lane in range(1, 4)] for short in range(4)]
    # A short final group reduces packed FFN traffic at the existing owners in these layers.
    if layer in (1, 10, 19, 22):
        edges = candidates[-1]
    else:
        edges = min(candidates, key=lambda cuts: (sum(abs(a - b) for a, b in zip(cuts, collector_edges)), cuts))
    return [0, *edges, INTERMEDIATE]


def put_qkv_weights(put, weights, attention, head, lane, partitioned):
    if partitioned:
        columns = QKV_COLUMN_CUTS[1:] if lane % 2 == 0 else QKV_COLUMN_CUTS[:2]
        pair = lane // 2 * 2
        for index in range(pair, pair + 2):
            field = ("q0", "q1", "k", "v")[index]
            projection = ("q", "q", "k", "v")[index]
            row = HEAD * (2 * head + index if index < 2 else head)
            put(weights, field, attention + f"{projection}_proj.weight", 0, row, row + HEAD, columns)
        if lane % 2 == 0:
            norm = "q_norm" if pair == 0 else "k_norm"
            put(weights, norm, attention + norm + ".weight")
    else:
        for n in range(2):
            start = HEAD * (2 * head + n) + 32 * lane
            put(weights, f"q{n}", attention + "q_proj.weight", 0, start, start + 32)
        start = HEAD * head + 32 * lane
        for name in ("k", "v"):
            put(weights, name, attention + f"{name}_proj.weight", 0, start, start + 32)
        if lane == 0:
            for name in ("q_norm", "k_norm"):
                put(weights, name, attention + f"{name}.weight")


def core_layout(core, checkpoint, sources, bases, *, head_owned_qkv=False, initial_layer=0):
    meta = Metadata()
    meta.local_base[:] = bases
    cursor = METADATA_BYTES
    shards = []

    def put(target, field, name, axis=None, low=0, high=0, columns=None):
        nonlocal cursor
        source = sources[checkpoint[name]].get_slice(name)
        shape = source.get_shape()
        if source.get_dtype() != "BF16":
            raise ValueError(f"{name} requires BF16 weights")
        if axis is not None:
            if not 0 <= low < high <= shape[axis]:
                raise ValueError(f"invalid partition of {name}")
            shape[axis] = high - low
        if columns is not None:
            if not 0 <= columns[0] < columns[1] <= shape[1]:
                raise ValueError(f"invalid column partition of {name}")
            shape[1] = columns[1] - columns[0]
        size = 2
        for dim in shape:
            size *= dim
        cursor = (cursor + 63) // 64 * 64
        setattr(target, field, cursor)
        record = dict(name=name, axis=axis, low=low, high=high, offset=cursor, bytes=size)
        if columns is not None:
            record["columns"] = columns
        shards.append(record)
        cursor += size

    for layer in range(LAYERS):
        weights = meta.layers[layer]
        prefix = f"model.layers.{layer}."
        put(weights, "pre_norm", prefix + "input_layernorm.weight")
        put(weights, "post_norm", prefix + "post_attention_layernorm.weight")
        role = (core - root_core(layer)) % CORES
        if role < QKV_CORES:
            head, lane = divmod(role, 4)
            attention = prefix + "self_attn."
            partitioned = head_owned_qkv and layer > initial_layer
            put_qkv_weights(put, weights, attention, head, lane, head_owned_qkv)
            output_ranks = output_compute_ranks(partitioned)
            if role in output_ranks:
                index = output_ranks.index(role)
                group, lane = divmod(index, 4)
                rows = DOWN_ROWS if head_owned_qkv else OUTPUT_ROWS_PER_CORE
                start = (lane if head_owned_qkv else index) * rows
                columns = OUTPUT_COLUMN_CUTS[group : group + 2] if head_owned_qkv else None
                put(weights, "output", attention + "o_proj.weight", 0, start, start + rows, columns)
        widths = ffn_widths(layer)
        meta.down_cuts[layer][:] = down_column_cuts(layer)
        weights.ffn_width = widths[core]
        start = sum(widths[:core])
        layer_root = root_core(layer)
        down_tail = (
            down_tail_cores(layer, LAYERS - 1, initial_layer) if head_owned_qkv else down_group_cores(layer, PES - 1)
        )
        down_groups = [down_group_cores(layer, group, down_tail if head_owned_qkv else ()) for group in range(PES)]
        for group, lanes in enumerate(down_groups):
            meta.down_ranks[layer][group][:] = [(owner - layer_root) % CORES for owner in lanes]
        down_positions = {
            owner: (group, lane) for group, lanes in enumerate(down_groups) for lane, owner in enumerate(lanes)
        }
        meta.down_position[layer] = 255
        partners = [0] * CORES
        if head_owned_qkv:
            attention_tail = attention_tail_cores(layer, initial_layer)
            partners = gate_partners(layer, down_tail, attention_tail)
            prefer_local_gate_publishers(layer, partners, attention_tail, down_tail)
        meta.gate_partners[layer][:] = partners
        collectors = down_collectors(layer, partners, down_tail)
        meta.ffn_collectors[layer][:] = collectors
        if head_owned_qkv:
            meta.ffn_first_shards[layer][:] = ffn_first_shards(
                layer, meta.down_cuts[layer], partners, collectors, down_tail
            )
        partner = partners[core]
        stop = start + widths[core]
        columns = None
        if partner:
            other = abs(partner) - 1
            first_core, last_core = sorted((core, other))
            start, stop = sum(widths[:first_core]), sum(widths[: last_core + 1])
            columns = (0, GATE_COLUMN_SPLIT) if partner > 0 else (GATE_COLUMN_SPLIT, HIDDEN)
        for name in ("gate", "up"):
            put(weights, name, prefix + f"mlp.{name}_proj.weight", 0, start, stop, columns)
        if core in down_positions:
            group, lane = down_positions[core]
            meta.down_position[layer] = group * PES + lane
            if head_owned_qkv:
                cuts = meta.down_cuts[layer]
                band = core // (CORES // PES)
                down_prefix = retained_down_prefix(
                    layer,
                    group,
                    core,
                    cuts,
                    partners,
                    collectors[band],
                    meta.ffn_first_shards[layer][band],
                    include_singletons=True,
                    include_segments=True,
                )
                if down_prefix is not None:
                    meta.down_prefixes[layer][:] = down_prefix
                put(
                    weights,
                    "down",
                    prefix + "mlp.down_proj.weight",
                    0,
                    lane * DOWN_ROWS,
                    (lane + 1) * DOWN_ROWS,
                    (cuts[group], cuts[group + 1]),
                )
            else:
                start = (group * PES + lane) * OUTPUT_ROWS_PER_CORE
                put(weights, "down", prefix + "mlp.down_proj.weight", 0, start, start + OUTPUT_ROWS_PER_CORE)
    put(meta, "final_norm", "model.norm.weight")
    meta.vocab_first = VOCAB // 32 * core // CORES * 32
    end = VOCAB // 32 * (core + 1) // CORES * 32
    meta.vocab_count = end - meta.vocab_first
    put(meta, "vocab_offset", "model.embed_tokens.weight", 0, meta.vocab_first, end)
    if cursor > SCRATCH_OFFSET:
        raise ValueError(f"Core {core}: weights end at {cursor}, scratch begins at {SCRATCH_OFFSET}")
    return meta, shards, cursor


def upload_weights(worker, windows, model, initial_layer=0, *, head_owned_qkv=False):
    if ct.sizeof(Metadata) > METADATA_BYTES:
        raise ValueError("Qwen weight index exceeds its SRAM reservation")
    checkpoint = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    bases = [window.base for window in windows]
    layout, metadata = [], []
    with ExitStack() as stack:
        sources = {
            name: stack.enter_context(safe_open(str(model / name), framework="pt")) for name in set(checkpoint.values())
        }
        for core, window in enumerate(windows):
            local, shards, end = core_layout(
                core, checkpoint, sources, bases, head_owned_qkv=head_owned_qkv, initial_layer=initial_layer
            )
            if SCRATCH_OFFSET + SCRATCH_BYTES > window.nbytes:
                raise ValueError(f"scratch exceeds Core {core} application capacity")
            # Each core receives one packed image containing its row-major weight shards.
            local.initial_layer = initial_layer
            image = torch.zeros(end, dtype=torch.uint8)
            image[: ct.sizeof(local)] = torch.frombuffer(bytearray(local), dtype=torch.uint8)
            for shard in shards:
                data = sources[checkpoint[shard["name"]]].get_slice(shard["name"])
                axis, lo, hi = shard["axis"], shard["low"], shard["high"]
                if "columns" in shard:
                    first, end_col = shard["columns"]
                    t = data[lo:hi, first:end_col]
                else:
                    t = data[:] if axis is None else (data[lo:hi] if axis == 0 else data[:, lo:hi])
                image.narrow(0, shard["offset"], shard["bytes"]).copy_(t.contiguous().view(torch.uint8).flatten())
            started = time.monotonic_ns()
            worker.copy_to(window, image)
            finished = time.monotonic_ns()
            layout.append(
                {
                    "core_id": core,
                    "application_bytes": window.nbytes,
                    "weight_end": end,
                    "metadata_bytes": ct.sizeof(local),
                    "weights": shards,
                    "base": window.base,
                    "weight_bytes": sum(shard["bytes"] for shard in shards),
                    "weight_shards": len(shards),
                    "host_copy": {"offset": 0, "bytes": end, "begin_ns": started, "end_ns": finished},
                    "scratch_offset": SCRATCH_OFFSET,
                    "scratch_bytes": SCRATCH_BYTES,
                }
            )
            metadata.append(local)
    return metadata, layout
