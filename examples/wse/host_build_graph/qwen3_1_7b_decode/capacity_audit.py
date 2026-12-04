# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Audit the actual 28-layer WSE deployment against the checkpoint, kernel ABI and simulator spec."""

import argparse
import ctypes
import hashlib
import json
import math
import re
import struct
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler

from .gate_projection import (
    DOWN_LOCAL_READY_SLOT,
    FFN_NORM_READY,
    FFN_SHARD_READY,
    FFN_SPILL_BYTES,
    GATE_CARRY_READY,
    GATE_COLUMN_SPLIT,
    GATE_PART_DONE,
    decode_ffn_spill,
    direct_ffn_packet,
    down_group_cores,
    down_local_prefix,
    down_residual_refetches,
    ffn_packet_spans,
    ffn_row_bounds,
    gate_carry_fragments,
    gate_carry_rows,
    gate_columns,
    gate_input_span,
    gate_partners,
    local_ffn_rows,
)
from .output_projection import (
    attention_lane_core,
    context_readers,
    context_segments,
    down_carry_interval,
    output_carry_bytes,
    output_carry_pes,
    output_core,
    output_packet_pes,
    output_placements,
    output_residual_refetches,
    output_tail_carry_parts,
    output_tail_ranks,
    output_tail_route,
    packed_columns,
    qkv_carry_sizes,
    qkv_columns,
    qkv_input_span,
    residual_source_row,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def intervals(rows, low, high, label):
    previous = low
    for start, end, item in sorted(rows):
        require(previous <= start < end <= high, f"{label}: overlap or out of bounds at {item} [{start},{end})")
        previous = end
    return previous


def header(path):
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return 8 + size, json.loads(handle.read(size))


def digest(path, offset=0, size=None):
    with path.open("rb") as handle:
        handle.seek(offset)
        size = path.stat().st_size - offset if size is None else size
        result = hashlib.sha256()
        while size:
            block = handle.read(min(size, 8 << 20))
            require(block, f"Truncated input {path.name}")
            size -= len(block)
            result.update(block)
    return result.hexdigest()


def down_weight_coverage(name, shards, shape, column_cuts, down_tail, recorded_groups=()):
    layer = int(name.split(".")[2])
    cuts = column_cuts[layer]
    require(
        name.endswith("mlp.down_proj.weight")
        and shape == [2048, 6144]
        and len(shards) == 16
        and len(cuts) == 5
        and cuts[0] == 0
        and cuts[-1] == 6144
        and all(b > a and 4 <= (b - a + 323) // 324 <= 5 for a, b in zip(cuts, cuts[1:]))
        and all(c % 324 == 0 for c in cuts[:-1]),
        "Invalid Down column coverage",
    )
    root = (4 * layer + layer % 4) % 36
    require(
        len(down_tail) == 4 and all((core - root) % 36 // 2 == 12 + lane for lane, core in enumerate(down_tail)),
        "Invalid owners for the final Down column group",
    )
    groups = recorded_groups or [
        down_group_cores(layer, group, down_tail, resident_placement=False) for group in range(4)
    ]
    require(
        len(groups) == 4
        and all(len(group) == 4 for group in groups)
        and tuple(groups[-1]) == tuple(down_tail)
        and len({core for group in groups for core in group if 0 <= core < 36}) == 16,
        f"{name} invalid Down owners",
    )
    expected = {
        (
            core,
            lane * 512,
            (lane + 1) * 512,
            (start, stop),
            (stop - start) * 512 * 2,
        )
        for group, (start, stop) in enumerate(zip(cuts, cuts[1:]))
        for lane, core in enumerate(groups[group])
    }
    observed = {(c, r["low"], r["high"], tuple(r["columns"]), r["bytes"]) for c, r in shards if r["axis"] == 0}
    require(observed == expected, f"{name} Down tile placement")


def output_weight_coverage(name, shards, shape, cuts, ranks):
    layer = int(name.split(".")[2])
    root = (4 * layer + layer % 4) % 36
    require(
        shape == [2048, 2048]
        and len(shards) == 16
        and len(cuts) == 5
        and cuts[0] == 0
        and cuts[-1] == 2048
        and all(0 < hi - lo <= 592 for lo, hi in zip(cuts, cuts[1:]))
        and all(c % 296 == 0 for c in cuts[:-1]),
        "Invalid output column coverage",
    )
    expected = {
        (output_core(root, 36, group, lane, 4, ranks), lane * 512, (lane + 1) * 512, (lo, hi), (hi - lo) * 1024)
        for group, (lo, hi) in enumerate(zip(cuts, cuts[1:]))
        for lane in range(4)
    }
    observed = {(c, r["low"], r["high"], tuple(r["columns"]), r["bytes"]) for c, r in shards if r["axis"] == 0}
    require(observed == expected, f"{name} output tile placement")


def qkv_weight_placement(names, core_count, qkv_cuts, first_partitioned):
    for layer in range(28):
        prefix = f"model.layers.{layer}.self_attn."
        root_core = (4 * layer + layer % 4) % core_count
        partitioned = qkv_cuts and layer >= first_partitioned
        for projection, lane, width in (("q", 0, 2), ("k", 2, 1), ("v", 3, 1)):
            if partitioned:
                pair = 0 if projection == "q" else 2
                expected = {
                    (
                        (root_core + 4 * head + pair + rank) % core_count,
                        128 * (head * width + member),
                        tuple(qkv_columns(rank, qkv_cuts)),
                    )
                    for head in range(8)
                    for rank in range(2)
                    for member in range(width)
                }
            else:
                expected = {
                    ((root_core + 4 * head + lane + member) % core_count, 128 * (head * width + member), ())
                    for head in range(8)
                    for member in range(width)
                }
            actual = names[prefix + projection + "_proj.weight"]
            require(
                len(actual) == len(expected)
                and {(c, shard["low"], tuple(shard.get("columns", ()))) for c, shard in actual} == expected
                and all(
                    shard["axis"] == 0
                    and shard["high"] - shard["low"] == 128
                    and shard["bytes"]
                    == 2 * 128 * (shard.get("columns", (0, 2048))[1] - shard.get("columns", (0, 2048))[0])
                    for _, shard in actual
                ),
                f"QKV head ownership for {projection} at layer {layer}",
            )
        for norm, lanes in (("q_norm", (0,) if partitioned else (0, 1)), ("k_norm", (2,))):
            expected = {(root_core + 4 * head + lane) % core_count for head in range(8) for lane in lanes}
            require({c for c, _ in names[prefix + norm + ".weight"]} == expected, "QKV norm placement")


def gate_weight_coverage(name, shards, shape, placement, cut):
    layer = int(name.split(".")[2])
    boundaries = ffn_row_bounds(layer)
    require(shape == [boundaries[-1], 2048] and len(shards) == len(placement[layer]), "Gate/up weight dimensions")
    expected = set()
    for core, partner in enumerate(placement[layer]):
        other = abs(partner) - 1 if partner else core
        start, stop = boundaries[min(core, other)], boundaries[max(core, other) + 1]
        low, high = gate_columns(partner, cut)
        expected.add((core, start, stop, (low, high), 2 * (high - low) * (stop - start)))
    observed = {
        (core, w["low"], w["high"], tuple(w.get("columns", (0, shape[1]))), w["bytes"])
        for core, w in shards
        if w["axis"] == 0
    }
    require(observed == expected, f"{name} Gate/up tile placement")


def check_gate_placement(layers, gate, cut):
    require(cut == GATE_COLUMN_SPLIT and len(gate) == len(layers), "Gate/up cuts or layer count")
    for layer, partners in zip(layers, gate, strict=True):
        require(
            list(map(abs, partners)) == list(map(abs, gate_partners(layer))),
            "Gate/up pair membership",
        )
        require(
            all(not peer or partners[abs(peer) - 1] * peer < 0 for peer in partners),
            "Gate/up pair must cover both column ranges",
        )


def checkpoint(root, reference, layout, manifest):
    head_owned = manifest.get("head_owned_qkv", False)
    column_cuts = manifest.get("down_column_cuts", ())
    hidden_owners = manifest.get("hidden_archive_cores", ())
    down_groups = manifest.get("down_group_cores", ())
    output_cuts = manifest.get("output_column_cuts", ())
    placements = output_placements(manifest, 4)
    qkv_cuts = manifest.get("qkv_column_cuts", ())
    first_partitioned = int(not manifest.get("embedding_qkv_columns", False))
    gate = manifest.get("gate_columns", ())
    gate_cut = manifest.get("gate_column_split", 0)
    if gate:
        check_gate_placement(manifest["layers"], gate, gate_cut)
    require(
        not placements
        or (
            len(placements) == len(manifest["layers"])
            and all(
                len(ranks) == len(set(ranks)) == 16
                and all(0 <= rank < 32 for rank in ranks)
                and all(rank % 2 == 0 for rank in ranks[:-4])
                and list(ranks[-4:]) == output_tail_ranks(layer != manifest["layers"][0])
                for layer, ranks in zip(manifest["layers"], placements, strict=True)
            )
        ),
        "Invalid output compute and residual placement",
    )
    index = read(root / "model.safetensors.index.json")["weight_map"]
    manifest = read(reference / "manifest.json")
    tensors = {}
    for file in sorted(set(index.values())):
        base, metadata = header(root / file)
        require(digest(root / file) == manifest["checkpoint_sha256"][file], f"Checkpoint hash mismatch: {file}")
        for key, t in metadata.items():
            if key == "__metadata__":
                continue
            lo, hi = t["data_offsets"]
            require(t["dtype"] == "BF16" and hi - lo == 2 * math.prod(t["shape"]), f"{key} storage")
            tensors[key] = (t["shape"], root / file, base + lo, hi - lo)
    names = defaultdict(list)
    for core in layout["cores"]:
        for shard in core["weights"]:
            names[shard["name"]].append((core["core_id"], shard))
    require(set(tensors) == set(index) == set(names) | {"lm_head.weight"}, "Incomplete checkpoint deployment")
    embed = tensors["model.embed_tokens.weight"]
    head = tensors["lm_head.weight"]
    require(embed[0] == head[0] and digest(*embed[1:]) == digest(*head[1:]), "Tied output weight differs")
    for name, shards in names.items():
        shape, _, _, size = tensors[name]
        if gate and name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
            gate_weight_coverage(name, shards, shape, gate, gate_cut)
            continue
        if column_cuts and name.endswith("mlp.down_proj.weight"):
            layer = int(name.split(".")[2])
            down_tail = hidden_owners[layer] if hidden_owners else down_group_cores(layer, 3)
            down_weight_coverage(name, shards, shape, column_cuts, down_tail, down_groups[layer] if down_groups else ())
            continue
        if output_cuts and name.endswith("self_attn.o_proj.weight"):
            ranks = placements[int(name.split(".")[2])] if placements else ()
            output_weight_coverage(name, shards, shape, output_cuts, ranks)
            continue
        partitioned_qkv = bool(
            qkv_cuts and name.startswith("model.layers.") and int(name.split(".")[2]) >= first_partitioned
        )
        if partitioned_qkv and name.endswith(
            ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
        ):
            continue
        axes = {s["axis"] for _, s in shards}
        require(len(axes) == 1, f"{name} inconsistent split axis")
        axis = axes.pop()
        if axis is None:
            copies = (
                16
                if head_owned and not partitioned_qkv and name.endswith("q_norm.weight")
                else 8
                if name.endswith(("q_norm.weight", "k_norm.weight"))
                else len(layout["cores"])
            )
            require(len({c for c, _ in shards}) == len(shards) == copies, f"{name} duplicate or missing replica")
            require(all(s["bytes"] == size for _, s in shards), f"{name} short replica")
            continue
        cursor = 0
        for _, s in sorted(shards, key=lambda row: row[1]["low"]):
            start, end = s["low"], s["high"]
            require(start == cursor < end <= shape[axis], f"{name} incomplete or duplicate checkpoint shard")
            require(s["bytes"] * shape[axis] == size * (end - start), f"{name} shard size")
            cursor = end
        require(cursor == shape[axis], f"{name} missing tail")
    if head_owned:
        qkv_weight_placement(names, len(layout["cores"]), qkv_cuts, first_partitioned)
    prefix = reference / "prefix.safetensors"
    base, data = header(prefix)
    ids = data["input_ids"]
    lo, hi = ids["data_offsets"]
    require(ids["shape"] == [511] and ids["dtype"] == "I64", "Prefix IDs")
    require(digest(prefix, base + lo, hi - lo) == manifest["input_ids_sha256"], "Prefix ID hash")
    history = 0
    for name in ("key", "value"):
        t = data[name]
        lo, hi = t["data_offsets"]
        require(t["shape"] == [28, 511, 8, 128] and t["dtype"] == "BF16", f"Prefix {name}")
        require(hi - lo == 2 * math.prod(t["shape"]) and base + hi <= prefix.stat().st_size, "Prefix storage")
        history += hi - lo
    return {
        "files_sha256": manifest["checkpoint_sha256"],
        "tensors_in_checkpoint": len(tensors),
        "deployed_tensor_names": len(names),
        "tied_head_equals_embedding": True,
        "shards_and_replicas": sum(map(len, names.values())),
        "prefix_ids_sha256": manifest["input_ids_sha256"],
        "prefix_tokens": 511,
        "prefix_kv_bytes": history,
        "append_kv_bytes": 2 * 28 * 8 * 128 * 2,
    }


def kernel_layout(layout, manifest):
    kernels = Path(__file__).parent / "kernels"
    fields = [f["name"] for f in layout["scratch"] if not f["name"].endswith("_alignment")]
    require(all(re.fullmatch(r"[a-z_][a-z_0-9]*", f) for f in fields), "Unexpected scratch field")
    metadata_end = "offsetof(Metadata, down_prefixes)"
    if manifest.get("down_local_prefix"):
        metadata_end += " + sizeof(Metadata::down_prefixes)"
    if not manifest.get("down_group_cores"):
        # Older captures store just the four tail ranks for each layer.
        metadata_end += (
            " - sizeof(Metadata::down_ranks) - sizeof(Metadata::down_position) + sizeof(uint8_t[LAYERS][PES])"
        )
    expressions = {
        "scratch_bytes": "sizeof(Scratch)"
        if "ffn_spill" in fields
        else "(offsetof(Scratch, ffn_spill) + 63) / 64 * 64"
        if "output_column_input" in fields
        else "(offsetof(Scratch, output_column_input) + 63) / 64 * 64",
        "metadata_bytes": f"({metadata_end} + alignof(Metadata) - 1) / alignof(Metadata) * alignof(Metadata)",
        "scratch_offset": "SCRATCH_OFFSET",
        "sync_bytes": "SYNC_BYTES",
        "pes": "PES",
        "tile_count": "gemv::TILE_COUNT",
        "Mat": "gemv::L1_BYTES",
        "Left": "gemv::LEFT_BYTES",
        "Right": "gemv::RIGHT_BYTES",
        "Acc": "gemv::ACC_BYTES",
        "acc_slot_bytes": "gemv::ACC_SLOT_BYTES",
    }
    # Compile the addresses used by the case's actual TASSIGN calls for both ping-pong slots.
    # Unrecognized addressing expressions fail the audit instead of using an estimated offset.
    assignments = re.findall(r"\bTASSIGN\(\s*(\w+)\s*,\s*([^;)]+)\);", (kernels / "gemv.h").read_text())
    require(
        len(assignments) == 5 and {tile for tile, _ in assignments} == {"wm", "xm", "left", "right", "acc"},
        "Unexpected GEMV Tile assignments",
    )
    for tile, expression in assignments:
        require(re.fullmatch(r"(?:ACC_SLOT_BYTES|slot|[+*0-9\s])+", expression), "Unknown Tile addressing expression")
        slots = range(2) if tile in ("wm", "xm", "acc") else range(1)
        for slot in slots:
            expression_at_slot = re.sub(r"\bslot\b", str(slot), expression)
            expressions[f"{tile}{slot}"] = expression_at_slot.replace("ACC_SLOT_BYTES", "gemv::ACC_SLOT_BYTES")
    expressions["w_bytes"] = "sizeof(Scratch::Panel::weights)"
    expressions["x_bytes"] = "sizeof(Scratch::Panel::input)"
    for name in fields:
        expressions[name + "_offset"] = f"offsetof(Scratch, {name}) + SCRATCH_OFFSET"
        expressions[name + "_bytes"] = f"sizeof(Scratch::{name})"
    code = "\n".join(f"out[{i}] = {expr};" for i, expr in enumerate(expressions.values()))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        cpp = path / "resources.cpp"
        cpp.write_text(
            '#include "gemv.h"\n#include <cstddef>\nusing namespace qwen;\n'
            'extern "C" void qwen_resources(uint64_t *out) {\n' + code + "\n}\n"
        )
        image = KernelCompiler("wsesim").compile_incore(str(cpp), core_type="", extra_include_dirs=[str(kernels)])
        elf = path / "resources.so"
        elf.write_bytes(image)
        values = (ctypes.c_uint64 * len(expressions))()
        ctypes.CDLL(str(elf)).qwen_resources(values)
    abi = dict(zip(expressions, values))
    for f in layout["scratch"]:
        name = f["name"]
        if name in fields:
            require((f["offset"], f["bytes"]) == (abi[name + "_offset"], abi[name + "_bytes"]), f"Kernel ABI: {name}")
    require(layout["scratch_offset"] == abi["scratch_offset"], "Scratch base differs from kernel")
    require((layout["sync"]["offset"], layout["sync"]["bytes"]) == (0, abi["sync_bytes"]), "Kernel sync ABI")

    def span(address, width, name):
        return (abi[address], abi[address] + abi[width], name)

    banks = {
        "Mat": [
            span("wm0", "w_bytes", "W0"),
            span("wm1", "w_bytes", "W1"),
            span("xm0", "x_bytes", "X0"),
            span("xm1", "x_bytes", "X1"),
        ],
        "Left": [span("left0", "Left", "A")],
        "Right": [span("right0", "Right", "B")],
        "Acc": [span("acc0", "acc_slot_bytes", "C0"), span("acc1", "acc_slot_bytes", "C1")],
    }
    for bank, spans in banks.items():
        require(intervals(spans, 0, abi[bank], bank) == abi[bank], f"PTO bank use: {bank}")
    count = sum(map(len, banks.values()))
    total = sum(abi[b] for b in banks)
    require(count == abi["tile_count"], "PTO tile count")
    pes = abi["pes"]
    return abi, {
        "banks_per_pe": banks,
        "slots_per_pe": count,
        "bytes_per_pe": total,
        "slots_per_core": count * pes,
        "bytes_per_core": total * pes,
        "slot_limit_per_core": 256,
        "byte_limit_per_core": 2 << 20,
        "gemv_header_sha256": digest(kernels / "gemv.h"),
    }


def core_placement(layout, abi, hw, reserve):
    cores = []
    capacity = hw["sram_bytes_per_core"]
    app = capacity - reserve
    fields = [(f["offset"], f["offset"] + f["bytes"], f["name"]) for f in layout["scratch"]]
    scratch = abi["scratch_offset"]
    scratch_end = scratch + abi["scratch_bytes"]
    intervals(fields, scratch, scratch_end, "operator scratch")
    require(0 < len(layout["cores"]) <= hw["core_count"], "Core count")
    for cid, c in enumerate(layout["cores"]):
        require(
            (c["core_id"], c["capacity"], c["reserve"], c["application_bytes"]) == (cid, capacity, reserve, app),
            f"Core {cid} capacity",
        )
        require(
            (c["metadata_bytes"], c["scratch_offset"], c["scratch_bytes"])
            == (abi["metadata_bytes"], scratch, abi["scratch_bytes"]),
            f"Core {cid} layout ABI",
        )
        weights = [(w["offset"], w["offset"] + w["bytes"], w["name"]) for w in c["weights"]]
        require(all(s % 64 == 0 for s, _, _ in weights), f"Core {cid} weight alignment")
        weight_end = intervals(weights, abi["metadata_bytes"], scratch, f"Core {cid} weights")
        weight_bytes = sum(e - s for s, e, _ in weights)
        require(
            (weight_end, weight_bytes, len(weights)) == (c["weight_end"], c["weight_bytes"], c["weight_shards"]),
            f"Core {cid} upload totals",
        )
        require((c["host_copy"]["offset"], c["host_copy"]["bytes"]) == (0, weight_end), f"Core {cid} initial image")
        require(scratch_end <= app, f"Core {cid} scratch overlaps reserve")
        cores.append(
            {
                "core_id": cid,
                "weight_shards": len(weights),
                "weight_bytes": weight_bytes,
                "weights_end": weight_end,
                "gap_before_scratch": scratch - weight_end,
                "scratch_end": scratch_end,
                "gap_before_reserve": app - scratch_end,
                "peak_runtime_used": 0,
            }
        )
    return cores


def global_kv_window(kv, sram, hw):
    home = sram["global_memory"]
    window = (kv["base"], kv["window_bytes"])
    require(kv["base"] > 0 and (home["base"], home["bytes"]) == window, "Decode global window")
    result = {"bytes": kv["bytes"], "capacity": kv["window_bytes"], "axes": kv["axes"]}
    if "device_id" in sram or "gm_domain_id" in home or "global_memory_windows" in sram:
        device, domain = sram["device_id"], home["gm_domain_id"]
        require(device >= 0 and domain >= 0, "Invalid decode GM domain")
        if "devices_per_gm_domain" in hw:
            require(domain == device // hw["devices_per_gm_domain"], "Decode GM home domain")
        if "global_memory_windows" in sram:
            mapped = [(w["base"], w["bytes"]) for w in sram["global_memory_windows"] if w["gm_domain_id"] == domain]
            require(mapped == [window], "Decode KV must use the device's mapped home GM window")
        result.update(device_id=device, gm_domain_id=domain)
    return result


def calendars(run, cores, layout, sram, hw, reserve, resident=False, tail=False):
    counts = Counter()
    words_used = set()
    plan = read(run / "phase_names.json")
    task_layers = {row["task_id"]: row["layer"] for row in plan}
    decode = [row["task_id"] for row in plan if row["name"] == "DECODE"]
    require(len(decode) == int(resident), "Resident decoder task count")
    layer_rows = Counter()
    cal = read(run / "calendar.json")
    sync = sram["sync_memory"]
    start = hw["kernel_sync_sram_bytes"]
    capacity = start + hw["calendar_sync_sram_bytes"]
    end = start + sync["calendar_bytes"]
    dma_offset = sync.get("dma_offset", capacity)
    dma_bytes = sync.get("dma_bytes_per_core", 0) * hw["core_count"]
    require(
        (sync["kernel_bytes"], sync["calendar_offset"], sync["bytes"]) == (start, start, capacity)
        and start < end == dma_offset <= capacity
        and dma_offset + dma_bytes == capacity,
        "Decode sync SRAM boundary",
    )
    if dma_bytes:
        require(
            sync["dma_bytes_per_core"] == hw["pe_per_core"] * sync["dma_slots_per_pe"] * sync["dma_word_bytes"],
            "Decode DMA completion word layout",
        )
    words = sync["words"]
    require(words == cal["sync_words"], "Decode calendar descriptor mismatch")
    by_offset = {word["offset"]: word for word in words}
    spans = []
    for word in words:
        pos = word["offset"]
        require(
            pos % 4 == 0 and word["bytes"] == 4 and word["target"] > word["initial"] == 0,
            "Decode calendar word",
        )
        spans.append((pos, pos + 4, word["role"]))
    high = intervals(spans, start, end, "Decode calendar words")
    words_used.update(by_offset)
    by_core = defaultdict(list)
    for section in sram["sections"]:
        cid = section["owner"]
        require(0 <= cid < hw["core_count"], "Decode section owner")
        by_core[cid].append((section["address"], section["address"] + section["bytes"], section["name"]))
        counts[section["name"]] += 1
    require(len(sram["cores"]) == len(cal["pes"]) == hw["core_count"], "Decode physical cores")
    require(all(not rows for core in cal["pes"][len(cores) :] for rows in core), "Decode scheduled an unused core")
    pe_rows = 0
    for cid, c in enumerate(sram["cores"]):
        top = c["base"] + hw["sram_bytes_per_core"]
        require(
            (c["owner"], c["reserve"], c["capacity"], c["runtime_base"])
            == (cid, reserve, hw["sram_bytes_per_core"], top - reserve),
            f"Decode core {cid} reserve",
        )
        used = c["runtime_used"]
        require(0 < used <= reserve, "Decode core {cid} high water")
        intervals(by_core[cid], top - used, top, "Decode Core {cid} runtime")
        require(
            any(s == c["control_address"] and name == "core_control" for s, _, name in by_core[cid]),
            "Control location",
        )
        if cid < len(cores):
            require(c["base"] == layout["cores"][cid]["base"], f"Decode core {cid} base")
            cores[cid]["peak_runtime_used"] = used
        require(len(cal["pes"][cid]) == hw["pe_per_core"], "Calendar PE count")
        for pid, rows in enumerate(cal["pes"][cid]):
            if resident and cid < len(cores):
                require(sum(row["task"] == decode[0] for row in rows) == 1, "Resident decoder PE placement")
            for row in rows:
                require((row["core_id"], row["pe_id"]) == (cid, pid), "Calendar issuer")
                require(all(by_offset.get(w["offset"]) == w for w in row["sync_waits"]), "Undeclared calendar wait")
                layer_rows[task_layers[row["task"]]] += 1
            pe_rows += len(rows)
    expected_layers = {0} if tail else {0, 27} if resident else set(range(28))
    require(set(layer_rows) == expected_layers, "Unexpected calendar layer anchors")
    return {
        "layers": [{"layer": layer, "pe_calendar_rows": rows} for layer, rows in sorted(layer_rows.items())],
        "submissions": 1,
        "calendar_word_count": len(words),
        "calendar_end_offset": high,
        "calendar_limit_offset": end,
        "dma_completion_bytes": dma_bytes,
        "pe_calendar_rows": pe_rows,
        "reserve_section_count": len(sram["sections"]),
        "reserve_sections_by_kind": dict(counts),
        "distinct_calendar_word_offsets": len(words_used),
    }


def residual_column_bytes(cuts, begin, end, word, exponent_prefix):
    if not exponent_prefix:
        return sum(part[3] for part in packed_columns(cuts, begin, end, word))
    bounds = [begin, *(cut for cut in cuts if begin < cut < end), end]
    sizes = (word,) if len(bounds) == 2 else (word & 0xFFFF, word >> 16)
    for first, last, size in zip(bounds[:-1], bounds[1:], sizes, strict=True):
        columns = last - first
        if not 2 + columns + (columns + 3) // 4 <= size <= 1 + 2 * columns:
            return 0
    return sum(sizes)


def packed_archive_rows(
    rows,
    shards,
    owner,
    lane,
    consumers,
    max_bytes,
    extra_readers=(),
    cuts=(),
    *,
    last_writer=False,
    exponent_prefix=False,
):
    source = residual_source_row(rows, shards, owner, lane, last_writer)
    stores = [r for r in rows if r[4] and r[5] > shards]
    require(len(stores) == 1 and stores[0][2:4] == source[2:4], "Invalid packed archive publisher")
    ready, _, _, _, _, size = stores[0]
    if cuts:
        width = cuts[-1] // 4
        packed = residual_column_bytes(cuts, lane * width, (lane + 1) * width, size, exponent_prefix)
        require(0 < packed <= max_bytes + 1, "Invalid residual column records")
    else:
        require(size <= max_bytes, "Packed archive exceeds its static storage")
    clears = [r[0] for r in rows if r[4] and not r[5]]
    require(len(clears) == 1, "Packed archive reset count")
    receives = [r for r in rows if not r[4] and r[5] > shards]
    require(
        Counter(r[2:4] for r in receives) == Counter((c, lane) for c in consumers) + Counter(extra_readers)
        and all(ready <= r[1] <= clears[0] and r[5] == size for r in receives),
        "Packed archive consumers or lifetime",
    )
    require(source[1] <= ready <= clears[0], "Packed archive publication outside its source lifetime")
    if last_writer:
        writes = [r for r in rows if r[4] and 0 < r[5] <= shards]
        require(
            len(writes) == shards and {r[2:4] for r in writes} == {(owner, pe) for pe in range(shards)},
            "Residual shards were written by unexpected PEs",
        )
    return [r for r in rows if r[5] <= shards]


def archive_lanes(
    slots,
    geometry,
    role,
    coalesced,
    packed_bytes=0,
    column_groups=False,
    owners=(),
    *,
    manifest,
):
    layers, cores, pes, roles = geometry
    gate = manifest.get("gate_columns", ())
    cut = manifest.get("gate_column_split", 0)
    ffn_coalesced = manifest.get("ffn_coalesced_upload", False)
    hidden_owners = manifest.get("hidden_archive_cores", ())
    attention = role == 13
    last_writer = attention and manifest.get("residual_last_writer", False)
    band_width = cores // pes
    shards = (16 // pes if coalesced else 16) if attention else band_width
    for layer in range(layers):
        root = (4 * layer + layer % 4) % cores
        consumer_cores = range(cores) if attention else ((root + rank) % cores for rank in range(1, 32, 2))
        consumers = set(consumer_cores)
        reset_layer = min(layer + 1, layers - 1)
        reset_core = (root + (not column_groups)) % cores if attention else (4 * reset_layer + reset_layer % 4) % cores
        for lane in range(pes):
            if not attention and ffn_coalesced:
                shards = len(tuple(ffn_packet_spans(gate[layer], lane * band_width, (lane + 1) * band_width)))
            offset = ((layer * roles + role) * cores + root) * pes * 4 + lane * 4
            rows = slots.pop(offset, [])
            readers = consumers
            if column_groups and not attention:
                readers = {owners[layer][lane] if owners else min(c for c in consumers if c // shards == lane)}
            if packed_bytes:
                collector = (root + lane * 8) % cores if attention else min(c for c in consumers if c // shards == lane)
                if attention and owners:
                    collector = owners[layer][lane]
                extra = ()
                cuts = ()
                if attention and gate:
                    readers = {core for core in consumers if gate_input_span(gate[layer][core], cut, lane)}
                    down_tail = hidden_owners[layer] if hidden_owners else down_group_cores(layer, pes - 1)
                    extra = down_residual_refetches(down_tail[lane], gate[layer], cut, lane).keys()
                    cuts = (0, cut, 2048)
                rows = packed_archive_rows(
                    rows,
                    shards,
                    collector,
                    lane,
                    readers,
                    packed_bytes,
                    extra,
                    cuts,
                    last_writer=last_writer,
                    exponent_prefix=manifest.get("residual_exponent_prefix", False),
                )
                readers = set() if last_writer else {collector}
            writes = [(a, value) for a, _, _, _, store, value in rows if store and value]
            reads = [(b, core, pe, value) for _, b, core, pe, store, value in rows if not store]
            clears = [(a, core, pe) for a, _, core, pe, store, value in rows if store and not value]
            require(sorted(value for _, value in writes) == list(range(1, shards + 1)), "Archive lane publications")
            require(len(clears) == 1 and clears[0][1:] == (reset_core, lane), "Archive lane reset")
            require(
                len(reads) == len(readers)
                and {(core, pe, value) for _, core, pe, value in reads} == {(core, lane, shards) for core in readers},
                "Archive lane consumers",
            )
            last_publish = max(a for a, _ in writes)
            require(all(last_publish <= b <= clears[0][0] for b, _, _, _ in reads), "Archive lane lifetime")


def check_local_projection_records(records, expected, label="Local projection"):
    stores = [row for row in records if row[-1]]
    resets = [row for row in records if not row[-1]]
    require(
        sorted(row[-1] for row in stores) == list(range(1, len(expected) + 1))
        and {row[3] for row in stores} == set(expected),
        f"{label} publishers",
    )
    last = next(row for row in stores if row[-1] == len(expected))
    require(len(resets) == 1 and resets[0][3] == last[3] and last[1] <= resets[0][0], f"{label} reset")


def local_projection_lifetimes(
    slots, layers, cores, pes, roles, role, column_groups=False, output_columns=False, carry_pes=4, placements=()
):
    for layer in range(layers):
        root = (4 * layer + layer % 4) % cores
        for rank in range(32):
            ranks = placements[layer] if placements else ()
            width = output_packet_pes(rank, pes, column_groups, output_columns, carry_pes, ranks) if role == 15 else pes
            if not width:
                continue
            core = (root + rank) % cores
            base = ((layer * roles + role) * cores + core) * pes * 4
            for group, start in enumerate(range(0, pes, width)):
                check_local_projection_records(slots.pop(base + group * 4, []), range(start, start + width))


def projection_weight_groups(layout, layers, cuts, suffix, pes):
    groups = [[[None] * pes for _ in range(pes)] for _ in range(layers)]
    for core in layout["cores"]:
        for shard in core["weights"]:
            name = shard["name"]
            if not name.endswith(suffix):
                continue
            layer = int(name.split(".")[2])
            low, high = shard["low"], shard["high"]
            column, end = shard["columns"]
            require(shard["axis"] == 0 and 0 <= low < high <= 2048 and low % 512 == 0 and high - low == 512, name)
            require(column in cuts[layer][:-1], f"{name} invalid column start {column}")
            group = cuts[layer].index(column)
            require(end == cuts[layer][group + 1], f"{name} invalid column end {end}")
            lane = low // 512
            require(groups[layer][group][lane] is None, f"{name} duplicate group {group} lane {lane}")
            groups[layer][group][lane] = core["core_id"]
    for layer, rows in enumerate(groups):
        owners = {core for row in rows for core in row}
        require(None not in owners and len(owners) == pes * pes, f"{suffix} layer {layer} incomplete or shared owners")
    return groups


def projection_kernel_intervals(run):
    plan = {row["task_id"]: row for row in read(run / "phase_names.json")}
    calendar = read(run / "calendar.json")
    assigned = {
        (row["task"], row["core_id"], row["pe_id"], row["block"])
        for core in calendar["pes"]
        for lane in core
        for row in lane
        if plan[row["task"]]["name"] in ("OUTPUT_PROJECTION", "DOWN")
    }
    endpoints = defaultdict(dict)
    for event in read(run / "chip_swimlane_records.json")["pe_records"]:
        kind = event["kind"]
        if kind not in ("KERNEL_BEGIN", "KERNEL_END"):
            continue
        task = plan[event["task_id"]]
        if task["name"] not in ("OUTPUT_PROJECTION", "DOWN"):
            continue
        key = event["task_id"], event["core_id"], event["pe_id"], event["block_idx"]
        require(kind not in endpoints[key], f"Duplicate projection interval endpoint {key}")
        endpoints[key][kind] = event["monotonic_ns"]
    require(set(endpoints) == assigned and assigned, "Projection kernel intervals differ from the actual PE calendar")
    lanes = defaultdict(list)
    for (task, core, pe, block), edges in endpoints.items():
        require(len(edges) == 2, f"Missing projection interval endpoint for task {task} Core {core} PE {pe}")
        start, end = edges["KERNEL_BEGIN"], edges["KERNEL_END"]
        require(start < end, f"Invalid projection interval for task {task} Core {core} PE {pe}")
        lanes[core, pe].append((start, end, plan[task]))
    for (core, pe), records in lanes.items():
        records.sort(key=lambda row: row[0])
        require(
            all(previous[1] <= following[0] for previous, following in zip(records, records[1:])),
            f"Overlapping projection kernels on Core {core} PE {pe}",
        )
    return {key: ([row[0] for row in rows], rows) for key, rows in lanes.items()}


def projection_packet_scope(kernel_intervals, begin, end, layer, core, pe):
    starts, rows = kernel_intervals.get((core, pe), ((), ()))
    index = bisect_right(starts, begin) - 1
    require(index >= 0 and end <= rows[index][1], f"Packet word outside projection kernel Core {core} PE {pe}")
    task = rows[index][2]
    require(task["layer"] == layer, f"Packet word task layer differs for Core {core} PE {pe}")
    return task["name"], task.get("column_group")


def packet_lifetimes(slots, carries, geometry, output, down, carry_pes):
    _, cores, pes, roles = geometry
    phases = (("OUTPUT_PROJECTION", output, carry_pes, 25), ("DOWN", down, pes, 22))
    finished_output = {}
    for phase, placement, members, carry_role in phases:
        if phase == "OUTPUT_PROJECTION" and members == 1:
            continue
        for layer, groups in enumerate(placement):
            for group, owners in enumerate(groups[:-1]):
                for lane, core in enumerate(owners):
                    target = groups[group + 1][lane]
                    base = ((layer * roles + 15) * cores + core) * pes * 4
                    carry_base = ((layer * roles + carry_role) * cores + target) * pes * 4
                    for slot, first in enumerate(range(0, pes, members)):
                        address = base + slot * 4
                        records = slots.pop((phase, address), [])
                        expected = range(first, first + members)
                        label = f"{phase} packet L{layer} group {group} Core {core} slot {slot}"
                        require(
                            all(row[4] and row[2] == core and row[6] in (None, group) for row in records),
                            f"{label} wrong task or actor",
                        )
                        check_local_projection_records([row[:6] for row in records], expected, label)
                        last = next(row for row in records if row[5] == members)
                        reset = next(row for row in records if not row[5])
                        releases = [row for row in carries.get(carry_base + slot * 4, ()) if row[4] and row[5]]
                        require(
                            len(releases) == 1
                            and releases[0][2:4] == last[2:4]
                            and last[1] <= releases[0][0] <= releases[0][1] <= reset[0],
                            f"{label} carry release must follow the final publication and precede the reset",
                        )
                        earliest = 0
                        for begin, end, *_ in sorted((row for row in records if row[5]), key=lambda row: row[5]):
                            earliest = max(earliest, begin)
                            require(earliest <= end, f"{label} publications cannot be ordered")
                        finish = max(row[1] for row in records)
                        if phase == "OUTPUT_PROJECTION":
                            finished_output[address] = finish
                        elif address in finished_output:
                            require(
                                finished_output[address] <= min(row[0] for row in records),
                                f"{label} reused before reset",
                            )
    require(not slots, f"Unexpected projection packet word {next(iter(slots), None)}")


def context_lifetimes(slots, layers, cores, pes, roles, output_cuts=(), sliced_context=False, placements=()):
    for layer in range(layers):
        root = (4 * layer + layer % 4) % cores
        for head in range(8):
            leader = (root + head * pes) % cores
            offset = ((layer * roles + 18) * cores + leader) * pes * 4
            rows = slots.pop(offset, [])
            counts = [r for r in rows if r[4] and 0 < r[5] <= pes]
            require(
                {r[2:4] for r in counts} == {(leader, p) for p in range(pes)}
                and sorted(r[5] for r in counts) == list(range(1, pes + 1)),
                "Context merge publications",
            )
            _, merged, _, author, _, _ = next(r for r in counts if r[5] == pes)
            releases = [r for r in rows if r[4] and r[5] > pes]
            clears = [r for r in rows if r[4] and not r[5]]
            require(len(releases) == len(clears) == 1, "Context publish and reset count")
            ready, _, source, publisher, _, size = releases[0]
            clear, _, reset_core, reset_pe, _, _ = clears[0]
            require(
                (source, publisher) == (leader, author)
                and (reset_core, reset_pe) == (leader, (layer + head) % pes)
                and merged <= ready <= clear
                and context_segments(output_cuts if sliced_context else (), head, size),
                "Context packet bounds or lifetime",
            )
            receives = [r for r in rows if not r[4]]
            readers = (
                context_readers(output_cuts, head, root, cores, pes, placements[layer] if placements else ())
                if output_cuts
                else {((root + rank) % cores, head % pes) for rank in range(0, 32, 2)}
            )
            require(
                len(receives) == len(readers)
                and {r[2:4] for r in receives} == readers
                and all(ready <= r[1] <= clear and r[5] == size for r in receives),
                "Context consumers or lifetime",
            )


def check_output_carry_word(rows, source, target, members, *, tail=False):
    [release] = [r for r in rows if r[4] and r[5]]
    [clear] = [r for r in rows if r[4] and not r[5]]
    reads = [r for r in rows if not r[4]]
    readers = {(target, pe) for pe in members}
    require(
        release[2] == source
        and release[3] in members
        and (
            bool(output_tail_carry_parts(release[5]))
            if tail
            else output_carry_bytes(release[5], len(members)) is not None
        )
        and clear[2:4] == (target, members.start)
        and len(reads) == len(readers)
        and {r[2:4] for r in reads} == readers
        and all(release[0] <= r[1] <= clear[0] and r[5] == release[5] for r in reads),
        "Output carry lifetime",
    )


def output_carry_lifetimes(slots, layers, cores, pes, roles, carry_pes, placements, *, tail_carry=False):
    for layer in range(layers):
        root = (4 * layer + layer % 4) % cores
        for group in range(1, pes):
            for lane in range(pes):
                ranks = placements[layer] if placements else ()
                source = output_core(root, cores, group - 1, lane, pes, ranks)
                target = output_core(root, cores, group, lane, pes, ranks)
                base = ((layer * roles + 25) * cores + target) * pes * 4
                for slot, first in enumerate(range(0, pes, carry_pes)):
                    check_output_carry_word(
                        slots.pop(base + slot * 4, []),
                        source,
                        target,
                        range(first, first + carry_pes),
                        tail=tail_carry and output_tail_route(layer, group, lane, slot, pes),
                    )


def cross_layer_lifetimes(slots, layers, cores, pes, roles, manifest, residual_publishers):
    layer_calendar = manifest.get("layer_calendar", False)
    resident = manifest.get("resident_decoder", False)
    tail = manifest.get("resident_tail", False) or layer_calendar
    packed_residual = manifest.get("packed_residual", False)
    head_owned = manifest.get("head_owned_qkv", False)
    paired_context = manifest.get("paired_context", False)
    output_cuts = manifest.get("output_column_cuts", ())
    placements = output_placements(manifest, pes)
    qkv_cuts = manifest.get("qkv_column_cuts", ())
    shared_rms = manifest.get("shared_hidden_rms", False)
    last_writer = manifest.get("residual_last_writer", False)

    def check(offset, count, consumers, packed=None, extra_readers=(), cuts=()):
        rows = slots.pop(offset, [])
        if packed is not None:
            owner, lane, reader_cores = packed
            rows = packed_archive_rows(
                rows,
                count,
                owner,
                lane,
                reader_cores,
                1025 if shared_rms else 1029,
                extra_readers,
                cuts,
                last_writer=last_writer,
                exponent_prefix=manifest.get("residual_exponent_prefix", False),
            )
            consumers = int(not last_writer)
        writes = [(a, value) for a, _, _, _, store, value in rows if store and value]
        reads = [(b, value) for _, b, _, _, store, value in rows if not store]
        clears = [a for a, _, _, _, store, value in rows if store and not value]
        require(sorted(value for _, value in writes) == list(range(1, count + 1)), "Cross-layer publications")
        require(len(clears) == 1 and len(reads) == consumers, "Cross-layer consumers or reset")
        last = max(a for a, _ in writes)
        require(all(last <= b <= clears[0] and value == count for b, value in reads), "Cross-layer lifetime")

    def check_head_words(layer, root):
        projections = (0, 2, 3) if manifest.get("attention_query_pair_ready") else range(pes)
        for head in range(8):
            leader = (root + head * pes) % cores
            offset = ((layer * roles + 17) * cores + leader) * pes * 4
            if head_owned:
                for projection in projections:
                    check(offset + projection * 4, 1, pes if projection == 0 else 1)
            else:
                check(offset, pes * pes, pes)
            if resident and not (paired_context or output_cuts):
                offset = ((layer * roles + 18) * cores + leader) * pes * 4
                check(offset, pes, 16)

    first_attention_layer = int(not manifest.get("fused_first_attention", False))
    for layer in range(first_attention_layer, layers):
        previous = layer - 1
        previous_root = (4 * previous + previous % 4) % cores
        root = (4 * layer + layer % 4) % cores
        for lane in range(pes if layer else 0):
            offset = ((previous * roles + 16) * cores + previous_root) * pes * 4 + lane * 4
            owner = manifest["hidden_archive_cores"][previous][lane] if packed_residual else 0
            readers = {
                (root + rank) % cores for rank in range(32) if not qkv_cuts or qkv_input_span(rank, lane, qkv_cuts, pes)
            }
            packet = (owner, lane, readers) if packed_residual else None
            refetches = (
                {}
                if manifest.get("output_tail_carry")
                else output_residual_refetches(
                    root, cores, lane, pes, qkv_cuts, output_cuts, placements[layer] if placements else ()
                )
            )
            check(offset, 4, len(readers), packet, refetches.keys(), qkv_cuts)
        if not layer_calendar:
            check_head_words(layer, root)
    if paired_context or output_cuts:
        context_lifetimes(
            slots, layers, cores, pes, roles, output_cuts, manifest.get("output_context_slices", False), placements
        )
    if output_cuts:
        output_carry_lifetimes(
            slots,
            layers,
            cores,
            pes,
            roles,
            output_carry_pes(manifest, pes),
            placements,
            tail_carry=manifest.get("output_tail_carry", False),
        )
    if qkv_cuts:
        qkv_carry_lifetimes(
            slots, range(int(not manifest.get("embedding_qkv_columns", False)), layers), cores, pes, roles
        )
    if shared_rms:
        residual_rms_lifetimes(
            slots,
            manifest["hidden_archive_cores"],
            (cores, pes, roles),
            23,
            qkv_cuts,
            residual_publishers=residual_publishers,
        )
    if manifest.get("shared_attention_rms"):
        attention_cores = [
            [
                attention_lane_core(
                    (4 * layer + layer % 4) % cores,
                    cores,
                    lane,
                    pes,
                    output_cuts,
                    placements[layer] if placements else (),
                )
                for lane in range(pes)
            ]
            for layer in range(layers)
        ]
        residual_rms_lifetimes(
            slots,
            attention_cores,
            (cores, pes, roles),
            24,
            gate=manifest.get("gate_columns", ()),
            cut=manifest.get("gate_column_split", 0),
            last_publisher=manifest.get("attention_rms_last_publisher", False),
            residual_publishers=residual_publishers,
        )
    if tail:
        layer = layers - 1
        root = (4 * layer + layer % 4) % cores
        for lane in range(pes):
            owner = manifest["hidden_archive_cores"][layer][lane] if packed_residual else 0
            packet = (owner, lane, set(range(cores))) if packed_residual else None
            check(((layer * roles + 16) * cores + root) * pes * 4 + lane * 4, 4, cores, packet)
        if not layer_calendar:
            for core in range(cores):
                check(((layer * roles + 19) * cores + core) * pes * 4, pes, 0)
            check(((layer * roles + 20) * cores + root) * pes * 4, cores, 1)


def qkv_carry_lifetimes(slots, layers, cores, pes, roles):
    for layer in layers:
        root = (4 * layer + layer % 4) % cores
        for rank in range(0, 32, 2):
            target = (root + rank) % cores
            source = (target + 1) % cores
            offset = ((layer * roles + 26) * cores + target) * pes * 4
            rows = slots.pop(offset, [])
            [release] = [row for row in rows if row[4] and row[5]]
            [clear] = [row for row in rows if row[4] and not row[5]]
            reads = [row for row in rows if not row[4]]
            require(
                release[2] == source
                and clear[2] == target
                and qkv_carry_sizes(release[5], pes)
                and len(reads) == pes
                and {row[2:4] for row in reads} == {(target, pe) for pe in range(pes)}
                and all(release[0] <= row[1] <= clear[0] and row[5] == release[5] for row in reads),
                "QKV column carry lifetime",
            )


def residual_rms_lifetimes(
    slots,
    archive_cores,
    geometry,
    role,
    qkv_cuts=(),
    *,
    gate=(),
    cut=0,
    last_publisher=False,
    residual_publishers,
):
    cores, pes, roles = geometry

    def address(layer, owner, slot):
        return (((layer * roles + role) * cores + owner) * pes + slot) * 4

    def check(layer, owner, lane, publisher, consumers, reset):
        rows = slots.pop(address(layer, owner, lane), [])
        [store] = [r for r in rows if r[4] and r[5]]
        [clear] = [r for r in rows if r[4] and not r[5]]
        loads = [r for r in rows if not r[4]]
        require(
            store[2:4] == publisher
            and clear[2:4] == reset
            and store[5] & (1 << 31)
            and len(loads) == len(consumers)
            and {r[2:4] for r in loads} == consumers
            and all(store[0] <= r[1] <= clear[0] and r[5] == store[5] for r in loads),
            "Residual RMS lifetime",
        )
        return store[0], max(r[1] for r in loads)

    last = len(archive_cores) - 1
    sink = (4 * last + last % 4) % cores
    for layer, owners in enumerate(archive_cores):
        scale_core = owners[0]
        source = scale_core, 0
        kind = "attention" if role == 24 else "hidden"
        publishers = [residual_publishers.get((layer, kind, lane), (owner, lane)) for lane, owner in enumerate(owners)]
        reducer = publishers[0]
        if last_publisher:
            rows = slots.pop(address(layer, scale_core, 2), [])
            increments = [row for row in rows if row[4] and row[5]]
            [clear] = [row for row in rows if row[4] and not row[5]]
            require(
                len(rows) == pes + 1
                and sorted(row[5] for row in increments) == list(range(1, pes + 1))
                and {row[2:4] for row in increments} == set(publishers)
                and clear[2:4] == source
                and max(row[0] for row in increments) <= clear[0],
                "Attention RMS arrivals",
            )
            [reducer] = [row[2:4] for row in increments if row[5] == pes]
        first_lane = 0 if last_publisher else 1
        partials = [
            check(layer, owner, max(pe, 1), publishers[pe], {reducer}, (owner, pe))[1]
            for pe, owner in enumerate(owners[first_lane:], first_lane)
        ]
        root = (4 * layer + layer % 4) % cores
        following = (4 * (layer + 1) + (layer + 1) % 4) % cores
        readers = {
            (core, pe)
            for core in range(cores)
            if role == 24 or layer == last or (core - following) % cores < 32
            for pe in range(pes)
            if not qkv_cuts or layer == last or qkv_input_span((core - following) % cores, pe, qkv_cuts, pes)
            if not gate or gate_input_span(gate[layer][core], cut, pe)
        }
        reset = source if role == 24 else (sink, sink % pes)
        scale, _ = check(layer, scale_core if role == 24 else root, 0, reducer, readers, reset)
        require(max(partials) <= scale, "RMS publication precedes one of its partials")


def residual_rms_scope(word_layer, owner, write, value, cores, role):
    if role == 24:
        return (27, 4) if write and not value else (word_layer, 3)
    scale = owner == (4 * word_layer + word_layer % 4) % cores
    if write and not value:
        return 27, 6 if scale else 4
    if write or not scale:
        return word_layer, 3
    return (27, 4) if word_layer == 27 else (word_layer + 1, 1)


def pipeline_signal_scope(word_layer, role, write, value, resident, tail):
    clear = write and not value
    if role == 26:
        return word_layer, 1
    if tail and word_layer == 27:
        if role == 16:
            return word_layer, 6 if clear else 3 if write else 4
        if role == 19:
            return word_layer, 5
        if role == 20:
            return word_layer, 5 if write and value else 6
    if resident and clear:
        return 27, 4
    if role in (12, 21, 22, 25):
        return word_layer, 3
    if role == 16:
        return word_layer + (clear or not write), 3 if write else 1
    if role == 18:
        return word_layer, 2 if write else 3
    return word_layer, 3 if clear else 1 if write else 2


def collector_signal_scope(word_layer, write, value, pipeline, resident):
    if not write or value:
        return word_layer, 3
    if resident or word_layer == 27:
        return 27, 4
    return word_layer + 1, 3 if pipeline else 1


def binary_word_lifetimes(slots, geometry, width, archive_pull, manifest):
    _, core_count, pe_count, roles = geometry
    for offset, events in slots.items():
        layer_role, owner = divmod(offset // (width * pe_count), core_count)
        layer, role = divmod(layer_role, roles)
        require(role != 7 or not manifest.get("attention_query_pair_ready"), "Pair-ready Attention has a query barrier")
        publish = [a for a, _, _, write, val in events if write and val]
        clear = [a for a, _, _, write, val in events if write and not val]
        reads = [(end, pe) for _, end, pe, write, _ in events if not write]
        require(len(publish) == len(clear) == 1, f"Invalid ready/clear lifetime at +{offset:#x}")
        if role == 8 and manifest.get("attention_early_value_prefetch"):
            root = (4 * layer + layer % 4) % core_count
            head = (owner - root) % core_count // pe_count
            readers = {(layer + head + h) % pe_count for h in range(2)}
        elif role == FFN_SHARD_READY:
            readers = {(owner + layer) % pe_count}
        else:
            readers = set(range(pe_count))
        require(len(reads) == len(readers) and {pe for _, pe in reads} == readers, "Missing or duplicated consumer")
        if archive_pull and role == 12:
            require(
                clear[0] <= publish[0] <= min(end for end, _ in reads),
                "The down-input word must reset before its next publication",
            )
        else:
            require(all(publish[0] <= end <= clear[0] for end, _ in reads), "Kernel word reused before all consumers")


def check_attention_softmax_words(slots, geometry, width, manifest):
    if not manifest.get("cached_attention_exponents"):
        return
    layers, cores, pes, roles = geometry
    expected = set()
    for layer in range(layers):
        root = (4 * layer + layer % 4) % cores
        for head in range(8):
            core = (root + head * pes) % cores
            base = ((layer * roles + 2) * cores + core) * pes
            expected.update((base + (layer + head + h) % pes) * width for h in range(2))
    actual = {offset for offset in slots if offset // (width * cores * pes) % roles == 2}
    require(actual == expected, "Attention softmax words differ from the head placement")


def collector_packing_order(layer, cuts, partners, collectors, actors):
    rows = ffn_row_bounds(layer)
    width = len(partners) // len(collectors)
    rotations = [0] * len(collectors)
    for band, collector in enumerate(collectors):
        start, stop = band * width, (band + 1) * width
        low, high = rows[start], rows[stop]
        packed_groups = [
            group
            for group, (left, right) in enumerate(zip(cuts, cuts[1:]))
            if max(low, left) < min(high, right) and direct_ffn_packet(layer, cuts, partners, band, group) is None
        ]
        if packed_groups != [band]:
            continue
        first = max(low, cuts[band]) // 32 * 32
        end = (min(high, cuts[band + 1]) + 31) // 32 * 32
        local = [
            span
            for core in actors[band]
            if core != collector and (span := local_ffn_rows(layer, partners, band, core, first, end))
        ]
        best = sum(right - left for left, right in local if left == first or right == end)
        for shard, _ in ffn_packet_spans(partners, start, stop):
            cut = rows[shard]
            if first < cut < end:
                saved = sum(right - left for left, right in local if cut in (left, right))
                if saved > best:
                    rotations[band] = shard - start
                    best = saved
    return rotations


def collector_owners(layer, partners, actors, width):
    boundaries = ffn_row_bounds(layer)
    result = []
    for band, cores in enumerate(actors):
        available = min((core for core in cores if core // width == band), default=cores[0])
        local = Counter()
        for i in range(band * width, (band + 1) * width):
            publisher = partners[i] - 1 if partners[i] > 0 else i
            local[publisher] += boundaries[i + 1] - boundaries[i]
        result.append(max(cores, key=lambda core: (local[core], core == available)))
    return result


def column_lifetimes(slots, geometry, manifest, down_groups):
    layers, cores, pes, roles = geometry
    cuts = manifest["down_column_cuts"]
    chunk_schedule = manifest.get("down_chunk_schedule", False)
    collectors = manifest.get("ffn_collectors", ())
    packed_down = manifest.get("packed_down_carry", False)
    ffn_coalesced = manifest.get("ffn_coalesced_upload", False)
    hidden_owners = manifest.get("hidden_archive_cores", ())
    resident_placement = bool(manifest.get("down_group_cores"))

    def check(layer, role, core, index, publisher, reader_pes, reset, max_bytes, direct=None):
        address = ((layer * roles + role) * cores + core) * pes * 4 + index * 4
        rows = slots.pop(address, [])
        writes = [r for r in rows if r[4] and r[5]]
        clears = [r for r in rows if r[4] and not r[5]]
        loads = [r for r in rows if not r[4]]
        require(len(writes) == len(clears) == 1 and clears[0][2:4] == reset, "Down column word release/reset")
        begin, _, src, pe, _, value = writes[0]
        require(src == publisher[0] and (publisher[1] is None or pe == publisher[1]), "Invalid Down column publisher")
        offset, size = divmod(value, 1 << 12)
        if role == 22:
            valid = down_carry_interval(value, pes, packed_down) is not None
        elif direct is not None:
            spill = decode_ffn_spill(value)
            valid = spill is not None and spill[0] == direct and 0 < spill[2] <= FFN_SPILL_BYTES - spill[1]
        else:
            valid = 0 < size and offset + size <= max_bytes
        require(
            valid
            and len(loads) == len(reader_pes)
            and {r[2:4] for r in loads} == reader_pes
            and all(begin <= r[1] <= clears[0][0] and r[5] == value for r in loads),
            "Down column word bounds or lifetime",
        )

    for layer in range(layers):
        down_tail = hidden_owners[layer] if hidden_owners else ()
        actors = down_groups[layer]
        require(not down_tail or actors[-1] == down_tail, f"Layer {layer} Down residual ownership")
        if resident_placement:
            require(actors == manifest["down_group_cores"][layer], f"Layer {layer} Down owner manifest")
        all_cores = {c for group in actors for c in group}
        width = cores // pes
        if collectors:
            expected = (
                collector_owners(layer, manifest["gate_columns"][layer], actors, width)
                if ffn_coalesced
                else [
                    min((c for c in group if c // width == lane), default=group[0]) for lane, group in enumerate(actors)
                ]
            )
            require(collectors[layer] == expected, "FFN collector placement")
            rotations = manifest.get("ffn_first_shards")
            if rotations:
                require(
                    rotations[layer]
                    == collector_packing_order(layer, cuts[layer], manifest["gate_columns"][layer], expected, actors),
                    "FFN collector packing order",
                )
        gate_widths = [192 if (c - 12 * layer) % cores < 12 else 160 for c in range(cores)]
        for lane in range(pes):
            collector = collectors[layer][lane] if collectors else min(c for c in all_cores if c // width == lane)
            low, high = (sum(gate_widths[: i * width]) for i in (lane, lane + 1))
            overlaps = [min(high, stop) - max(low, start) for start, stop in zip(cuts[layer], cuts[layer][1:])]
            require(not collectors or overlaps[lane] == max(overlaps), "FFN collector misses its main consumer")
            for group, (start, end) in enumerate(zip(cuts[layer], cuts[layer][1:])):
                if max(low, start) < min(high, end):
                    publisher, direct = (collector, lane), None
                    if manifest.get("direct_ffn_spill"):
                        partners = manifest["gate_columns"][layer]
                        packet = direct_ffn_packet(layer, cuts[layer], partners, lane, group)
                        if packet is not None:
                            direct = partners[packet] - 1 if partners[packet] > 0 else packet
                            publisher = (direct, None)
                    check(
                        layer,
                        21,
                        collector,
                        group,
                        publisher,
                        {(c, lane) for c in actors[group]},
                        (collector, lane),
                        (high - low) // 32 * 65,
                        direct,
                    )
                    if chunk_schedule:
                        for core in actors[group]:
                            check(layer, 12, core, lane, (core, lane), {(core, p) for p in range(pes)}, (core, lane), 1)
        for previous, current in zip(actors, actors[1:]):
            for source, target in zip(previous, current):
                check(layer, 22, target, 0, (source, None), {(target, p) for p in range(pes)}, (target, 0), 1)


def gate_word_scope(layer, role, slot, write, value, *, local_prefix=False):
    if local_prefix and role == GATE_PART_DONE and slot == DOWN_LOCAL_READY_SLOT:
        return (27, 4) if write and not value else (layer, 3)
    require(role == FFN_NORM_READY or slot == 0, "Gate/up word outside its slot")
    return (27, 4) if role == FFN_NORM_READY and write and not value else (layer, 3)


def gate_lifetimes(slots, binary_slots, gate, cut, cores, pes, roles, packed, manifest, down_groups):
    def addr(layer, core, role, pe=0):
        return ((layer * roles + role) * cores + core) * pes * 4 + pe * 4

    finishers = {}
    for layer, partners in enumerate(gate):
        group_owners = down_groups[layer] if down_groups else [() for _ in range(pes)]
        for group, owners in enumerate(group_owners):
            for core in owners:
                if not down_local_prefix(manifest, layer, group, core):
                    continue
                rows = slots.pop(addr(layer, core, GATE_PART_DONE, DOWN_LOCAL_READY_SLOT), [])
                if partners[core]:
                    done = slots[addr(layer, core, GATE_PART_DONE)]
                    [last] = [r for r in done if r[4] and r[5] == pes]
                    complete, exporter = last[1], last[3]
                else:
                    exporter = (core + layer) % pes
                    shard_acquires = [
                        end
                        for member in range(pes)
                        for _, end, reader, write, value in binary_slots.get(
                            addr(layer, core, FFN_SHARD_READY, member), ()
                        )
                        if not write and reader == exporter and value == 1
                    ]
                    require(len(shard_acquires) == pes, "Local Down rows lack completed FFN shards")
                    complete = max(shard_acquires)
                [publish] = [r for r in rows if r[4] and r[5] == 1]
                [reset] = [r for r in rows if r[4] and not r[5]]
                loads = [r for r in rows if not r[4]]
                require(
                    complete <= publish[0]
                    and publish[2:4] == (core, exporter)
                    and reset[2:4] == (core, 0)
                    and len(loads) == pes
                    and {r[2:4] for r in loads} == {(core, pe) for pe in range(pes)}
                    and all(publish[0] <= r[1] <= reset[0] and r[5] == 1 for r in loads),
                    "Invalid local Down row lifetime",
                )
        for core, partner in enumerate(partners):
            if not partner:
                continue
            rows = slots.pop(addr(layer, core, GATE_PART_DONE), [])
            require(all(row[2] == core and row[4] for row in rows), "Gate/up completion issuer")
            check_local_projection_records(rows, range(pes))
            finishers[layer, core] = next(row for row in rows if row[5] == pes)
            for pe in range(pes):
                rows = slots.pop(addr(layer, core, FFN_NORM_READY, pe), [])
                if not gate_input_span(partner, cut, pe):
                    require(not rows, "Unused Gate/up input word")
                    continue
                [publish] = [r for r in rows if r[4] and r[5] == 1]
                [reset] = [r for r in rows if r[4] and r[5] == 0]
                loads = [r for r in rows if not r[4]]
                require(
                    publish[2:4] == reset[2:4] == (core, pe)
                    and {r[2:4] for r in loads} == {(core, reader) for reader in range(pes)}
                    and len(loads) == pes
                    and all(publish[0] <= r[1] <= reset[0] and r[5] == 1 for r in loads),
                    "Gate/up normalized input lifetime",
                )
        for core, partner in enumerate(partners):
            if partner >= 0:
                continue
            source = -partner - 1
            rows = slots.pop(addr(layer, core, GATE_CARRY_READY), [])
            [publish] = [r for r in rows if r[4] and r[5]]
            fragments = gate_carry_fragments(publish[5], gate_carry_rows(layer, source, core), packed)
            [reset] = [r for r in rows if r[4] and r[5] == 0]
            loads = [r for r in rows if not r[4]]
            sender = finishers[layer, source]
            receiver = finishers[layer, core]
            require(
                fragments
                and publish[2:4] == sender[2:4]
                and sender[1] <= publish[0]
                and reset[2:4] == receiver[2:4]
                and receiver[1] <= reset[0]
                and {r[2:4] for r in loads} == {(core, pe) for pe in range(pes)}
                and len(loads) == pes
                and all(publish[0] <= r[1] <= reset[0] and r[5] == publish[5] for r in loads),
                "Gate/up cross-core carry lifetime",
            )


def residual_slot_publishers(slots, geometry, manifest):
    publishers = {}
    if manifest.get("residual_last_writer"):
        cores, pes, roles = geometry
        for offset, rows in slots.items():
            region, lane = divmod(offset // 4, pes)
            layer, role = divmod(region // cores, roles)
            if role in (13, 16):
                [last] = [row for row in rows if row[4] and row[5] == pes]
                kind = "attention" if role == 13 else "hidden"
                key = layer, kind, lane
                require(key not in publishers, "Duplicate last writer for residual lane")
                publishers[key] = last[2:4]
    return publishers


def check_archive_lifetimes(lane_slots, slots, geometry, manifest, coalesced, tracked_packets, down_groups):
    layer_count, core_count, pe_count, roles = geometry
    layer_calendar = manifest.get("layer_calendar", False)
    lane_archive = manifest.get("attention_residual") == "lane_archive_pull"
    down_fused = manifest.get("down_within_ffn", False) or layer_calendar
    pipeline = manifest.get("cross_layer_pipeline", False) or layer_calendar
    column_groups = bool(down_groups)
    packed_ffn = manifest.get("ffn_stream", False) and not column_groups
    packed_residual = manifest.get("packed_residual", False)
    placements = output_placements(manifest, pe_count)
    output_cuts = manifest.get("output_column_cuts", ())
    collectors = manifest.get("ffn_collectors", ())
    gate = manifest.get("gate_columns", ())
    cut = manifest.get("gate_column_split", 0)
    residual_publishers = residual_slot_publishers(lane_slots, (core_count, pe_count, roles), manifest)
    if lane_archive:
        attention_owners = [
            [
                attention_lane_core(
                    (4 * layer + layer % 4) % core_count,
                    core_count,
                    lane,
                    pe_count,
                    output_cuts,
                    placements[layer] if placements else (),
                )
                for lane in range(pe_count)
            ]
            for layer in range(layer_count)
        ]
        attention_packet_bytes = (1025 if manifest.get("shared_attention_rms") else 1029) if packed_residual else 0
        archive_lanes(
            lane_slots,
            (layer_count, core_count, pe_count, roles),
            13,
            coalesced,
            attention_packet_bytes,
            column_groups,
            attention_owners,
            manifest=manifest,
        )
    if down_fused:
        ffn_packet_bytes = core_count // pe_count * 6 * 65 if packed_ffn else 0
        archive_lanes(
            lane_slots,
            (layer_count, core_count, pe_count, roles),
            14,
            coalesced,
            ffn_packet_bytes,
            column_groups,
            collectors,
            manifest=manifest,
        )
    if coalesced and not tracked_packets:
        carry_pes = output_carry_pes(manifest, pe_count)
        local_projection_lifetimes(
            lane_slots,
            layer_count,
            core_count,
            pe_count,
            roles,
            15,
            column_groups,
            bool(output_cuts),
            carry_pes,
            placements,
        )
    if manifest.get("head_owned_qkv"):
        local_projection_lifetimes(lane_slots, layer_count, core_count, pe_count, roles, 6)
    if column_groups:
        column_lifetimes(lane_slots, (layer_count, core_count, pe_count, roles), manifest, down_groups)
    gate_lifetimes(
        lane_slots,
        slots,
        gate,
        cut,
        core_count,
        pe_count,
        roles,
        manifest.get("packed_gate_carry", False),
        manifest,
        down_groups,
    )
    if pipeline:
        cross_layer_lifetimes(lane_slots, layer_count, core_count, pe_count, roles, manifest, residual_publishers)
    require(not lane_slots, "Unexpected archive lane word")


def kernel_sync(run, capacity, manifest, coalesced, layout=None):
    archive_pull = manifest.get("hidden_input") == "compact_archive_pull"
    lane_archive = manifest.get("attention_residual") == "lane_archive_pull"
    layer_calendar = manifest.get("layer_calendar", False)
    down_fused = manifest.get("down_within_ffn", False) or layer_calendar
    pipeline = manifest.get("cross_layer_pipeline", False) or layer_calendar
    resident = manifest.get("resident_decoder", False) or layer_calendar
    tail = manifest.get("resident_tail", False) or layer_calendar
    column_groups = manifest.get("down_column_groups", False)
    chunk_schedule = manifest.get("down_chunk_schedule", False)
    packed_residual = manifest.get("packed_residual", False)
    head_owned = manifest.get("head_owned_qkv", False)
    qkv_cuts = manifest.get("qkv_column_cuts", ())
    gate = manifest.get("gate_columns", ())
    counts = Counter()
    slots = defaultdict(list)
    lane_slots = defaultdict(list)
    packet_slots = defaultdict(list)
    per_layer = Counter()
    layer_count, core_count, pe_count, width = 28, 36, 4, 4
    roles, remainder = divmod(capacity, layer_count * core_count * pe_count * width)
    require(roles > 0 and not remainder, "Invalid static kernel synchronization layout")
    files = sorted((run / "transfers").glob("sync-core*-pe*.tsv"))
    require(files, "Kernel sync records missing")
    placements = output_placements(manifest, pe_count)
    output_cuts = manifest.get("output_column_cuts", ())
    down_cuts = manifest.get("down_column_cuts", ())
    tracked_packets = coalesced and layer_calendar and column_groups and output_cuts
    if layout is None and column_groups:
        layout = read(run / "layout.json")
    down_groups = (
        projection_weight_groups(layout, layer_count, down_cuts, "mlp.down_proj.weight", pe_count)
        if column_groups
        else ()
    )
    if tracked_packets:
        output_groups = projection_weight_groups(
            layout, layer_count, [output_cuts] * layer_count, "self_attn.o_proj.weight", pe_count
        )
        packet_kernels = projection_kernel_intervals(run)
    for path in files:
        for line in path.read_text().splitlines():
            beg, end, layer, stage, core, pe, offset, write, value = map(int, line.split())
            require(beg <= end and 0 <= pe < pe_count, "Invalid PE synchronization scope")
            require(path.name == f"sync-core{core}-pe{pe}.tsv", "Kernel sync file and issuer differ")
            require(0 <= offset < capacity and offset % width == 0, "Kernel synchronization offset out of bounds")
            core_group, author = divmod(offset // width, pe_count)
            layer_role, owner = divmod(core_group, core_count)
            role = layer_role % roles
            word_layer = layer_role // roles
            require(write in (0, 1) and (write or value), "Unexpected synchronization operation")
            per_layer[layer] += 1
            counts["publish" if write and value else "clear" if write else "successful_acquire"] += 1
            gate_word = gate and (
                role in (GATE_PART_DONE, GATE_CARRY_READY) or role == FFN_NORM_READY and gate[word_layer][owner]
            )
            if gate_word or pipeline and (role >= 16 or chunk_schedule and role == 12):
                scope = (
                    gate_word_scope(
                        word_layer, role, author, write, value, local_prefix=manifest.get("down_local_prefix", False)
                    )
                    if gate_word
                    else residual_rms_scope(word_layer, owner, write, value, core_count, role)
                    if role in (23, 24)
                    else (word_layer, 3)
                    if packed_residual and role == 16 and not write and value == pe_count
                    else (word_layer + 1, 3)
                    if qkv_cuts and role == 16 and not write and stage == 3
                    else pipeline_signal_scope(word_layer, role, write, value, resident, tail)
                )
                require((layer, stage) == scope, "Pipeline word outside its stage")
                lane_slots[offset].append((beg, end, core, pe, write, value))
                continue
            if head_owned and role == 6:
                require(
                    word_layer == layer and owner == core and author == 0 and stage == 1 and write,
                    "Local QKV counter accessed by wrong PE, core or stage",
                )
                lane_slots[offset].append((beg, end, core, pe, write, value))
                continue
            if coalesced and role == 15:
                if tracked_packets:
                    require(
                        word_layer == layer and owner == core and stage == 3 and write,
                        "Projection packet word outside its layer, scope or owner",
                    )
                    phase, group = projection_packet_scope(packet_kernels, beg, end, layer, core, pe)
                    packet_slots[phase, offset].append((beg, end, core, pe, write, value, group))
                    continue
                rank = (core - (4 * layer + layer % 4)) % core_count
                packet_pes = output_packet_pes(
                    rank,
                    pe_count,
                    column_groups,
                    manifest.get("output_column_cuts"),
                    output_carry_pes(manifest, pe_count),
                    placements[layer] if placements else (),
                )
                require(
                    word_layer == layer
                    and owner == core
                    and stage == 3
                    and write
                    and packet_pes
                    and author == pe // packet_pes,
                    "Output packet word accessed by wrong layer, stage or actor",
                )
                lane_slots[offset].append((beg, end, core, pe, write, value))
                continue
            if down_fused and role == 14:
                require(
                    (layer, stage) == collector_signal_scope(word_layer, write, value, pipeline, resident),
                    "FFN collector word accessed by wrong layer or stage",
                )
                lane_slots[offset].append((beg, end, core, pe, write, value))
                continue
            if lane_archive and role == 13:
                require(
                    (layer, stage)
                    == (
                        (27, 4)
                        if column_groups and write and not value
                        else (word_layer, 4 if not down_fused and write and not value else 3)
                    ),
                    "Attention lane word accessed by wrong layer or stage",
                )
                lane_slots[offset].append((beg, end, core, pe, write, value))
                continue
            clears_finished_phase = (
                roles >= 11
                and write
                and value == 0
                and (
                    (stage == 3 and role in (0, 3))
                    or (stage == (3 if down_fused else 4) and role == 10)
                    or (stage == 7 and role == 12)
                )
            )
            softmax_word = role == 2 and manifest.get("cached_attention_exponents")
            deferred_local_clear = (
                (placements and 7 <= role <= 10 or manifest.get("packed_embedding") and role == 0 or softmax_word)
                and write
                and not value
                and layer == layer_count - 1
                and stage == 4
            )
            if lane_archive and role == 10 and clears_finished_phase:
                require(owner == (core - 1) % core_count, "Down projection reset the wrong output projection word")
            require(
                (
                    word_layer == layer
                    or deferred_local_clear
                    or column_groups
                    and role == 12
                    and write
                    and not value
                    and (layer, stage) == (27, 4)
                )
                and (owner == core or clears_finished_phase),
                "Kernel word accessed by wrong layer or Core",
            )
            require(value in (0, 1), "Unexpected synchronization value")
            require(not softmax_word or deferred_local_clear or stage == 2, "Attention softmax synchronization stage")
            if write and value:
                require(author == pe, "Ready word published by wrong PE")
            slots[offset].append((beg, end, pe, write, value))
    require(set(per_layer) == set(range(layer_count)), "Missing kernel sync layer")
    binary_word_lifetimes(
        slots, (layer_count, core_count, pe_count, roles), width, archive_pull and not column_groups, manifest
    )
    check_attention_softmax_words(slots, (layer_count, core_count, pe_count, roles), width, manifest)
    observed = slots.keys() | lane_slots.keys() | {offset for _, offset in packet_slots}
    packet_summary = {}
    if tracked_packets:
        output_words = {offset for phase, offset in packet_slots if phase == "OUTPUT_PROJECTION"}
        down_words = {offset for phase, offset in packet_slots if phase == "DOWN"}
        packet_summary = {
            "output_projection": len(output_words),
            "down": len(down_words),
            "reused": len(output_words & down_words),
        }
        packet_lifetimes(
            packet_slots,
            lane_slots,
            (layer_count, core_count, pe_count, roles),
            output_groups,
            down_groups,
            output_carry_pes(manifest, pe_count),
        )
    check_archive_lifetimes(
        lane_slots, slots, (layer_count, core_count, pe_count, roles), manifest, coalesced, tracked_packets, down_groups
    )
    return {
        "range": [0, capacity],
        "observed_distinct_words": len(observed),
        "observed_max_end": max(observed) + width,
        "completed_operations": dict(counts),
        "operations_per_layer": dict(sorted(per_layer.items())),
        **({"projection_packet_words": packet_summary} if tracked_packets else {}),
    }


def audit(run, model, reference, spec):
    layout = read(run / "layout.json")
    manifest = read(run / "manifest.json")
    require(
        manifest["layers"] == list(range(28)) and manifest["layer_input"] == "device" and manifest["position"] == 511,
        "Requires a complete 28-layer contiguous device run",
    )
    config = read(spec)
    hw = config["hardware"]
    reserve = config["runtime"]["sram_reserve_bytes_per_core"]
    abi, tiles = kernel_layout(layout, manifest)
    cores = core_placement(layout, abi, hw, reserve)
    prove = checkpoint(model, reference, layout, manifest)
    kv = layout["global_kv"]
    require(
        kv["offset"] == 0
        and kv["bytes"] == prove["prefix_kv_bytes"] + prove["append_kv_bytes"] <= hw["global_memory_bytes"]
        and kv["window_bytes"] == hw["global_memory_bytes"]
        and (kv["host_copy"]["offset"], kv["host_copy"]["bytes"]) == (kv["offset"], kv["bytes"]),
        "Global KV coverage",
    )
    require(kv["axes"] == ["layer", "head", "key_or_value", "time", "dim"], "Global KV layout")
    resident = manifest.get("resident_decoder", False)
    tail = manifest.get("resident_tail", False)
    sram = read(run / "wse_sram.json")
    kv_window = global_kv_window(kv, sram, hw)
    calendar = calendars(run, cores, layout, sram, hw, reserve, resident, tail)
    sync = kernel_sync(
        run,
        abi["sync_bytes"],
        manifest,
        coalesced=any(field["name"] == "output_packet" for field in layout["scratch"]),
        layout=layout,
    )
    require(sync["range"][1] <= hw["kernel_sync_sram_bytes"], "Application and calendar sync overlap")
    return {
        "passed": True,
        "run": run.name,
        "spec": config,
        "checkpoint": prove,
        "kv": kv_window,
        "local_sram": {
            "core_count": len(cores),
            "metadata_bytes": abi["metadata_bytes"],
            "weight_bytes_all_cores": sum(c["weight_bytes"] for c in cores),
            "scratch_offset": abi["scratch_offset"],
            "scratch_bytes": abi["scratch_bytes"],
            "scratch_fields": layout["scratch"],
            "reserve": reserve,
            "cores": cores,
        },
        "calendar": calendar,
        "kernel_sync": sync,
        "pto_tiles": tiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run, args.model, args.reference, args.spec)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['local_sram']['core_count']} cores and {result['calendar']['pe_calendar_rows']} PE rows")


if __name__ == "__main__":
    main()
