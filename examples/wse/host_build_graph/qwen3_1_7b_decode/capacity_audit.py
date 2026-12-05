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
from collections import Counter, defaultdict
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler

from .gate_projection import (
    GATE_COLUMN_SPLIT,
    down_group_cores,
    ffn_row_bounds,
    gate_columns,
    gate_partners,
)
from .output_projection import (
    output_core,
    output_placements,
    output_tail_ranks,
    qkv_columns,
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
    kernel_sync_bytes = sram["sync_memory"]["kernel_bytes"]
    require(abi["sync_bytes"] <= kernel_sync_bytes, "Application and calendar sync overlap")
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
        "kernel_sync": {"declared_range": [0, abi["sync_bytes"]], "capacity": kernel_sync_bytes},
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
