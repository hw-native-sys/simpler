# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Qwen3-1.7B decode on 36 physical wsesim Cores and export the computed tensors."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, TaskArgs
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.scene_test import add_wse_trace_options

from .deployment import (
    ARCHIVE_BYTES_PER_BLOCK,
    CONTEXT,
    CORES,
    HEAD,
    HIDDEN,
    KV_BYTES,
    KV_HEADS,
    KV_PAGE_ROWS,
    LAYERS,
    OUTPUT_COLUMN_CUTS,
    PHASES,
    SCRATCH_OFFSET,
    SINGLE_LAYER_SCRATCH_BYTES,
    SYNC_ROLES,
    VOCAB,
    Scratch,
    hidden_archive_core,
    root_core,
    upload_weights,
)
from .gate_projection import GATE_COLUMN_SPLIT, PES
from .output_projection import EMBEDDING_RECORD_CUTS, QKV_COLUMN_CUTS, output_compute_ranks

SYNC_BYTES = LAYERS * SYNC_ROLES * CORES * 4 * 4
DOWN_RANK_BITS = 6
DOWN_GROUPS_PER_WORD = 2
DOWN_WORDS_PER_LAYER = PES // DOWN_GROUPS_PER_WORD
KERNELS = Path(__file__).resolve().parent / "kernels"
LAYER_STAGES = {"OUTPUT_PROJECTION": 1000, "GATE_UP": 1001, "DOWN": 1002}
SWIMLANE_TASK_NAMES = {
    "EMBED": "Embedding",
    "QKV": "QKV",
    "ATTENTION": "Attention",
    "O_FFN_DOWN": "Output + FFN + Down",
    "OUTPUT_PROJECTION": "Output Projection",
    "GATE_UP": "Gate/up",
    "DOWN": "Down",
    "VOCAB": "Vocabulary",
    "LOCAL_BEST": "Local Best",
    "GREEDY": "Greedy",
}


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def build(output=None):
    compiler = KernelCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    image = compiler.compile_incore(str(KERNELS / "compute.cpp"), core_type="", extra_include_dirs=includes)
    core = CoreCallable.build(signature=[D.IN] * 8, binary=image)
    orch = compiler.compile_orchestration("host_build_graph", str(KERNELS / "orchestration.cpp"))
    if output is not None:
        write_json(
            output / "images.json",
            {
                "kernel_sha256": hashlib.sha256(image).hexdigest(),
                "orchestration_sha256": hashlib.sha256(orch).hexdigest(),
                "sources": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(KERNELS.iterdir()) if p.is_file()
                },
            },
        )
    return ChipCallable.build(
        signature=[D.IN] * (7 + CORES + LAYERS * DOWN_WORDS_PER_LAYER),
        func_name="aicpu_orchestration_entry",
        binary=orch,
        children=[(0, core)],
    )


def copy_at(worker, address, dtype, count):
    data = torch.empty(count, dtype=dtype)
    worker.copy_from(data, address)
    return data


def scratch_data(worker, address, name, dtype, count):
    return copy_at(worker, address + SCRATCH_OFFSET + getattr(Scratch, name).offset, dtype, count)


def read_hidden_archive(worker, windows, layer, *, packed=False):
    blocks = HIDDEN // 32
    packet_size = ARCHIVE_BYTES_PER_BLOCK * blocks
    offset = SCRATCH_OFFSET + Scratch.hidden_archive.offset + layer * packet_size
    lane_bytes = packet_size // 4
    owners = [windows[hidden_archive_core(layer, lane, packed)] for lane in range(4)]
    if packed:
        offset = SCRATCH_OFFSET + Scratch.hidden_fallback.offset + layer * HIDDEN * 2
        width = HIDDEN // 4
        return torch.cat(
            [
                copy_at(worker, owner + offset + lane * width * 2, torch.bfloat16, width)
                for lane, owner in enumerate(owners)
            ]
        )
    compact = b"".join(
        bytes(copy_at(worker, root + offset + lane * lane_bytes, torch.uint8, lane_bytes).tolist())
        for lane, root in enumerate(owners)
    )
    data = bytearray(HIDDEN * 2)
    for block in range(blocks):
        start = block * ARCHIVE_BYTES_PER_BLOCK
        packet = compact[start : start + ARCHIVE_BYTES_PER_BLOCK]
        if packet[0] == 255:
            fallback = SCRATCH_OFFSET + Scratch.hidden_fallback.offset + layer * HIDDEN * 2 + block * 64
            root = owners[block // (blocks // 4)]
            data[block * 64 : (block + 1) * 64] = bytes(copy_at(worker, root + fallback, torch.uint8, 64).tolist())
            continue
        low = packet[0]
        for j in range(32):
            sign_fraction = packet[1 + j]
            delta = (packet[33 + j // 2] >> (4 * (j % 2))) & 15
            exponent = 0 if delta == 0 else low + delta - 1
            value = ((sign_fraction & 128) << 8) | (exponent << 7) | (sign_fraction & 127)
            struct.pack_into("<H", data, (block * 32 + j) * 2, value)
    return torch.frombuffer(data, dtype=torch.bfloat16)


def kv_offset(layer, group, kind, position):
    return ((((layer * KV_HEADS + group) * 2 + kind) * CONTEXT + position) * HEAD) * 2


def memory_annotations(layout, restored_scratch_bytes):
    regions = []

    def add(location, name, kind, offset, size, *, from_host=False):
        if size:
            regions.append(
                {**location, "name": name, "kind": kind, "offset": offset, "bytes": size, "host_origin": from_host}
            )

    scratch = []
    cursor = layout["scratch_offset"]
    for field in layout["scratch"]:
        name, start = field["name"], field["offset"]
        if start > cursor:
            scratch.append(("Scratch padding", "runtime_sync", cursor, start))
        kind = "activation"
        if name == "kv_page":
            kind = "kv_cache"
        elif name in ("ffn_tiles", "gate_lengths", "gemv_alignment"):
            kind = "runtime_sync"
        cursor = start + field["bytes"]
        scratch.append((name, kind, start, cursor))
    for core in layout["cores"]:
        local = {"memory": "local", "core_id": core["core_id"]}
        cursor = core["metadata_bytes"]
        add(local, "Weight index", "runtime_sync", 0, cursor, from_host=True)
        for shard in core["weights"]:
            offset = shard["offset"]
            add(local, "Weight image padding", "runtime_sync", cursor, offset - cursor, from_host=True)
            add(local, shard["name"], "weight", offset, shard["bytes"], from_host=True)
            cursor = offset + shard["bytes"]
        initialized_end = core["scratch_offset"] + restored_scratch_bytes
        for name, kind, start, end in scratch:
            # A single-layer snapshot can end in the middle of a scratch field.
            split = min(end, max(start, initialized_end))
            add(local, name, kind, start, split - start, from_host=True)
            add(local, name, kind, split, end - split)
    for layer in range(LAYERS):
        for head in range(KV_HEADS):
            for index, name in enumerate(("K", "V")):
                add(
                    {"memory": "global"},
                    f"L{layer:02d} {name} head {head}",
                    "kv_cache",
                    kv_offset(layer, head, index, 0),
                    CONTEXT * HEAD * 2,
                    from_host=True,
                )
    add({"memory": "sync"}, "Qwen readiness words", "runtime_sync", layout["sync"]["offset"], layout["sync"]["bytes"])
    return {"title": "Qwen3-1.7B decode", "regions": regions}


def stage_range(layer):
    return (0 if layer == 0 else 1, len(PHASES) if layer == LAYERS - 1 else PHASES.index("O_FFN_DOWN") + 1)


def plan_calendar(layers, stages=None):
    plan = []
    resident = len(layers) > 1
    layer = layers[0]
    if resident:
        plan.append({"layer": layer, "stage": PHASES.index("EMBED"), "name": "EMBED"})
        for layer in layers:
            for name in ("QKV", "ATTENTION"):
                for head in range(KV_HEADS):
                    plan.append({"layer": layer, "stage": PHASES.index(name), "name": name, "kv_head": head})
            for group in range(len(OUTPUT_COLUMN_CUTS) - 1):
                plan.append(
                    {
                        "layer": layer,
                        "stage": LAYER_STAGES["OUTPUT_PROJECTION"],
                        "name": "OUTPUT_PROJECTION",
                        "column_group": group,
                    }
                )
            for name, partition in (("GATE_UP", "collector_band"), ("DOWN", "column_group")):
                for group in range(PES):
                    plan.append({"layer": layer, "stage": LAYER_STAGES[name], "name": name, partition: group})
        for name in ("VOCAB", "LOCAL_BEST", "GREEDY"):
            plan.append({"layer": layer, "stage": PHASES.index(name), "name": name})
        return [{"task_id": index, **task} for index, task in enumerate(plan)]
    begin, end = stage_range(layer)
    if stages:
        first, stop = map(int, stages.split(":"))
        if resident or not begin <= first < stop <= end:
            raise ValueError("stage interval outside this layer's calendar")
        begin, end = first, stop
    for stage in range(begin, end):
        name = PHASES[stage]
        task = {"layer": layer, "stage": stage, "name": name}
        if name in ("QKV", "ATTENTION"):
            for head in range(KV_HEADS):
                plan.append(
                    {
                        "task_id": len(plan),
                        **task,
                        "kv_head": head,
                    }
                )
        else:
            plan.append({"task_id": len(plan), **task})
    return plan


def restore_layer(worker, windows, global_mem, first, state, previous_hidden, token, position):
    layer, stage = first["layer"], first["stage"]
    if state is not None:
        if state["resume"].tolist() != [layer, stage, token, position] or state["scratch"].shape != (
            CORES,
            SINGLE_LAYER_SCRATCH_BYTES,
        ):
            raise ValueError("snapshot does not precede this layer, stage, token or scratch layout")
        for core, window in enumerate(windows):
            worker.copy_to(window + SCRATCH_OFFSET, state["scratch"][core])
        for group in range(KV_HEADS):
            for kind in range(2):
                worker.copy_to(global_mem + kv_offset(layer, group, kind, position), state["append"][group, kind])
    elif stage != stage_range(layer)[0]:
        raise ValueError("a mid-layer start requires the preceding --state")
    elif previous_hidden is not None:
        for window in windows:
            worker.copy_to(window + SCRATCH_OFFSET + Scratch.hidden.offset, previous_hidden)


def down_placement_words(metadata, layers):
    words = [0] * (LAYERS * DOWN_WORDS_PER_LAYER)
    if len(layers) == 1:
        return words
    for layer in layers:
        root = root_core(layer)
        ranks = [rank for group in metadata[0].down_ranks[layer] for rank in group]
        owners = {(root + rank) % CORES for rank in ranks}
        deployed = {core for core, place in enumerate(metadata) if place.layers[layer].down}
        if len(owners) != PES * PES or owners != deployed or any(rank >= CORES for rank in ranks):
            raise ValueError(f"Layer {layer}: Down calendar placement differs from weight placement")
        ranks_per_word = PES * DOWN_GROUPS_PER_WORD
        for word in range(DOWN_WORDS_PER_LAYER):
            start = word * ranks_per_word
            words[layer * DOWN_WORDS_PER_LAYER + word] = sum(
                rank << (DOWN_RANK_BITS * index) for index, rank in enumerate(ranks[start : start + ranks_per_word])
            )
    return words


def launch_calendar(worker, handle, windows, global_mem, plan, token_at_position, level, target, down_words):
    token, position = token_at_position
    first, last = plan[0], plan[-1]
    args = TaskArgs()
    for scalar in [
        global_mem.base,
        first["layer"],
        last.get("end_layer", last["layer"] + 1),
        token,
        position,
        first["stage"],
        last["stage"] + 1,
        *(w.base for w in windows),
        *down_words,
    ]:
        args.add_scalar(scalar)
    write_json(target / "phase_names.json", plan)
    if level:
        task_names = {}
        for task in plan:
            name = f"L{task['layer']:02d} · {SWIMLANE_TASK_NAMES[task['name']]}"
            if "kv_head" in task:
                name = f"{name} · KV head {task['kv_head']}"
            if "collector_band" in task:
                name = f"{name} · Collector band {task['collector_band']}"
            if "column_group" in task:
                name = f"{name} · K group {task['column_group']}"
            task_names[str(task["task_id"])] = name
        write_json(target / "name_map_qwen.json", {"level": 2, "task_id_to_name": task_names})
    config = CallConfig()
    config.output_prefix = str(target)
    config.enable_chip_swimlane = level
    worker.run(handle, args, config)


def collect_logits(worker, root, windows, meta):
    norm = scratch_data(worker, root, "normalized", torch.bfloat16, HIDDEN).float()
    shards = [
        scratch_data(worker, window, "logits", torch.bfloat16, weights.vocab_count)
        for window, weights in zip(windows, meta, strict=True)
    ]
    logits = torch.cat(shards).float()
    if logits.numel() != VOCAB:
        raise ValueError("vocabulary partition does not cover the output")
    score, greedy = struct.unpack("=fi", bytes(scratch_data(worker, root, "best", torch.uint8, 8).tolist()))
    if greedy != logits.argmax().item() or score != logits[greedy].item():
        raise ValueError(f"device greedy result {greedy} disagrees with the computed vocabulary")
    return norm, logits, greedy


def collect_ffn_tiles(worker, windows, metadata, plan, out):
    layers = sorted({row["layer"] for row in plan if row["name"] in ("GATE_UP", "O_FFN_DOWN")})
    if not layers:
        return
    per_core = []
    for core, (window, weights) in enumerate(zip(windows, metadata, strict=True)):
        counts = scratch_data(worker, window, "ffn_tiles", torch.int32, LAYERS * 4).reshape(LAYERS, 4)[layers]
        for layer, row in zip(layers, counts.tolist(), strict=True):
            blocks = weights.layers[layer].ffn_width // 32
            partner = weights.gate_partners[layer][core]
            other = abs(partner) - 1
            if partner:
                blocks += metadata[other].layers[layer].ffn_width // 32
            rotation = 0 if partner else core + layer
            expected = [sum((block + rotation) % 4 == pe for block in range(blocks)) for pe in range(4)]
            if row != expected:
                raise ValueError(f"Core {core}, layer {layer}: inconsistent measured FFN tile distribution {row}")
        per_core.append({"core_id": core, "tiles": counts.tolist()})
    write_json(
        out / "ffn_tiles.json", {"rows_per_tile": 32, "layer_ids": layers, "pe_ids": list(range(4)), "cores": per_core}
    )


def read_inputs(options):
    # Full decode reads only the prompt token and position from the decode fixture.
    with safe_open(str(options.reference / f"{options.case}.safetensors"), framework="pt") as fixture:
        token_tensor = fixture.get_tensor("token_id")
        position_tensor = fixture.get_tensor("position")
        previous_hidden = (
            fixture.get_slice("hidden_states")[options.layer - 1].to(torch.bfloat16)
            if options.layer is not None and options.layer > 0 and not options.state
            else None
        )
    prefix = load_file(str(options.reference / "prefix.safetensors"))
    token, position = int(token_tensor.item()), int(position_tensor.item())
    if position != CONTEXT - 1:
        raise ValueError("expected 511 historical KV positions")
    return token_tensor, position_tensor, token, position, previous_hidden, prefix


def run(options):
    torch.set_num_threads(1)
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # DynamoRIO opens its raw data file before starting the application.
    active_raw = out / "memory_access_records.jsonl" if os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID") else None
    existing = [p for p in out.rglob("*") if p.is_file() and p != active_raw]
    if existing:
        raise ValueError(f"choose a new output directory: {existing[0]} already exists")
    token_tensor, position_tensor, token, position, previous_hidden, prefix = read_inputs(options)
    layers = list(range(LAYERS)) if options.layer is None else [options.layer]
    if options.stages is not None and options.layer is None:
        raise ValueError("--stages requires --layer")
    binary = build(out)
    worker = Worker(
        WorkerSpec(2, device_id=options.device),
        runtime="host_build_graph",
        platform="wsesim",
    )
    worker.init()
    try:
        memory = worker.device_memory()
        windows = [memory.get_base_addr(coreid=c) for c in range(CORES)]
        global_mem = memory.get_base_addr(memory="global")
        if global_mem.nbytes < KV_BYTES:
            raise ValueError(f"Global KV cache requires {KV_BYTES} bytes")
        meta, layout = upload_weights(worker, windows, options.model, layers[0], head_owned_qkv=len(layers) > 1)
        geometry = {
            "cores": layout,
            "scratch_offset": SCRATCH_OFFSET,
            "scratch": [
                {"name": name, "offset": SCRATCH_OFFSET + getattr(Scratch, name).offset, "bytes": ct.sizeof(dtype)}
                for name, dtype in Scratch._fields_
            ],
            "global_kv": {"offset": 0, "bytes": KV_BYTES, "axes": ["layer", "head", "key_or_value", "time", "dim"]},
            "sync": {"offset": 0, "bytes": SYNC_BYTES},
        }
        cache = torch.zeros((LAYERS, KV_HEADS, 2, CONTEXT, HEAD), dtype=torch.bfloat16)
        for kind, name in enumerate(("key", "value")):
            cache[:, :, kind, :position] = prefix[name].permute(0, 2, 1, 3)
        worker.copy_to(global_mem, cache)
        geometry["global_kv"].update(
            base=global_mem.base,
            window_bytes=global_mem.nbytes,
            host_copy={"offset": 0, "bytes": cache.nbytes},
        )
        handle = worker.register(binary)
        state = load_file(str(options.state)) if options.state else None
        hidden_rows, keys, values = [], [], []
        norm, logits, greedy = None, None, None
        plan = plan_calendar(layers, options.stages)
        down_words = down_placement_words(meta, layers)
        restore_layer(worker, windows, global_mem, plan[0], state, previous_hidden, token, position)
        restored_bytes = SINGLE_LAYER_SCRATCH_BYTES if state is not None else 0
        if previous_hidden is not None:
            restored_bytes = previous_hidden.nbytes
        write_json(out / "memory_annotations.json", memory_annotations(geometry, restored_bytes))
        launch_calendar(
            worker, handle, windows, global_mem, plan, (token, position), options.enable_chip_swimlane, out, down_words
        )
        collect_ffn_tiles(worker, windows, meta, plan, out)
        trace = json.loads((out / "wse_sram.json").read_text())
        for item, static in zip(layout, trace["cores"][:CORES], strict=True):
            item["capacity"] = static["capacity"]
            item["reserve"] = static["reserve"]
        stop = plan[-1]["stage"] + 1
        for layer in layers:
            root = windows[root_core(layer)]
            if len(layers) == 1 and stop <= PHASES.index("O_FFN_DOWN"):
                hidden = scratch_data(worker, root, "hidden", torch.bfloat16, HIDDEN)
            else:
                hidden = read_hidden_archive(worker, windows, layer, packed=len(layers) > 1)
            hidden_rows.append(hidden.float())
            append = torch.stack(
                [
                    torch.stack(
                        [
                            copy_at(worker, global_mem + kv_offset(layer, h, k, position), torch.bfloat16, HEAD)
                            for k in range(2)
                        ]
                    )
                    for h in range(KV_HEADS)
                ]
            )
            keys.append(append[:, 0].contiguous())
            values.append(append[:, 1].contiguous())
            if options.save_state:
                scratch = torch.stack(
                    [copy_at(worker, w + SCRATCH_OFFSET, torch.uint8, SINGLE_LAYER_SCRATCH_BYTES) for w in windows]
                )
                save_file(
                    {
                        "scratch": scratch,
                        "append": append,
                        "resume": torch.tensor([layer, stop, token, position]),
                    },
                    str(options.save_state),
                )
            if layer == LAYERS - 1 and (len(layers) > 1 or stop == len(PHASES)):
                norm, logits, greedy = collect_logits(worker, root, windows, meta)

        write_json(out / "layout.json", geometry)

        actual = {
            "layer_ids": torch.tensor(layers),
            "token_id": token_tensor,
            "position": position_tensor,
            "hidden_states": torch.stack(hidden_rows),
            "key_append": torch.stack(keys),
            "value_append": torch.stack(values),
        }
        if logits is not None:
            actual.update(final_norm=norm, logits=logits, greedy_token=torch.tensor([greedy]))
        save_file(actual, str(out / "actual.safetensors"))
        write_json(
            out / "manifest.json",
            {
                "model": "Qwen3-1.7B",
                "mode": options.mode,
                "attention_output": "row_sharded",
                "attention_residual": "lane_archive_pull",
                "ffn_output": "row_sharded",
                "ffn_input": "compact_archive_pull",
                "ffn_stream": options.layer is None,
                "down_column_groups": len(layers) > 1,
                "down_chunk_schedule": len(layers) > 1,
                "packed_down_carry": len(layers) > 1,
                "ffn_collectors": [list(meta[0].ffn_collectors[layer]) for layer in layers] if len(layers) > 1 else [],
                "down_column_cuts": [list(cuts) for cuts in meta[0].down_cuts] if len(layers) > 1 else [],
                "down_group_cores": [
                    [[(root_core(layer) + rank) % CORES for rank in group] for group in meta[0].down_ranks[layer]]
                    for layer in layers
                ]
                if len(layers) > 1
                else [],
                "packed_residual": len(layers) > 1,
                "residual_exponent_prefix": len(layers) > 1,
                "residual_last_writer": len(layers) > 1,
                "shared_hidden_rms": len(layers) > 1,
                "shared_attention_rms": len(layers) > 1,
                "cached_attention_exponents": len(layers) > 1,
                "attention_query_pair_ready": len(layers) > 1,
                "attention_early_value_prefetch": len(layers) > 1,
                "kv_page_rows": KV_PAGE_ROWS,
                "attention_rms_last_publisher": len(layers) > 1,
                "gate_up_early_compute": len(layers) > 1,
                "gate_columns": [list(meta[0].gate_partners[layer]) for layer in layers] if len(layers) > 1 else [],
                "gate_column_split": GATE_COLUMN_SPLIT if len(layers) > 1 else 0,
                "packed_gate_carry": len(layers) > 1,
                "ffn_coalesced_upload": len(layers) > 1,
                "direct_ffn_spill": len(layers) > 1,
                "ffn_local_edges": len(layers) > 1,
                "down_local_prefix": len(layers) > 1,
                "down_singleton_prefix": len(layers) > 1,
                "down_local_segments": len(layers) > 1,
                "ffn_first_shards": [list(meta[0].ffn_first_shards[layer]) for layer in layers]
                if len(layers) > 1
                else [],
                "ffn_collector_trim": len(layers) > 1,
                "head_owned_qkv": len(layers) > 1,
                "packed_embedding": len(layers) > 1,
                "fused_first_attention": False,
                "embedding_qkv_columns": len(layers) > 1,
                "embedding_record_cuts": EMBEDDING_RECORD_CUTS if len(layers) > 1 else (),
                "qkv_chunk_schedule": len(layers) > 1,
                "qkv_column_cuts": QKV_COLUMN_CUTS if len(layers) > 1 else (),
                "qkv_rotary_reuse": len(layers) > 1,
                "down_within_ffn": len(layers) == 1,
                "hidden_archive_cores": [
                    [hidden_archive_core(layer, lane, len(layers) > 1) for lane in range(4)] for layer in range(LAYERS)
                ],
                "cross_layer_pipeline": False,
                "resident_decoder": False,
                "resident_tail": False,
                "layer_calendar": len(layers) > 1,
                "output_tail_carry": len(layers) > 1,
                "output_carry_pes": 2 if len(layers) > 1 else 0,
                "output_context_slices": len(layers) > 1,
                "raw_local_inputs": len(layers) > 1,
                "output_context_chunk_schedule": len(layers) > 1,
                "output_column_cuts": list(OUTPUT_COLUMN_CUTS) if len(layers) > 1 else [],
                "output_ranks": [list(output_compute_ranks(layer > layers[0])) for layer in layers]
                if len(layers) > 1
                else [],
                "hidden_input": "compact_archive_pull",
                "case": options.case,
                "token_id": token,
                "position": position,
                "layers": layers,
                "stages": options.stages,
                "layer_input": "device"
                if options.layer is None
                else ("snapshot" if state else "reference" if layer else "embedding"),
                "greedy": greedy,
            },
        )
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("compact",), default="compact")
    parser.add_argument("--case", choices=("primary", "alternate"), default="primary")
    parser.add_argument("--layer", type=int, choices=range(LAYERS))
    parser.add_argument("--stages", help="half-open stage interval FIRST:STOP, with --layer")
    parser.add_argument("--state", type=Path, help="resume an explicitly saved single-layer scratch image")
    parser.add_argument("--save-state", type=Path, help="write a snapshot after the last requested stage")
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--enable-chip-swimlane", nargs="?", const=4, default=0, type=int, choices=range(5))
    add_wse_trace_options(parser.add_argument)
    options = parser.parse_args()
    if (options.save_state or options.state) and options.layer is None:
        parser.error("snapshots require --layer")
    memory, sync = options.enable_memory_trace, options.enable_sync_trace
    if memory or sync:
        from simpler_setup.tools.wse.runner import capture_directory, run_capture  # noqa: PLC0415

        if capture_directory() is None:
            run_capture(
                options.out.resolve(),
                [sys.executable, "-m", __spec__.name, *sys.argv[1:]],
                memory=memory,
                sync=sync,
                chip_level=options.enable_chip_swimlane,
            )
            return
    run(options)
    if options.enable_chip_swimlane and not (memory or sync):
        from simpler_setup.tools.wse.capture_export import export_capture  # noqa: PLC0415

        export_capture(options.out.resolve(), memory=False, sync=False, chip_level=options.enable_chip_swimlane)


if __name__ == "__main__":
    main()
