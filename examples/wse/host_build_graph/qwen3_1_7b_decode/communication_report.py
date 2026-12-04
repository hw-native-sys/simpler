# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare completed Qwen decode transfers and their issuing PE's measured execution intervals."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from html import escape
from itertools import pairwise
from pathlib import Path
from string import Template

from .gate_projection import (
    DOWN_LOCAL_READY_SLOT,
    FFN_NORM_READY,
    FFN_SHARD_READY,
    FFN_SPILL_BYTES,
    GATE_CARRY_READY,
    GATE_PART_DONE,
    collector_ffn_rows,
    decode_ffn_spill,
    direct_ffn_packet,
    down_group_cores,
    down_local_prefix,
    down_residual_refetches,
    ffn_packet_spans,
    ffn_row_bounds,
    gate_carry_fragments,
    gate_carry_raw_sizes,
    gate_carry_rows,
    gate_columns,
    gate_input_span,
    local_ffn_edge,
)
from .output_projection import (
    CONTEXT_HEAD_COLUMNS,
    OUTPUT_TAIL_COLUMNS,
    attention_lane_core,
    context_readers,
    context_segments,
    down_carry_interval,
    output_carry_bytes,
    output_carry_pes,
    output_core,
    output_packet_pes,
    output_placements,
    output_rank,
    output_residual_refetches,
    output_tail_carry_parts,
    output_tail_route,
    packed_columns,
    qkv_carry_sizes,
    qkv_columns,
    qkv_input_span,
    residual_source_row,
)

PRIVATE = 2**64 - 1
FFN_SOURCE_HEADER_BYTES = 2
CONTEXT_SLOT_BYTES = 1 + 2 * 128 * 2
DOWN_LOCAL_COMPUTE = 7
DOWN_CHUNK_COMPUTE = DOWN_LOCAL_COMPUTE + 1
DOWN_ROUND_STEP = 324
GATE_UP_ROUND_STEP = 296
GATE_UP_EARLY_COMPUTE = DOWN_CHUNK_COMPUTE + 31
OUTPUT_COLUMN_COMPUTE = GATE_UP_EARLY_COMPUTE + 1
OUTPUT_K_BLOCK_COLUMNS = 296
OUTPUT_CONTEXT_READY = 10
QKV_CHUNK_COMPUTE = OUTPUT_COLUMN_COMPUTE + 1
QKV_CHUNKS = 7
QKV_INPUT_READY = 3
QKV_ROTARY_PREPARE = QKV_CHUNK_COMPUTE + (1 << QKV_CHUNKS) - 1
GATE_SLICE_COMPUTE = QKV_ROTARY_PREPARE + 1
GATE_CARRY_FOLD = GATE_SLICE_COMPUTE + 1
OUTPUT_CHUNK_COMPUTE = GATE_CARRY_FOLD + 1
GATE_CHUNK_COMPUTE = OUTPUT_CHUNK_COMPUTE + 3
GATE_CHUNK_LIMIT = GATE_CHUNK_COMPUTE + 15
DOWN_LOCAL_PREFIX_COMPUTE = GATE_CHUNK_LIMIT


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("w") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def events(run, kind):
    files = sorted((run / "transfers").glob(kind + "-core*-pe*.tsv"))
    if not files:
        raise ValueError(f"missing measured {kind} files in {run}")
    for f in files:
        with f.open() as stream:
            for row in csv.reader(stream, delimiter="\t"):
                yield tuple(map(int, row))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def owner(core):
    return "Global" if core == -1 else f"Core {core}"


def merge_intervals(intervals):
    spans = []
    for start, end in sorted(intervals):
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return spans


def elapsed(spans):
    return sum(e - s for s, e in spans)


def captures(run):
    paths = (
        [run]
        if (run / "chip_swimlane_records.json").exists()
        else sorted(path.parent for path in run.glob("*/chip_swimlane_records.json"))
    )
    require(paths, "Missing chip swimlane")
    for path in paths:
        table = read_json(path / "phase_names.json")
        fallback = int(path.name.split("-")[1]) if path.name.startswith("layer-") else None
        names = {t["task_id"]: (t.get("layer", fallback), t["stage"], t["name"]) for t in table}
        require(
            len(names) == len(table) and all(type(layer) is int and 0 <= layer < 28 for layer, _, _ in names.values()),
            "Each launch must identify every task's actual layer",
        )
        yield path, names, read_json(path / "chip_swimlane_records.json")


def category(stage, src, dst, issuer, mode, attention_rows=False, ffn_rows=False):
    if src == -1:
        return "KV read"
    if dst == -1:
        return "KV append"
    if stage == "ATTENTION":
        return "QKV gather" if issuer == dst else "Context scatter"
    if stage in ("GATHER", "SCATTER_CONTEXT"):
        return "QKV gather" if stage == "GATHER" else "Context scatter"
    if stage == "EMBED":
        return "Embedding broadcast"
    if attention_rows and stage == "O_PROJECT":
        return "Context gather" if issuer == dst else "Attention output shard"
    if ffn_rows and stage == "FFN":
        require(issuer == src, "The FFN shard owner must write the collector")
        return "FFN activation shard"
    if ffn_rows and stage == "DOWN_PROJECT":
        return "FFN input gather" if issuer == dst else "FFN output shard"
    if mode == "compact" and stage in ("O_PROJECT", "DOWN_PROJECT"):
        require(issuer == src, "Expected producer to push its partial sum")
        return "O reduction" if stage == "O_PROJECT" else "Down reduction"
    if mode == "compact" and stage in ("REDUCE_O", "REDUCE_DOWN"):
        require(issuer == src, "Compact reduction root should read partial sums locally")
    if mode in ("placed", "compact") and stage in ("REDUCE_O", "REDUCE_DOWN") and issuer == src:
        return "Attention residual broadcast" if stage == "REDUCE_O" else "Hidden broadcast"
    if stage in ("REDUCE_O", "REDUCE_DOWN"):
        return "O reduction" if stage == "REDUCE_O" else "Down reduction"
    if stage in ("DISTRIBUTE_O", "DISTRIBUTE_DOWN"):
        return "Attention residual broadcast" if stage == "DISTRIBUTE_O" else "Hidden broadcast"
    if stage == "GREEDY":
        return "Candidate gather"
    raise ValueError(f"Unclassified completed transfer in {stage}: {src} → {dst} issued by {issuer}")


class Communication:
    def __init__(self, run):
        self.run = run
        self.manifest = read_json(run / "manifest.json")
        self.lane_residual = self.manifest.get("attention_residual") == "lane_archive_pull"
        self.down_fused = self.manifest.get("down_within_ffn", False)
        self.cross_layer = self.manifest.get("cross_layer_pipeline", False)
        self.resident_decoder = self.manifest.get("resident_decoder", False)
        self.resident_tail = self.manifest.get("resident_tail", False)
        self.ffn_stage = "O_FFN_DOWN" if self.down_fused else "O_FFN"
        self.attention_publications = {}
        self.attention_acquires = {}
        self.head_owned_qkv = self.manifest.get("head_owned_qkv", False)
        self.prepared_heads = {}
        self.qkv_head_acquires = {}
        self.qkv_head_releases = {}
        self.ffn_stream = self.manifest.get("ffn_stream", False)
        self.ffn_coalesced = self.manifest.get("ffn_coalesced_upload", False)
        self.column_groups = self.manifest.get("down_column_groups", False)
        self.chunk_schedule = self.manifest.get("down_chunk_schedule", False)
        self.ffn_source_header_bytes = FFN_SOURCE_HEADER_BYTES + (6 if self.column_groups else 0)
        self.ffn_source_slot_bytes = self.ffn_source_header_bytes + 6 * 65
        self.down_local_chunks = {}
        self.down_chunk_batches = defaultdict(list)
        self.gate_up_early = {}
        self.gate = self.manifest.get("gate_columns", ())
        self.gate_cut = self.manifest.get("gate_column_split", 0)
        self.packed_gate_carry = self.manifest.get("packed_gate_carry", False)
        self.gate_carry_buffer = "gate_wire" if self.packed_gate_carry else "gate_carry"
        self.gate_chunks = defaultdict(list)
        self.gate_folds = {}
        self.gate_finishers = {}
        self.gate_carries = {}
        self.down_residual_acquires = {}
        self.ffn_slot_publications = {}
        self.output_cuts = self.manifest.get("output_column_cuts", ())
        self.output_ranks = output_placements(self.manifest, 4)
        self.output_context_slices = self.manifest.get("output_context_slices", False)
        self.output_carry_pes = output_carry_pes(self.manifest, 4)
        self.output_computes = {}
        self.output_batches = defaultdict(list)
        self.local_context_publications = {}
        self.qkv_chunk_schedule = self.manifest.get("qkv_chunk_schedule", False)
        self.qkv_rotary_reuse = self.manifest.get("qkv_rotary_reuse", False)
        self.qkv_rotary_spans = {}
        self.qkv_cuts = self.manifest.get("qkv_column_cuts", ())
        self.qkv_chunk_batches = defaultdict(list)
        self.qkv_carry_waits = {}
        self.qkv_refetch_words = defaultdict(list)
        self.qkv_routes = {}
        self.output_routes = {}
        self.column_paths = {}
        self.column_carry = {}
        self.packed_down_carry = self.manifest.get("packed_down_carry", False)
        self.ffn_collector_acquires = {}
        self.packed_residual = self.manifest.get("packed_residual", False)
        self.shared_hidden_rms = self.manifest.get("shared_hidden_rms", False)
        self.shared_attention_rms = self.manifest.get("shared_attention_rms", False)
        self.scale_waits = {}
        self.scale_releases = {}
        self.residual_packets = {}
        self.ffn_stream_sizes = {}
        self.ffn_publications = {}
        self.ffn_acquires = {}
        self.hidden_releases = {}
        self.hidden_acquires = {}
        self.vocab_acquires = {}
        self.candidate_interval = None
        self.candidate_sources = set()
        self.context_acquires = {}
        self.paired_context = self.manifest.get("paired_context", False)
        self.context_packets = {}
        self.last_context_release = {}
        require(
            self.manifest["layers"] == list(range(28)) and self.manifest["layer_input"] == "device",
            "Full device decode required",
        )
        layout = read_json(run / "layout.json")
        self.placement = layout["cores"]
        self.deployed_cores = len(layout["cores"])
        self.cap = {c["core_id"]: c["application_bytes"] for c in layout["cores"]}
        self.kv = layout["global_kv"]
        self.cap[-1] = self.kv["window_bytes"]
        self.records = []
        self.origin = None
        self.windows = {}
        self.calendar_windows = {}
        self.inline_owner = {}
        self.wait_spans = defaultdict(list)
        self.execution_cores = defaultdict(set)
        self.scratch = {r["name"]: r for r in layout["scratch"]}
        self.coalesced_output = "output_packet" in self.scratch
        self.packet_uploads = {}
        self.output_pair_uploads = {}
        self.packet_publications = {}
        self.mailboxes = defaultdict(list)
        self.root_bounds = {}
        self.mailbox_writes = Counter()
        self.layer_spans = defaultdict(list)
        self.launch_spans = []
        self.stats = defaultdict(Counter)
        self.samples = {}
        self.sync = Counter()
        self.links = Counter()
        self.flows = 0

    def add(self, when, core, pe, name, kind, args, phase="i", **kwargs):
        # Keep integer ns until serialization with a single origin across the entire run.
        self.records.append(
            {
                "ph": phase,
                "name": name,
                "cat": kind,
                "pid": 1,
                "tid": 1 + core * self.pes + pe,
                "ts": (when - self.origin) / 1000,
                "args": args,
                **({"s": "t"} if phase == "i" else {}),
                **kwargs,
            }
        )

    def edge(self, source, dest, name):
        # The source and destination carry actual issuer identities and timestamps.
        if source[0] > dest[0]:
            self.sync["timestamp_inversions_without_edge"] += 1
            return
        self.flows += 1
        for point, phase in ((source, "s"), (dest, "f")):
            t, core, pe, args = point
            self.add(
                t,
                core,
                pe,
                name,
                "qwen.dependency",
                args,
                phase,
                id=self.flows,
                **({"bp": "e"} if phase == "f" else {}),
            )

    def calendars(self):
        for path, names, raw in captures(self.run):
            self.pes = raw["metadata"]["pes_per_core"]
            self.cores = raw["metadata"]["core_count"]
            require(raw["metadata"]["device_clock_domain"] == "host_monotonic_ns", "Unrecognized timestamp domain")
            times = [r["monotonic_ns"] for r in raw["pe_records"]]
            if self.origin is None:
                self.origin = min(times)
            bounds = {}
            for r in raw["pe_records"]:
                if r["kind"] not in ("KERNEL_BEGIN", "KERNEL_END"):
                    continue
                layer, stage, name = names[r["task_id"]]
                core, pe = r["core_id"], r["pe_id"]
                require(0 <= core < self.cores and 0 <= pe < self.pes, "Unexpected issuing PE")
                key = (layer, stage, core, pe)
                pair = bounds.setdefault(key, [None, None, r["task_id"], name])
                i = int(r["kind"] == "KERNEL_END")
                require(pair[i] is None, "Duplicate kernel boundary")
                pair[i] = r["monotonic_ns"]
            for key, (start, end, task, name) in bounds.items():
                layer, stage, core, pe = key
                require(
                    start is not None and end is not None and start <= end and key not in self.calendar_windows,
                    f"Unpaired or duplicated PE invocation: {key}",
                )
                self.calendar_windows[key] = (start, end, task, name)
                if name not in ("DECODE", "QKV_ATTENTION"):
                    self.layer_spans[layer].append((start, end))
                    self.windows[key] = (start, end, task, name)
                self.execution_cores[layer, name].add(core)
                if name in ("DISTRIBUTE_O", "DISTRIBUTE_DOWN", "REDUCE_O", "REDUCE_DOWN"):
                    self.root_bounds[layer, name, core, pe] = (start, end)
                self.add(
                    start,
                    core,
                    pe,
                    f"L{layer:02} · {name}",
                    "wse.kernel",
                    {"layer": layer, "stage": stage, "task_id": task, "core_id": core, "pe_id": pe},
                    "X",
                    dur=(end - start) / 1000,
                )
            self.launch_spans.append(
                {
                    "directory": path.name,
                    "start_ns": min(x[0] for x in bounds.values()),
                    "end_ns": max(x[1] for x in bounds.values()),
                    "tasks": len(names),
                }
            )
            self.predecessors(raw, names)

    def inline_placement(self, layer, stage, core, pe):
        rank = (core - self.layer_root(layer)) % self.deployed_cores
        if stage >= 4 and layer != self.manifest["layers"][-1]:
            return False
        if stage == 6:
            return rank == 0 and pe == core % self.pes
        if stage >= 3:
            return 0 <= core < self.deployed_cores
        return rank < 32 and (stage == 1 or rank % self.pes == 0)

    def inline_stages(self):
        self.down_prefix_stages = {}
        names = {1: "QKV", 2: "ATTENTION"}
        if self.resident_decoder:
            names[3] = self.ffn_stage
        if self.resident_tail:
            names.update({4: "VOCAB", 5: "LOCAL_BEST", 6: "GREEDY"})
        layers = len(self.manifest["layers"])
        first_attention_inline = self.manifest.get("fused_first_attention", False)
        previous_end = {}
        stage_records = {
            GATE_CARRY_FOLD: (self.gate, self.gate_folds),
            GATE_UP_EARLY_COMPUTE: (self.manifest.get("gate_up_early_compute"), self.gate_up_early),
            OUTPUT_COLUMN_COMPUTE: (self.output_cuts, self.output_computes),
        }
        for begin, end, layer, stage, core, pe in events(self.run, "stage"):
            if OUTPUT_CHUNK_COMPUTE <= stage < OUTPUT_CHUNK_COMPUTE + 3:
                require(self.manifest.get("output_context_chunk_schedule"), "Unexpected output K block")
                key = layer, core, pe
                self.output_batches[key].append((begin, end, stage - OUTPUT_CHUNK_COMPUTE + 1))
                first, last = self.output_computes.get(key, (begin, end))
                self.output_computes[key] = min(first, begin), max(last, end)
                continue
            if stage == DOWN_LOCAL_PREFIX_COMPUTE:
                key = layer, core, pe
                require(
                    self.manifest.get("down_local_prefix") and key not in self.down_prefix_stages,
                    "Unexpected local Down work",
                )
                self.down_prefix_stages[key] = begin, end
                continue
            if stage == GATE_SLICE_COMPUTE or GATE_CHUNK_COMPUTE <= stage < GATE_CHUNK_LIMIT:
                require(self.gate, "Unexpected Gate/up interval")
                mask = stage - GATE_CHUNK_COMPUTE + 1 if stage >= GATE_CHUNK_COMPUTE else 0
                self.gate_chunks[layer, core, pe].append((begin, end, mask))
                continue
            if stage == QKV_ROTARY_PREPARE:
                key = layer, core
                require(
                    self.qkv_rotary_reuse and pe == 0 and key not in self.qkv_rotary_spans,
                    "Unexpected rotary coefficient preparation",
                )
                self.qkv_rotary_spans[key] = begin, end
                continue
            if self.qkv_chunk_schedule and QKV_CHUNK_COMPUTE <= stage < QKV_CHUNK_COMPUTE + (1 << QKV_CHUNKS) - 1:
                self.qkv_chunk_batches[layer, core, pe].append((begin, end, stage - QKV_CHUNK_COMPUTE + 1))
                continue
            if stage in stage_records:
                enabled, records = stage_records[stage]
                key = layer, core, pe
                require(enabled and key not in records, "Unexpected or repeated projection interval")
                records[key] = begin, end
                continue
            if self.chunk_schedule and DOWN_CHUNK_COMPUTE <= stage < GATE_UP_EARLY_COMPUTE:
                self.down_chunk_batches[layer, core, pe].append((begin, end, stage - DOWN_CHUNK_COMPUTE + 1))
                continue
            if stage == DOWN_LOCAL_COMPUTE and (self.column_groups or self.manifest.get("down_local_chunks", False)):
                key = layer, core, pe
                require(key not in self.down_local_chunks, "Duplicate Down local GEMV interval")
                self.down_local_chunks[key] = begin, end
                continue
            startup = first_attention_inline and layer == 0 and stage in (1, 2)
            require(
                0 <= layer < layers and stage in names and (layer > 0 or stage == 3 or startup), "Invalid inline stage"
            )
            name = names[stage]
            require(
                0 <= pe < self.pes and self.inline_placement(layer, stage, core, pe),
                "Inline stage placement",
            )
            key = layer, stage, core, pe
            parent = (0, 1, core, pe) if startup else ((0 if self.resident_decoder else layer - 1), 3, core, pe)
            start, stop, task, parent_name = self.calendar_windows[parent]
            require(
                start <= begin <= end <= stop
                and parent_name in ("DECODE", self.ffn_stage, "QKV_ATTENTION")
                and key not in self.windows,
                "Inline stage is outside its parent PE kernel",
            )
            require(previous_end.get((core, pe), start) <= begin, "Overlapping app stages on one PE")
            previous_end[core, pe] = end
            if stage == 2:
                require(self.windows[layer, 1, core, pe][1] <= begin, "Inline Attention overlaps its local QKV")
            self.windows[key] = begin, end, task, name
            self.inline_owner[key] = parent
            self.execution_cores[layer, name].add(core)
            if self.resident_decoder:
                self.layer_spans[layer].append((begin, end))
            self.add(
                begin,
                core,
                pe,
                f"L{layer:02} · {name}",
                "qwen.stage",
                {"layer": layer, "task_id": task, "core_id": core, "pe_id": pe},
                "X",
                dur=(end - begin) / 1000,
            )
        expected = (layers - 1 + first_attention_inline) * (32 + 8)
        if self.resident_decoder:
            expected += layers * self.deployed_cores
        expected = expected * self.pes + (2 * self.deployed_cores * self.pes + 1 if self.resident_tail else 0)
        require(len(self.inline_owner) == expected, "Missing inline decoder stages")

    def layer_root(self, layer):
        return (4 * layer + layer % 4) % self.deployed_cores

    def predecessors(self, raw, names):
        # For readability show one witnessed consumer per declared predecessor relationship.
        # Every successful check is counted; a declared dependency alone never creates an arrow.
        words = raw.get("calendar_sync", [])
        publishers = {}
        for r in words:
            if r["role"] == "completion" and r["operation"] == "add" and r["previous"] < r["target"] == r["value"]:
                key = (r["offset"], r["target"])
                require(key not in publishers, "Ambiguous calendar release")
                publishers[key] = r
        waits = {t["task_id"]: t["waits"] for t in raw["tasks"]}
        seen = set()
        for r in sorted(words, key=lambda item: item["monotonic_ns"]):
            if r["role"] != "predecessor" or r["operation"] != "load" or r["value"] != r["target"]:
                continue
            self.sync["calendar_successful_checks"] += 1
            pub = publishers.get((r["offset"], r["target"]))
            if pub is None:
                continue
            src = pub["task_id"]
            dst = r["task_id"]
            require(src in waits[dst], "Observed predecessor word differs from dependency list")
            if (src, dst) in seen or pub["monotonic_ns"] > r["monotonic_ns"]:
                continue
            seen.add((src, dst))
            points = []
            for row, role in ((pub, "Calendar completed"), (r, "Predecessor observed")):
                layer, stage, name = names[row["task_id"]]
                args = {
                    "layer": layer,
                    "stage": name,
                    "task_id": row["task_id"],
                    "sync_offset": row["offset"],
                    "target": row["target"],
                    "value": row["value"],
                    "role": row["role"],
                    "seq": row["seq"],
                }
                point = (row["monotonic_ns"], row["core_id"], row["pe_id"], args)
                self.add(*point[:3], role, "wse.calendar.sync", args)
                points.append(point)
            self.edge(*points, "Calendar predecessor")
        self.sync["calendar_edges"] += len(seen)

    def window(self, beg, end, layer, stage, core, pe):
        a, b, task, name = self.windows[layer, stage, core, pe]
        require(a <= beg <= end <= b, f"Access outside PE kernel: L{layer} {name} C{core} PE{pe}")
        return task, name

    def check_mailbox(self, layer, stage, core, pe, dst, offset, size, beg, end):
        layout = self.scratch["reduction_inbox"]
        slot_bytes, rest = divmod(layout["bytes"], 52 * self.pes)
        require(rest == 0 and slot_bytes == 2064, "Unexpected compact reduction inbox geometry")
        slot, misalignment = divmod(offset - layout["offset"], slot_bytes)
        require(
            misalignment == 0 and 0 <= slot < 52 * self.pes and slot % self.pes == pe and 0 < size <= slot_bytes,
            "Partial sum crosses its assigned inbox slot",
        )
        consumer = "REDUCE_O" if stage == "O_PROJECT" else "REDUCE_DOWN"
        require(self.execution_cores[layer, consumer] == {dst}, "Partial sum missed the actual reduction core")
        consumer_begin, consumer_end = self.root_bounds[layer, consumer, dst, pe]
        require(end <= consumer_begin, "Reduction PE started before inbox push completed")
        self.mailboxes[dst, slot].append((beg, consumer_end, layer, stage, core))
        self.mailbox_writes[layer, stage] += 1

    def ffn_weight_shards(self):
        shards = {}
        rows = {}
        for placement in self.placement:
            core = placement["core_id"]
            for weight in placement["weights"]:
                names = weight["name"].split(".")
                if len(names) != 6 or names[3] != "mlp":
                    continue
                target = {"gate_proj": shards, "down_proj": rows}.get(names[4])
                if target is not None:
                    target[int(names[2]), core] = weight["low"], weight["high"]
        if self.gate:
            shards = {
                (layer, core): (first, stop)
                for layer in self.manifest["layers"]
                for core, (first, stop) in enumerate(pairwise(ffn_row_bounds(layer)))
            }
        return shards, rows

    def ffn_publisher(self, layer, logical_core):
        if self.gate:
            partner = self.gate[layer][logical_core]
            if partner:
                core = partner - 1 if partner > 0 else logical_core
                return core, self.gate_finishers[layer, core][3]
        return logical_core, (logical_core + layer) % self.pes

    def ffn_payload(self, layer, core, low, high, pe, gather):
        if self.ffn_stream:
            archive = self.scratch["ffn_archive"]["offset"]
            if gather:
                _, size = self.ffn_stream_sizes[layer, pe]
                panel = self.scratch["panel"]
                packed = archive + self.deployed_cores // self.pes * self.ffn_source_slot_bytes
                return packed, panel["offset"] + pe * (panel["bytes"] // self.pes), size
            source_slot = archive + (core % (self.deployed_cores // self.pes)) * self.ffn_source_slot_bytes
            packet = self.scratch["hidden_packet"]
            return packet["offset"] + pe * (packet["bytes"] // self.pes), source_slot, None
        if "ffn_archive" in self.scratch:
            archive = self.scratch["ffn_archive"]
            raw = self.scratch["ffn_input"]
            recs = raw["bytes"] // 64
            record = archive["bytes"] // recs
            offset = archive["offset"] + low // 32 * record
            packet = self.scratch["hidden_packet"]
            staging = packet["offset"] + pe * (packet["bytes"] // self.pes)
            size = (high - low) // 32 * record
            return (offset, staging, size) if gather else (staging, offset, size)
        offset = self.scratch["ffn_input"]["offset"] + low * 2
        source = offset if gather else self.scratch["ffn"]["offset"]
        return source, offset, (high - low) * 2

    def ffn_collector(self, layer, lane, down_cores):
        width = self.deployed_cores // self.pes
        planned = self.manifest.get("ffn_collectors")
        return planned[layer][lane] if planned else min(c for c in down_cores if c // width == lane)

    def hidden_output_payload(self, layer, core, pe, low, archive_start, bytes_per_shard, lane_bytes):
        if self.coalesced_output:
            if pe != self.packet_uploads[layer, core][0]:
                return None
            if self.packed_residual:
                shard = self.scratch["output_shard"]
                return shard["offset"], archive_start + low * 2, shard["bytes"]
            return (
                self.scratch["output_packet"]["offset"],
                archive_start + low * 2 // lane_bytes * bytes_per_shard,
                self.pes * bytes_per_shard,
            )
        packet = self.scratch["hidden_packet"]
        return (
            packet["offset"] + pe * (packet["bytes"] // self.pes),
            archive_start + (low * 2 // lane_bytes + pe) * bytes_per_shard,
            bytes_per_shard,
        )

    def qkv_rank(self, layer, core):
        return (core - self.layer_root(layer)) % self.deployed_cores

    def qkv_reads_lane(self, layer, core, lane):
        return not self.qkv_cuts or bool(qkv_input_span(self.qkv_rank(layer, core), lane, self.qkv_cuts, self.pes))

    def residual_packet_payload(self, kind, source_layer, lane, core=None):
        raw = self.scratch[kind + "_fallback"]
        packets = self.scratch["hidden_packet"]
        layer_bytes = raw["bytes"] if kind == "attention" else raw["bytes"] // len(self.manifest["layers"])
        source = raw["offset"]
        if kind == "hidden":
            source += source_layer * layer_bytes
        if lane < self.pes // 2:
            source += layer_bytes // 2
        target = packets["offset"] + lane * (packets["bytes"] // self.pes)
        word = self.residual_packets[kind, source_layer, lane]
        if self.gate and kind == "attention":
            lanes = layer_bytes // (2 * self.pes)
            first, stop = lane * lanes, (lane + 1) * lanes
            records = packed_columns((0, self.gate_cut, layer_bytes // 2), first, stop, word)
            span = gate_input_span(self.gate[source_layer][core], self.gate_cut, lane)
            payload = [record for record in records if span and span[0] <= record[0] < record[1] <= span[1]]
            require(payload and (payload[0][0], payload[-1][1]) == span, "Invalid Gate/up slice")
            return source + payload[0][2], target, sum(record[3] for record in payload)
        if self.qkv_cuts and kind == "hidden" and core is not None and source_layer + 1 < len(self.manifest["layers"]):
            lanes = layer_bytes // (2 * self.pes)
            span = qkv_input_span(self.qkv_rank(source_layer + 1, core), lane, self.qkv_cuts, self.pes)
            records = packed_columns(self.qkv_cuts, lane * lanes, (lane + 1) * lanes, word)
            [record] = [row for row in records if row[:2] == span]
            return source + record[2], target, record[3]
        return source, target, word

    def ffn_paths(self):
        shards, rows = self.ffn_weight_shards()
        kernel_begins = {}
        for (layer, _, _, _), (start, _, _, name) in self.windows.items():
            key = layer, name
            kernel_begins[key] = min(start, kernel_begins.get(key, start))

        collector_width = self.deployed_cores // self.pes
        output = self.scratch["output_shard"]
        lane_bytes = output["bytes"] // self.pes
        archive = self.scratch.get("hidden_archive")
        hidden = self.scratch["hidden"]
        packet = self.scratch["hidden_packet"]
        layer_count = len(self.manifest["layers"])
        expected = {}
        for layer in self.manifest["layers"]:
            down_start = None if self.down_fused else kernel_begins[layer, "DOWN_PROJECT"]
            groups = list(range(0, self.deployed_cores, collector_width))
            down_owners = (
                {core for layer_id, core in rows if layer_id == layer}
                if self.down_fused
                else self.execution_cores[layer, "DOWN_PROJECT"]
            )
            collectors = groups
            if "hidden_archive_cores" in self.manifest:
                collectors = [self.ffn_collector(layer, lane, down_owners) for lane in range(self.pes)]
            if archive:
                archive_owners = self.manifest.get("hidden_archive_cores")
                owners = archive_owners[layer] if archive_owners else self.layer_root(layer)
                sinks = owners if isinstance(owners, list) else [owners] * self.pes
                next_layer, next_stage = (layer + 1, "QKV") if layer + 1 < layer_count else (layer, "VOCAB")
                assembly_start = 2**64 - 1 if self.cross_layer else kernel_begins[next_layer, next_stage]
                layer_bytes = archive["bytes"] // layer_count
                bytes_per_lane = layer_bytes // self.pes
                bytes_per_shard = layer_bytes // (hidden["bytes"] // lane_bytes)
                bank = self.scratch["hidden_fallback"] if self.packed_residual else archive
                archive_start = bank["offset"] + layer * (bank["bytes"] // layer_count)
                for pe, sink in enumerate(sinks):
                    readers = (
                        c
                        for c in self.execution_cores[next_layer, next_stage] - {sink}
                        if next_stage != "QKV" or self.qkv_reads_lane(next_layer, c, pe)
                    )
                    for c in readers:
                        payload = (
                            self.residual_packet_payload("hidden", layer, pe, c)
                            if self.packed_residual
                            else (
                                archive_start + pe * bytes_per_lane,
                                packet["offset"] + pe * (packet["bytes"] // self.pes),
                                bytes_per_lane,
                            )
                        )
                        expected[(next_layer, "Hidden archive read", sink, c, pe, *payload)] = 2**64 - 1
            else:
                assembly_start = kernel_begins[layer, "DISTRIBUTE_DOWN"]
                (sink,) = self.execution_cores[layer, "DISTRIBUTE_DOWN"]
                sinks = [sink] * self.pes
            for logical_core in self.ffn_upload_slots(layer, 0, self.deployed_cores):
                collector = collectors[logical_core // collector_width]
                src, pe = self.ffn_publisher(layer, logical_core)
                if src != collector:
                    low, high = shards[layer, logical_core]
                    expected[
                        (
                            layer,
                            "FFN activation shard",
                            src,
                            collector,
                            pe,
                            *self.ffn_payload(layer, logical_core, low, high, pe, gather=False),
                        )
                    ] = (
                        self.ffn_slot_publications[layer, logical_core]
                        if self.gate
                        else self.ffn_publications[layer, src, pe]
                        if self.down_fused
                        else down_start
                    )

            for core in () if self.column_groups else down_owners:
                low, high = rows[layer, core]
                require((high - low) * 2 == output["bytes"], "Unexpected down-projection shard width")
                sink = sinks[low * self.pes // (hidden["bytes"] // 2)]
                for pe in range(self.pes):
                    collector = collectors[pe]
                    if collector != core:
                        begin = shards[layer, groups[pe]][0]
                        end = shards[layer, groups[pe] + collector_width - 1][1]
                        expected[
                            (
                                layer,
                                "FFN input gather",
                                collector,
                                core,
                                pe,
                                *self.ffn_payload(layer, core, begin, end, pe, gather=True),
                            )
                        ] = assembly_start
                    if core != sink:
                        offset = pe * lane_bytes
                        if archive:
                            payload = self.hidden_output_payload(
                                layer, core, pe, low, archive_start, bytes_per_shard, lane_bytes
                            )
                            if payload is not None:
                                expected[(layer, "FFN output shard", core, sink, pe, *payload)] = assembly_start
                            continue
                        expected[
                            layer,
                            "FFN output shard",
                            core,
                            sink,
                            pe,
                            output["offset"] + offset,
                            hidden["offset"] + low * 2 + offset,
                            lane_bytes,
                        ] = assembly_start
        return expected

    def contains(self, field, offset, size):
        window = self.scratch[field]
        return window["offset"] <= offset and offset + size <= window["offset"] + window["bytes"]

    def attention_archive_paths(self, archive):
        packet = self.scratch["hidden_packet"]
        lanes = archive["bytes"] // self.pes
        rows_per_lane = self.scratch["after_attention"]["bytes"] // self.pes
        bytes_per_shard = self.scratch["output_shard"]["bytes"] // self.pes
        record = lanes // (rows_per_lane // bytes_per_shard)
        gate_begin = {}
        for (layer, _, _, _), (start, _, _, phase) in self.windows.items():
            if phase == "FFN":
                gate_begin[layer] = min(start, gate_begin.get(layer, start))

        expected = {}
        for layer in self.manifest["layers"]:
            root = (4 * layer + layer % 4) % self.deployed_cores
            for core in self.execution_cores[layer, "O_PROJECT"] - {root}:
                rank = (core - root) % self.deployed_cores
                for pe in range(self.pes):
                    row = rank // 2 * self.pes + pe
                    expected[
                        layer,
                        "Attention archive shard",
                        core,
                        root,
                        pe,
                        packet["offset"] + pe * (packet["bytes"] // self.pes),
                        archive["offset"] + row * record,
                        record,
                    ] = gate_begin[layer]
            for core in self.execution_cores[layer, "FFN"] - {root}:
                for pe in range(self.pes):
                    expected[
                        layer,
                        "Attention archive read",
                        root,
                        core,
                        pe,
                        archive["offset"] + pe * lanes,
                        packet["offset"] + pe * (packet["bytes"] // self.pes),
                        lanes,
                    ] = 2**64 - 1
        return expected

    def attention_owner(self, layer, lane):
        return attention_lane_core(
            self.layer_root(layer),
            self.deployed_cores,
            lane,
            self.pes,
            self.output_cuts,
            self.output_layer_ranks(layer),
        )

    def output_layer_ranks(self, layer):
        return self.output_ranks[layer] if self.output_ranks else ()

    def output_carry_interval(self):
        field = self.scratch.get("output_column_input", self.scratch["output_input"])
        size = field["bytes"] // self.pes
        return field["offset"] + field["bytes"] - size, size

    def is_output_carry(self, target, size):
        if self.manifest.get("output_tail_carry"):
            packet = self.scratch["output_tail_packet"]
            if target == packet["offset"] and 0 < size <= packet["bytes"]:
                return True
        offset, total = self.output_carry_interval()
        if self.output_carry_pes == self.pes:
            return (target, size) == (offset, total)
        lane_bytes = total // self.pes * self.output_carry_pes
        base = offset - total if size < lane_bytes else offset
        delta = target - base
        return 0 < size <= lane_bytes and 0 <= delta < total and delta % lane_bytes == 0

    def lane_archive_paths(self, archive):
        packet = self.scratch["hidden_packet"]
        lanes = archive["bytes"] // self.pes
        rows_per_lane = self.scratch["after_attention"]["bytes"] // self.pes
        shard = self.scratch["output_shard"]["bytes"] // self.pes
        shards_per_lane = rows_per_lane // shard
        record = lanes // shards_per_lane
        expected = {}
        for layer in self.manifest["layers"]:
            root = (4 * layer + layer % 4) % self.deployed_cores
            qkv = len(self.execution_cores[layer, "QKV"])
            for (record_layer, core, pe), deadline in self.attention_publications.items():
                if record_layer != layer or self.output_cuts:
                    continue
                rank = (core - root) % self.deployed_cores
                row = rank // 2 * self.pes + (0 if self.coalesced_output else pe)
                owner = (root + row // shards_per_lane * (qkv // self.pes)) % self.deployed_cores
                address = (
                    self.scratch["output_packet"]["offset"]
                    if self.coalesced_output
                    else packet["offset"] + pe * (packet["bytes"] // self.pes)
                )
                size = record * self.pes if self.coalesced_output else record
                target = archive["offset"] + row * record
                if self.packed_residual:
                    raw = self.scratch["attention_fallback"]
                    address, size = self.scratch["output_shard"]["offset"], self.scratch["output_shard"]["bytes"]
                    target = raw["offset"] + row // self.pes * size
                if owner != core:
                    expected[layer, "Attention archive shard", core, owner, pe, address, target, size] = deadline
            for core in self.execution_cores[layer, self.ffn_stage]:
                for pe in range(self.pes):
                    owner = self.attention_owner(layer, pe)
                    span = gate_input_span(self.gate[layer][core], self.gate_cut, pe) if self.gate else ()
                    if self.gate and span is None:
                        continue
                    if owner != core:
                        payload = (
                            self.residual_packet_payload("attention", layer, pe, core)
                            if self.packed_residual
                            else (
                                archive["offset"] + pe * lanes,
                                packet["offset"] + pe * (packet["bytes"] // self.pes),
                                lanes,
                            )
                        )
                        label = (
                            "Attention residual slice"
                            if span and 2 * (span[1] - span[0]) < rows_per_lane
                            else "Attention archive read"
                        )
                        expected[(layer, label, owner, core, pe, *payload)] = 2**64 - 1
        return expected

    def fused_transfer_category(self, src, dst, issuer, source, target, size):
        if (
            self.gate
            and self.contains(self.gate_carry_buffer, source, size)
            and self.contains(self.gate_carry_buffer, target, size)
        ):
            return "Gate/up BF16 carry"
        if (
            self.gate
            and issuer == dst
            and self.contains("attention_fallback", source, size)
            and self.contains("after_attention", target, size)
        ):
            return "Attention residual read for Down"
        if self.output_cuts and issuer == src and self.is_output_carry(target, size):
            return "Output BF16 carry"
        if (
            issuer == dst
            and self.qkv_cuts
            and self.contains("hidden_fallback", source, size)
            and self.contains("hidden", target, size)
        ):
            return "Output residual refetch"
        if issuer == dst:
            if self.manifest.get("direct_ffn_spill") and self.contains("ffn_spill", source, size):
                return "FFN input gather"
            for field, label in (
                (
                    "attention_archive",
                    "Context gather" if self.paired_context or self.output_cuts else "Attention archive read",
                ),
                ("attention_fallback", "Attention archive read" if self.packed_residual else "Attention fallback read"),
                ("context_archive", "Context gather"),
                ("context", "Context fallback read"),
                ("ffn_archive", "FFN input gather"),
                ("ffn_input", "FFN input fallback read"),
            ):
                if self.contains(field, source, size):
                    return label
        if issuer == src:
            for field, label in (
                ("attention_archive", "Attention archive shard"),
                (
                    "attention_fallback",
                    "Attention archive shard" if self.packed_residual else "Attention output fallback",
                ),
                ("ffn_archive", "FFN activation shard"),
                ("ffn_input", "FFN activation fallback"),
                ("output_input", "Down BF16 carry"),
                ("hidden_archive", "FFN output shard"),
                ("hidden_fallback", "FFN output shard" if self.packed_residual else "FFN output fallback"),
            ):
                if self.contains(field, target, size):
                    return label
        raise ValueError("Unclassified transfer in fused attention/FFN")

    def transfer_category(self, stage, src, dst, core, source_offset, destination_offset, size):
        if stage in ("O_FFN", "O_FFN_DOWN"):
            return self.fused_transfer_category(src, dst, core, source_offset, destination_offset, size)
        if (
            self.qkv_cuts
            and stage == "QKV"
            and src == core
            and dst >= 0
            and (self.contains("gathered", source_offset, size) or self.contains("hidden_packet", source_offset, size))
            and self.contains("gathered", destination_offset, size)
        ):
            return "QKV BF16 carry"
        if (
            self.paired_context
            and stage == "ATTENTION"
            and src >= 0
            and dst >= 0
            and self.contains("attention_archive", destination_offset, size)
        ):
            return "Context pair contribution"
        if (
            stage == "O_PROJECT"
            and core == dst
            and "context_archive" in self.scratch
            and self.contains("context", source_offset, size)
        ):
            return "Context fallback read"
        if "attention_archive" in self.scratch:
            if stage == "FFN" and core == dst:
                if self.contains("attention_archive", source_offset, size):
                    return "Attention archive read"
                require(self.contains("attention_fallback", source_offset, size), "Invalid attention archive source")
                return "Attention fallback read"
            if stage == "O_PROJECT" and core == src:
                if self.contains("attention_archive", destination_offset, size):
                    return "Attention archive shard"
                require(
                    self.contains("attention_fallback", destination_offset, size), "Invalid attention archive target"
                )
                return "Attention output fallback"
        if "ffn_archive" in self.scratch:
            if stage == "FFN" and core == src and self.contains("ffn_input", destination_offset, size):
                return "FFN activation fallback"
            if stage == "DOWN_PROJECT" and core == dst and self.contains("ffn_input", source_offset, size):
                return "FFN input fallback read"
        if "hidden_fallback" in self.scratch:
            if src >= 0 and dst >= 0 and stage in ("QKV", "VOCAB"):
                return (
                    "Hidden fallback read"
                    if not self.packed_residual and self.contains("hidden_fallback", source_offset, size)
                    else "Hidden archive read"
                )
            if stage == "DOWN_PROJECT" and dst != core and self.contains("hidden_fallback", destination_offset, size):
                return "FFN output fallback"
        return category(
            stage,
            src,
            dst,
            core,
            self.manifest["mode"],
            self.manifest.get("attention_output") == "row_sharded",
            self.manifest.get("ffn_output") == "row_sharded",
        )

    def check_archive_transfer_time(self, group, stage, layer, core, pe, source, beg, end):
        actor = layer, core, pe
        if self.lane_residual and group in (
            "Attention archive read",
            "Attention fallback read",
            "Attention residual slice",
        ):
            self.check_residual_transfer("attention", actor, layer, beg, end, self.attention_acquires)
        if self.lane_residual and group == "Attention output fallback":
            publishes = self.packet_publications if self.coalesced_output else self.attention_publications
            require(end <= publishes[actor], "Raw attention shard published too early")
        if self.down_fused and not self.column_groups and group in ("FFN input gather", "FFN input fallback read"):
            require(beg >= self.ffn_acquires[actor], "FFN read before its collector published")
        if self.down_fused and group == "FFN activation fallback":
            require(end <= self.ffn_publications[actor], "Raw FFN shard published too early")
        if self.ffn_stream and group in ("FFN activation fallback", "FFN input fallback read"):
            raise ValueError("FFN archive must carry its raw records inline")
        if self.coalesced_output and group in ("Attention archive shard", "FFN output shard"):
            uploader, ready, released = self.packet_uploads[layer, core]
            require(pe == uploader and ready <= beg <= end <= released, "Invalid output packet upload lifetime")
        if self.coalesced_output and group == "FFN output fallback":
            require(end <= self.packet_publications[actor], "Raw output shard published too early")
        if self.cross_layer and group in ("Hidden archive read", "Hidden fallback read"):
            acquires = self.vocab_acquires if stage == "VOCAB" else self.hidden_acquires
            self.check_residual_transfer("hidden", actor, layer if stage == "VOCAB" else layer - 1, beg, end, acquires)
        if self.cross_layer and group == "FFN output shard" and actor in self.hidden_releases:
            require(end <= self.hidden_releases[actor], "Hidden residual lane published before the packet arrived")
        if (
            self.resident_decoder
            and not (self.paired_context or self.output_cuts)
            and layer > 0
            and group in ("Context gather", "Context fallback read")
        ):
            require(beg >= self.context_acquires[layer, core, pe, source], "Context read before its head published")
            if group == "Context gather" and end < self.last_context_release[layer]:
                self.sync["early_context_copies"] += 1

    def check_residual_transfer(self, kind, actor, source_layer, begin, end, acquires):
        if actor in acquires:
            require(begin >= acquires[actor], "Residual read before its lane was published")
        if self.has_shared_rms(kind):
            _, core, pe = actor
            require(end <= self.scale_waits[kind, source_layer, core, pe][0], "Residual copy follows scale acquisition")
            if end < self.scale_releases[kind, source_layer]:
                self.sync[f"{kind}_copies_before_scale"] += 1

    def check_candidate_transfer(self, source, so, do, size, begin, end):
        packet = self.scratch["best_packet"]
        if self.candidate_interval is None:
            raise ValueError("Missing final candidate acquisition")
        acquire, reset = self.candidate_interval
        require(
            acquire <= begin <= end <= reset
            and (so, do, size) == (packet["offset"], PRIVATE, packet["bytes"])
            and source in self.candidate_sources,
            "Final candidate copy outside its published interval",
        )
        self.candidate_sources.remove(source)

    def head_owned_transfers(self):
        prepared = self.scratch["prepared"]
        head_bytes = prepared["bytes"] // self.pes
        context = self.kv["bytes"] // (len(self.manifest["layers"]) * 8 * 2 * head_bytes)
        inf = 2**64 - 1
        expected = self.qkv_routes.copy()
        for layer in self.manifest["layers"]:
            root = self.layer_root(layer)
            for head in range(8):
                leader = (root + head * self.pes) % self.deployed_cores
                partitioned = self.qkv_cuts and (layer or self.manifest.get("embedding_qkv_columns", False))
                if not partitioned:
                    q1 = (leader + 1) % self.deployed_cores
                    _, _, release = self.prepared_heads[layer, q1]
                    acquired = self.qkv_head_acquires.get((layer, leader, 1, 1), 0)
                    query = prepared["offset"] + head_bytes
                    expected[layer, "QKV gather", leader, 1, q1, query, leader, query, head_bytes] = (
                        max(release, acquired),
                        inf,
                    )
                for projection in (2, 3):
                    owner = (leader + (2 if partitioned else projection)) % self.deployed_cores
                    pe, ready, sent = self.prepared_heads[layer, owner]
                    if partitioned and (layer or self.manifest.get("fused_first_attention", False)):
                        sent = self.qkv_head_releases[layer, leader, projection]
                    src = prepared["offset"] + projection * head_bytes
                    dst = (((layer * 8 + head) * 2 + projection - 2) * context + self.manifest["position"]) * head_bytes
                    expected[layer, "KV append", owner, pe, owner, src, -1, dst, head_bytes] = ready, sent
        return expected

    def kv_page_paths(self):
        rows = self.manifest.get("kv_page_rows")
        if rows is None:
            return set()
        head_bytes = self.scratch["prepared"]["bytes"] // self.pes
        context = self.kv["bytes"] // (len(self.manifest["layers"]) * 8 * 2 * head_bytes)
        position = self.manifest["position"]
        require(0 < rows <= context, "Invalid attention KV page size")
        page_bytes = rows * head_bytes
        scratch = self.scratch["kv_page"]
        buffers, remainder = divmod(scratch["bytes"], self.pes * page_bytes)
        require(buffers in (1, 2) and remainder == 0, "Invalid attention KV buffer")
        expected = set()
        for layer in self.manifest["layers"]:
            for head in range(8):
                core = (self.layer_root(layer) + head * self.pes) % self.deployed_cores
                for pe in range(self.pes):
                    first = (position + 1) * pe // self.pes
                    end = (position + 1) * (pe + 1) // self.pes
                    prefix_end = min(end, position)
                    pages = [(i, min(i + rows, prefix_end)) for i in range(first, prefix_end, rows)]
                    if end > position and first < end:
                        pages.append((position, position + 1))
                    for page, (start, stop) in enumerate(pages):
                        target = scratch["offset"] + (buffers * pe + page % buffers) * page_bytes
                        for kind in range(2):
                            base = ((layer * 8 + head) * 2 + kind) * context * head_bytes
                            source = base + start * head_bytes
                            expected.add((layer, core, pe, source, target, (stop - start) * head_bytes))
        return expected

    def check_kv_page(self, layer, core, pe, source, target, size, begin, end):
        head_bytes = self.scratch["prepared"]["bytes"] // self.pes
        context = self.kv["bytes"] // (len(self.manifest["layers"]) * 8 * 2 * head_bytes)
        page, timestep = divmod(source // head_bytes, context)
        head, kind = divmod(page - layer * 8 * 2, 2)
        position = self.manifest["position"]
        require(
            0 <= head < 8
            and core == (self.layer_root(layer) + head * self.pes) % self.deployed_cores
            and source % head_bytes == 0
            and size % head_bytes == 0
            and timestep + size // head_bytes <= position + 1,
            "Invalid attention KV page",
        )
        stop = timestep + size // head_bytes
        if "kv_page_rows" in self.manifest:
            page = layer, core, pe, source, target, size
            require(page in self.pending_kv_pages, "Unexpected or repeated attention KV page")
            self.pending_kv_pages.remove(page)
        inline = layer > 0 or self.manifest.get("fused_first_attention", False)
        if inline:
            publication = layer, core, 2 + kind
            if stop == position + 1:
                require(
                    begin >= self.qkv_head_acquires[(*publication, pe)],
                    "Attention read the current KV page before acquiring its append",
                )
            elif end < self.qkv_head_releases[publication]:
                self.sync["prefix_kv_pages_before_append"] += 1
        details: dict[str, object] = {"kv_operand": "V" if kind else "K", "kv_tokens": [timestep, stop]}
        if not kind and inline and stop <= position:
            carry = self.qkv_carry_waits.get((layer, core, pe))
            if carry and end <= carry[0]:
                self.sync["key_pages_before_qkv_carry_wait"] += 1
                details["before_qkv_carry_wait"] = True
                overlap = max(0, min(end, carry[1]) - begin)
                self.sync["key_prefetch_before_qkv_carry_pe_ns"] += overlap
                details["qkv_carry_overlap_ns"] = overlap
            scale = self.scale_releases.get(("hidden", layer - 1))
            if scale is not None and begin < scale:
                overlap = min(end, scale) - begin
                self.sync["key_prefetch_before_hidden_rms_pe_ns"] += overlap
                self.sync["key_pages_started_before_hidden_rms"] += 1
                details["hidden_rms_overlap_ns"] = overlap
            query_words = (0,) if self.manifest.get("attention_query_pair_ready") else (0, 1)
            if end <= max(self.qkv_head_releases[layer, core, query] for query in query_words):
                self.sync["key_pages_before_queries_ready"] += 1
                details["before_queries_ready"] = True
        if kind and end <= self.softmax_first_acquire.get((layer, core, pe), 0):
            require(timestep + size // head_bytes <= position, "Value prefetch includes the pending KV append")
            self.sync["prefetched_value_pages"] += 1
            overlaps = begin < self.softmax_ready[layer, core]
            self.sync["value_prefetch_before_softmax_ready"] += overlaps
            details.update(prefetched=True, started_before_softmax_ready=overlaps)
            if self.manifest.get("attention_early_value_prefetch"):
                require(
                    self.score_releases[layer, core, pe] <= begin,
                    "PE prefetches V before publishing its own scores",
                )
                early = begin < max(self.score_releases[layer, core, author] for author in range(self.pes))
                self.sync["value_prefetch_before_all_scores"] += early
                details["started_before_all_scores_ready"] = early
        return details

    def check_head_transfer(self, pending, route, begin, end):
        layer, group, core, pe, _, source, _, target, size = route
        if group == "KV read":
            return self.check_kv_page(layer, core, pe, source, target, size, begin, end)
        lifetime = pending.pop(route, None)
        require(lifetime is not None and lifetime[0] <= begin <= end <= lifetime[1], "Invalid QKV head transfer")
        return {}

    def context_transfer_paths(self):
        if self.output_cuts:
            return self.output_context_paths()
        archive = self.scratch["attention_archive"]
        packet = self.scratch["hidden_packet"]
        stride = packet["bytes"] // self.pes
        require(2 * CONTEXT_SLOT_BYTES <= min(archive["bytes"], stride), "Context pair exceeds its buffers")
        boundary = archive["offset"] + CONTEXT_SLOT_BYTES
        expected = {}
        for layer in self.manifest["layers"]:
            root = self.layer_root(layer)
            for lane in range(self.pes):
                owner = (root + lane * self.pes) % self.deployed_cores
                other = (owner + self.pes * self.pes) % self.deployed_cores
                left, _, _, _, left_clear = self.context_packets[layer, lane]
                right, author, prepared, ready, right_clear = self.context_packets[layer, lane + self.pes]
                route = (
                    layer,
                    "Context pair contribution",
                    other,
                    author,
                    other,
                    packet["offset"] + author * stride,
                    owner,
                    boundary,
                    right,
                )
                expected[route] = prepared, ready
                for rank in range(0, 32, 2):
                    core = (root + rank) % self.deployed_cores
                    if core == owner:
                        continue
                    acquired = max(self.context_acquires[layer, core, lane, c] for c in (owner, other))
                    route = (
                        layer,
                        "Context gather",
                        core,
                        lane,
                        owner,
                        boundary - left,
                        core,
                        packet["offset"] + lane * stride,
                        left + right,
                    )
                    expected[route] = acquired, min(left_clear, right_clear)
        return expected

    def context_input(self, layer, core, head, word):
        cuts = self.output_cuts if self.output_context_slices else ()
        segments = context_segments(cuts, head, word)
        if len(segments) == 1:
            return segments[0]
        rank = (core - self.layer_root(layer)) % self.deployed_cores
        ranks = self.output_layer_ranks(layer)
        group = (ranks.index(rank) if ranks else rank // 2) // self.pes
        first, last = cuts[group : group + 2]
        [record] = [row for row in segments if row[0] < last and first < row[1]]
        return record

    def output_context_paths(self):
        archive = self.scratch["attention_archive"]
        packet = self.scratch["hidden_packet"]
        stride = packet["bytes"] // self.pes
        expected = self.output_routes.copy()
        for layer in self.manifest["layers"]:
            root = self.layer_root(layer)
            for head in range(8):
                source = (root + head * self.pes) % self.deployed_cores
                word, _, _, _, clear = self.context_packets[layer, head]
                for core, pe in context_readers(
                    self.output_cuts, head, root, self.deployed_cores, self.pes, self.output_layer_ranks(layer)
                ):
                    if core == source:
                        continue
                    acquired = self.context_acquires[layer, core, pe, source]
                    first_compute = (
                        self.local_context_publications[layer, core, pe]
                        if self.manifest.get("output_context_chunk_schedule")
                        else min(self.output_computes[layer, core, p][0] for p in range(self.pes))
                    )
                    _, _, packet_offset, size = self.context_input(layer, core, head, word)
                    route = (
                        layer,
                        "Context gather",
                        core,
                        pe,
                        source,
                        archive["offset"] + packet_offset,
                        core,
                        packet["offset"] + pe * stride,
                        size,
                    )
                    expected[route] = acquired, min(clear, first_compute)
        return expected

    def check_attention_transfer(self, qkv_transfers, context_paths, route, begin, end, details):
        layer, group, *_, size = route
        if self.head_owned_qkv and group in (
            "KV read",
            "QKV gather",
            "KV append",
            "QKV BF16 carry",
            "Output residual refetch",
        ):
            details.update(self.check_head_transfer(qkv_transfers, route, begin, end))
        if (self.paired_context or self.output_cuts) and group in (
            "Context pair contribution",
            "Context gather",
            "Output BF16 carry",
        ):
            valid = context_paths.pop(route, None)
            require(valid is not None and valid[0] <= begin <= end <= valid[1], "Invalid output projection copy")
            residual = self.output_tail_copies.pop(route, None)
            if residual is not None:
                details.update(residual_bytes=residual, residual_columns=list(OUTPUT_TAIL_COLUMNS))
            if group == "Context gather" and end < self.last_context_release[layer]:
                self.sync["early_context_copies"] += 1
        if group == "Context gather" and "context_packet_bytes" in self.manifest:
            require(size == self.manifest["context_packet_bytes"], "Unexpected attention context packet width")

    def check_ffn_transfer(self, paths, route, begin, end, details):
        layer, group, source_core, target_core, pe, source, destination, size = route
        if (
            group == "FFN input gather"
            and self.manifest.get("direct_ffn_spill")
            and self.contains("ffn_spill", source, size)
        ):
            details["direct_ffn_spill"] = True
        if self.column_groups and group in ("FFN input gather", "Down BF16 carry"):
            bounds = self.column_paths.pop(route, None)
            if bounds is None and group == "FFN input gather":
                edge = self.ffn_edge_paths.pop((layer, source_core, target_core, pe, destination), None)
                if edge is not None:
                    bounds, archive_offset, archive_size, (first, last, prefix), split = edge
                    records = (last - first) // 32
                    omitted = archive_size - size
                    require(
                        records * 46 <= omitted <= records * 65
                        and source == archive_offset + (omitted if prefix else 0),
                        "FFN gather must omit exactly one edge of the published range",
                    )
                    details.update(local_ffn_rows=[first, last], local_ffn_bytes=omitted)
                    self.sync["local_ffn_edge_bytes"] += omitted
                    if split is not None:
                        details["ffn_collector_first_row"] = split
            require(bounds is not None and bounds[0] <= begin <= end <= bounds[1], f"Invalid {group} at layer {layer}")
        else:
            deadline = paths.pop(route, None)
            require(deadline is not None and end <= deadline, f"Invalid or late {group} at layer {layer}")

    def ffn_upload_slots(self, layer, first, stop):
        if self.ffn_coalesced:
            return tuple(logical for logical, _ in ffn_packet_spans(self.gate[layer], first, stop))
        return range(first, stop)

    def ffn_logical_source(self, core, destination_offset):
        if not self.gate:
            return core
        width = self.deployed_cores // self.pes
        slot = (destination_offset - self.scratch["ffn_archive"]["offset"]) // self.ffn_source_slot_bytes
        require(0 <= slot < width, "FFN transfer misses its collector slot")
        return core // width * width + slot

    def gate_transfer(self, group, route, beg, end):
        layer, core, pe, src, so, dst, do, n = route
        if self.gate and group == "Attention archive read":
            span = gate_input_span(self.gate[layer][core], self.gate_cut, pe)
            if span and span[1] - span[0] < self.scratch["after_attention"]["bytes"] // (2 * self.pes):
                group = "Attention residual slice"
        if group == "Gate/up BF16 carry":
            return group, self.gate_carry_transfer(layer, core, pe, src, so, dst, do, n, beg, end)
        if group == "Attention residual read for Down":
            key = layer, src, core, pe, so, do, n
            acquired = self.down_residual_acquires.pop(key, None)
            require(acquired is not None and acquired <= beg, "Invalid or duplicate Down residual copy")
        return group, {}

    def ffn_upload_size(self, layer, core, destination, size, shards, totals, details):
        logical = self.ffn_logical_source(core, destination)
        count = 2 if self.ffn_coalesced and self.gate[layer][logical] else 1
        low, high = shards[layer, logical][0], shards[layer, logical + count - 1][1]
        first, stop = low, high
        if self.manifest.get("ffn_collector_trim"):
            cuts = self.manifest["down_column_cuts"][layer]
            first, stop = collector_ffn_rows(layer, cuts, self.gate[layer], logical, count)
            if (first, stop) != (low, high):
                details["collector_rows"] = [first, stop]
        records = (stop - first) // 32
        payload = size - self.ffn_source_header_bytes - (count - 1) * 6
        require(records * 46 <= payload <= records * 65, "Invalid FFN source size")
        lane = core // (self.deployed_cores // self.pes)
        totals[layer, lane] += payload
        if self.ffn_coalesced:
            details.update(logical_shards=count, activation_rows=[low, high])

    def embedding_cuts(self):
        width = self.scratch["hidden"]["bytes"] // 2
        lanes = tuple(range(0, width + 1, width // self.pes))
        cuts = self.manifest.get("embedding_record_cuts")
        if cuts:
            require(cuts == sorted(set(lanes) | set(self.qkv_cuts)), "Unexpected embedding column cuts")
        return cuts or lanes

    def embedding_paths(self):
        if not self.manifest.get("packed_embedding"):
            return set()
        layer = self.manifest["layers"][0]
        (source,) = self.execution_cores[layer, "EMBED"]
        base = self.scratch["hidden_archive"]["offset"]
        stride = self.scratch["hidden"]["bytes"] + 4 + 2 * (len(self.embedding_cuts()) - 1)
        return {
            (layer, source, target % self.pes, source, base + (1 + target % self.pes) * stride, target, base)
            for target in self.execution_cores[layer, "QKV"] - {source}
        }

    def check_embedding_copy(self, paths, route, size, details):
        layer, _, _, _, _, target, _ = route
        width = self.scratch["hidden"]["bytes"] // 2
        lane_width = width // self.pes
        cuts = self.embedding_cuts()
        partitioned = self.manifest.get("embedding_qkv_columns", False)
        rank = self.qkv_rank(layer, target)
        low, high = qkv_columns(rank, self.qkv_cuts) if partitioned else (0, width)
        ranks = self.output_layer_ranks(layer)
        records = [
            (first, stop)
            for first, stop in pairwise(cuts)
            if (low < stop and first < high) or output_rank(self.pes - 1, first // lane_width, self.pes, ranks) == rank
        ]
        raw = sum(2 * (stop - first) for first, stop in records)
        header = 4 + 2 * (len(cuts) - 1)
        minimum = header + sum(2 + (stop - first) * 11 // 8 for first, stop in records)
        require(route in paths and minimum <= size <= raw + header, "Invalid packed embedding copy")
        paths.remove(route)
        if self.manifest.get("embedding_record_cuts"):
            details.update(encoding="BF16 column packets", raw_bytes=raw, embedding_columns=records)
        else:
            details.update(encoding="BF16 lane packets", raw_bytes=raw)
            if partitioned:
                details["embedding_lanes"] = [first // lane_width for first, _ in records]

    def transfers(self):
        mode = self.manifest["mode"]
        attention_rows = self.manifest.get("attention_output") == "row_sharded"
        ffn_rows = self.manifest.get("ffn_output") == "row_sharded"
        ffn_paths = self.ffn_paths() if ffn_rows else {}
        attention_archive = self.scratch.get("attention_archive")
        if attention_archive:
            paths = self.lane_archive_paths if self.lane_residual else self.attention_archive_paths
            ffn_paths.update(paths(attention_archive))
        ffn_shards = self.ffn_weight_shards()[0] if self.ffn_stream else {}
        ffn_uploads = Counter()
        qkv_transfers = self.head_owned_transfers() if self.head_owned_qkv else {}
        context_paths = self.context_transfer_paths() if self.paired_context or self.output_cuts else {}
        embedding_paths = self.embedding_paths()
        self.pending_kv_pages = self.kv_page_paths()
        for beg, end, layer, stage, core, pe, src, so, dst, do, n in events(self.run, "transfer"):
            task, name = self.window(beg, end, layer, stage, core, pe)
            require(n > 0 and src != dst and core in (src, dst), "Transfer endpoints or issuer")
            for cid, offset in ((src, so), (dst, do)):
                require(
                    cid in self.cap and (offset == PRIVATE and cid == core or 0 <= offset <= self.cap[cid] - n),
                    "Transfer crosses an application window",
                )
            group = self.transfer_category(name, src, dst, core, so, do, n)
            group, details = self.gate_transfer(group, (layer, core, pe, src, so, dst, do, n), beg, end)
            if group == "Embedding broadcast" and self.manifest.get("packed_embedding"):
                self.check_embedding_copy(embedding_paths, (layer, core, pe, src, so, dst, do), n, details)
            self.check_attention_transfer(
                qkv_transfers, context_paths, (layer, group, core, pe, src, so, dst, do, n), beg, end, details
            )
            self.check_archive_transfer_time(group, name, layer, core, pe, src, beg, end)
            if self.resident_tail and group == "Candidate gather":
                self.check_candidate_transfer(src, so, do, n, beg, end)
            if mode == "compact" and group in ("O reduction", "Down reduction"):
                self.check_mailbox(layer, name, core, pe, dst, do, n, beg, end)
            if group in (
                "FFN activation shard",
                "FFN input gather",
                "Down BF16 carry",
                "FFN output shard",
                "Hidden archive read",
                "Attention archive shard",
                "Attention archive read",
                "Attention residual slice",
            ):
                observed_size = n
                if self.ffn_stream and group == "FFN activation shard":
                    self.ffn_upload_size(layer, core, do, n, ffn_shards, ffn_uploads, details)
                    observed_size = None
                self.check_ffn_transfer(
                    ffn_paths, (layer, group, src, dst, pe, so, do, observed_size), beg, end, details
                )
            if group == "Attention output shard":
                layout = self.scratch["after_attention"]
                sink = "DISTRIBUTE_O" if (layer, "DISTRIBUTE_O") in self.execution_cores else "REDUCE_O"
                require(
                    layout["offset"] <= do <= layout["offset"] + layout["bytes"] - n,
                    "Output shard misses the residual allocation",
                )
                require(self.execution_cores[layer, sink] == {dst}, "Output shard missed the assembly core")
                require(
                    end <= self.root_bounds[layer, sink, dst, pe][0],
                    "Residual distribution started before the output shard arrived",
                )
            operation = "read" if core == dst else "write"
            access = ("global " if -1 in (src, dst) else "remote ") + operation
            totals = self.stats[layer, group, access]
            totals["bytes"] += n
            totals["count"] += 1
            self.links[group, src, dst] += n
            args = {
                "category": group,
                "operation": access,
                "layer": layer,
                "stage": name,
                "task_id": task,
                "source": owner(src),
                "destination": owner(dst),
                "core_id": core,
                "pe_id": pe,
                "payload_bytes": n,
                "source_offset": None if so == PRIVATE else so,
                "destination_offset": None if do == PRIVATE else do,
                "destination_space": "PE temporary" if do == PRIVATE else owner(dst),
                **details,
            }
            if layer == 0 and n > self.samples.get(group, {}).get("payload_bytes", 0):
                self.samples[group] = {**args, "start_ns": beg, "end_ns": end}
            self.add(
                beg,
                core,
                pe,
                f"{group} · {owner(src)} → {owner(dst)} · {n:,} B",
                "qwen.transfer",
                args,
                "X",
                dur=(end - beg) / 1000,
            )

        require(not embedding_paths, "Missing packed embedding destinations")
        require(not self.pending_kv_pages, "Missing attention KV read")
        for key, lifetimes in self.mailboxes.items():
            previous_end = 0
            for begin, consumer_end, layer, stage, core in sorted(lifetimes):
                require(
                    previous_end <= begin,
                    f"Inbox slot {key} overwritten before consumption in L{layer} {stage} Core {core}",
                )
                previous_end = consumer_end
        if mode == "compact":
            expected = 28 * (2 - attention_rows - ffn_rows)
            require(len(self.mailbox_writes) == expected, "Missing projection inbox pushes in a decoder layer")
        require(not qkv_transfers, "Missing prepared query or KV append")
        require(not context_paths, "Missing packed context transfer")
        require(not ffn_paths, "Missing completed projection shard transfers")
        require(not self.column_paths and not self.ffn_edge_paths, "Missing Down column transfers")
        require(
            not self.gate_carries and not self.down_residual_acquires, "Missing Gate/up carry or Down residual copy"
        )
        for (layer, lane), (compactor, size) in self.ffn_stream_sizes.items():
            width = self.deployed_cores // self.pes
            logical = range(lane * width, (lane + 1) * width) if self.gate else (compactor,)
            records = sum(
                (ffn_shards[layer, c][1] - ffn_shards[layer, c][0]) // 32
                for c in logical
                if self.ffn_publisher(layer, c)[0] == compactor or not self.gate
            )
            local_size = size - ffn_uploads[layer, lane]
            require(records * 46 <= local_size <= records * 65, "Packed FFN range does not match source transfers")
        require(not self.candidate_sources, "Missing final candidate transfers")

    def residual_lane_word(self, rows, writers, readers, reset, key, extra_readers=()):
        if not self.packed_residual:
            return self.counted_word(rows, writers, readers, reset)
        kind, layer, lane = key
        if kind == "attention":
            owner = self.attention_owner(layer, lane)
        else:
            owner = self.manifest["hidden_archive_cores"][layer][lane]
        count = len(writers)
        last_writer = self.manifest.get("residual_last_writer", False)
        source = residual_source_row(rows, count, owner, lane, last_writer)
        publisher = source[2:4]
        producer_reads = set() if last_writer else {publisher}
        shards, _, _ = self.counted_word([row for row in rows if row[6] <= count], writers, producer_reads, reset)
        stores = [row for row in rows if row[5] and row[6] > count]
        require(len(stores) == 1 and stores[0][2:4] == publisher, "Missing packed residual producer")
        begin, _, _, _, task, _, size = stores[0]
        lane_count = self.scratch["hidden"]["bytes"] // (2 * self.pes)
        header_bytes = 0 if self.has_shared_rms(kind) else 4
        if self.qkv_cuts and kind == "hidden" and layer != self.manifest["layers"][-1]:
            parts = packed_columns(self.qkv_cuts, lane * lane_count, (lane + 1) * lane_count, size)
            require(parts, "Invalid packed residual slices")
            payload_bytes = sum(part[3] for part in parts)
        elif self.gate and kind == "attention":
            cuts = (0, self.gate_cut, lane_count * self.pes)
            parts = packed_columns(cuts, lane * lane_count, (lane + 1) * lane_count, size)
            require(parts, "Invalid attention residual slices")
            payload_bytes = sum(part[3] for part in parts)
        else:
            require(
                2 + header_bytes + lane_count * 11 // 8 <= size <= 1 + header_bytes + 2 * lane_count,
                "Invalid packed residual",
            )
            payload_bytes = size
        require(source[1] <= begin, "Residual packed before its source rows")
        clear = next(row[0] for row in rows if row[5] and not row[6])
        loads = [row for row in rows if not row[5] and row[6] > count]
        require(
            Counter(row[2:4] for row in loads) == Counter(readers) + Counter(extra_readers)
            and all(row[6] == size and begin <= row[1] <= clear for row in loads),
            "Invalid packed residual consumers",
        )
        self.residual_packets[key] = size
        self.add(
            source[1],
            *publisher,
            f"Pack {kind} residual",
            "qwen.stage",
            {"task_id": task, "layer": layer, "lane": lane, "payload_bytes": payload_bytes},
            "X",
            dur=(begin - source[1]) / 1000,
        )
        return shards, loads, begin

    def attention_sync(self, words, lane_events, norm_publications):
        if self.shared_attention_rms:
            self.residual_rms_sync(words, "attention")
        self.lane_sync(lane_events, norm_publications)
        self.gate_up_sync(norm_publications)

    def gate_up_sync(self, norm_publications):
        for (layer, core, pe), (begin, end) in self.gate_up_early.items():
            start, stop, task, _ = self.windows[layer, 3, core, pe]
            normalized = norm_publications[layer, core, pe][1]
            all_ready = max(norm_publications[layer, core, lane][0] for lane in range(self.pes))
            require(
                start <= normalized <= begin <= end <= stop, "Early Gate/up is outside its normalized lane lifetime"
            )
            first = pe * 2 * GATE_UP_ROUND_STEP
            last = min(self.scratch["hidden"]["bytes"] // 2, first + GATE_UP_ROUND_STEP)
            overlap = max(0, min(end, all_ready) - begin)
            self.sync["gate_up_early_intervals"] += 1
            self.sync["gate_up_before_local_norm_ns"] += overlap
            self.sync["gate_up_intervals_before_local_norm"] += overlap > 0
            self.add(
                begin,
                core,
                pe,
                "Early Gate/up K block",
                "qwen.stage",
                {"layer": layer, "task_id": task, "input_columns": [first, last], "before_local_norm_ns": overlap},
                "X",
                dur=(end - begin) / 1000,
            )

    def gate_column_sync(self, words, signals, role_count):
        self.down_prefix_acquires = {}
        for layer, partners in enumerate(self.gate):
            for core, partner in enumerate(partners):
                if not partner:
                    continue
                rows = words.pop((layer, GATE_PART_DONE, core, 0), [])
                [last] = [row for row in rows if row[5] and row[6] == self.pes]
                self.counted_word(rows, {(core, pe) for pe in range(self.pes)}, set(), (core, last[3]))
                self.gate_finishers[layer, core] = last
                self.record_gate_compute(words, layer, core, partner)
            for group in range(self.pes):
                for core in self.down_group_cores(layer, group):
                    if not down_local_prefix(self.manifest, layer, group, core):
                        continue
                    if partners[core]:
                        last = self.gate_finishers[layer, core]
                        complete, exporter = last[1], last[3]
                    else:
                        exporter = (core + layer) % self.pes
                        offset = ((layer * role_count + FFN_SHARD_READY) * self.deployed_cores + core) * self.pes * 4
                        shard_acquires = [
                            row[1]
                            for member in range(self.pes)
                            for row in signals.get((layer, offset + member * 4, 1), ())
                            if row[2:4] == (core, exporter) and row[4] == "acquire"
                        ]
                        require(len(shard_acquires) == self.pes, "Local Down rows lack acquired FFN shards")
                        complete = max(shard_acquires)
                    writes, loads, _ = self.counted_word(
                        words.pop((layer, GATE_PART_DONE, core, DOWN_LOCAL_READY_SLOT)),
                        {(core, exporter)},
                        {(core, pe) for pe in range(self.pes)},
                        (core, 0),
                    )
                    require(complete <= writes[0][0], "Local Down rows published before Gate/up completes")
                    for _, end, _, pe, *_ in loads:
                        self.down_prefix_acquires[layer, core, pe] = end
            for core, partner in enumerate(partners):
                if partner < 0:
                    self.record_gate_carry(words, layer, -partner - 1, core)
        require(not self.gate_chunks and not words, "Unexpected Gate/up record")

    def record_gate_compute(self, words, layer, core, partner):
        release = None
        if partner < 0:
            [publication] = [row for row in words[layer, GATE_CARRY_READY, core, 0] if row[5] and row[6]]
            release = publication[0]
        inputs = defaultdict(dict)
        for lane in range(self.pes):
            records = words.pop((layer, FFN_NORM_READY, core, lane), [])
            if not gate_input_span(partner, self.gate_cut, lane):
                require(not records, "Unused Gate/up input word")
                continue
            _, loads, _ = self.counted_word(
                records, {(core, lane)}, {(core, pe) for pe in range(self.pes)}, (core, lane)
            )
            for start, end, _, pe, task, _, _ in loads:
                inputs[pe][lane] = end
                self.add(
                    start,
                    core,
                    pe,
                    "Wait for local Gate/up input",
                    "qwen.wait",
                    {"layer": layer, "task_id": task, "source_pe": lane},
                    "X",
                    dur=(end - start) / 1000,
                )

        for pe in range(self.pes):
            key = layer, core, pe
            start, stop, task, _ = self.windows[layer, 3, core, pe]
            fold, folded = self.gate_folds[key]
            batches = sorted(self.gate_chunks.pop(key, []))
            chunks = [(begin, end) for begin, end, _ in batches]
            observed = inputs[pe]
            require(
                chunks
                and start <= min(observed.values()) <= chunks[0][0]
                and max(observed.values()) <= chunks[-1][0]
                and chunks[-1][1] <= fold <= folded <= stop
                and all(a <= b for a, b in chunks)
                and all(b <= a for (_, b), (a, _) in zip(chunks, chunks[1:])),
                "Gate/up compute outside its input or PE lifetime",
            )
            other = abs(partner) - 1
            last = self.gate_finishers[layer, core]
            # The final increment's measured end follows its atomic update.
            require(folded <= last[1], "Gate/up completion before local fold")
            args = {
                "layer": layer,
                "task_id": task,
                "paired_core": other,
                "input_columns": list(gate_columns(partner, self.gate_cut)),
            }
            self.record_gate_batches(key, batches, observed, args)
            name = "Fold Gate/up BF16 carry" if partner < 0 else "Prepare Gate/up BF16 carry"
            self.add(fold, core, pe, name, "qwen.stage", args, "X", dur=(folded - fold) / 1000)
            self.sync["gate_up_column_compute_pe_ns"] += elapsed(chunks)
            if release is not None:
                overlap = sum(max(0, min(end, release) - begin) for begin, end in chunks)
                self.sync["gate_up_compute_before_carry_pe_ns"] += overlap
                self.sync["gate_up_pe_calls_before_carry"] += overlap > 0

    def record_gate_batches(self, actor, batches, observed, args):
        layer, core, pe = actor
        first, stop = args["input_columns"]
        blocks = [(begin, min(begin + GATE_UP_ROUND_STEP, stop)) for begin in range(first, stop, GATE_UP_ROUND_STEP)]
        expected = (1 << len(blocks)) - 1
        lane_rows = self.scratch["hidden"]["bytes"] // (2 * self.pes)
        seen = 0
        for begin, end, mask in batches:
            details = args
            if mask:
                require((mask & ~expected) == 0 and (mask & seen) == 0, "Unexpected or repeated Gate/up K block")
                selected = [(a, b) for block, (a, b) in enumerate(blocks) if mask & (1 << block)]
                for a, b in selected:
                    lanes = range(a // lane_rows, (b - 1) // lane_rows + 1)
                    require(all(observed[lane] <= begin for lane in lanes), "Gate/up K block precedes its input")
                seen |= mask
                details = {**args, "k_blocks": selected}
            self.add(begin, core, pe, "Gate/up K blocks", "qwen.stage", details, "X", dur=(end - begin) / 1000)
        if self.manifest.get("gate_chunk_trace"):
            require(seen == expected, "Missing Gate/up K blocks")

    def record_gate_carry(self, words, layer, source, core):
        sender = self.gate_finishers[layer, source]
        receiver = self.gate_finishers[layer, core]
        rows = words.pop((layer, GATE_CARRY_READY, core, 0), [])
        [word] = [row[6] for row in rows if row[5] and row[6]]
        [release], loads, _ = self.counted_word(
            rows,
            {(source, sender[3])},
            {(core, pe) for pe in range(self.pes)},
            (core, receiver[3]),
            published_value=word,
        )
        require(sender[1] <= release[0], "Gate/up carry precedes source completion")
        count = gate_carry_rows(layer, source, core)
        fragments = gate_carry_fragments(word, count, self.packed_gate_carry)
        require(fragments, "Invalid Gate/up BF16 fragment lengths")
        size = sum(fragments)
        offset = self.scratch[self.gate_carry_buffer]["offset"]
        self.gate_carries[layer, source, sender[3], core, offset, size] = (
            sender[1],
            release[0],
            loads,
            fragments,
            gate_carry_raw_sizes(count),
        )
        for start, end, _, pe, task, _, _ in loads:
            require(end <= self.gate_folds[layer, core, pe][0], "Gate/up fold precedes carry acquire")
            self.add(
                start,
                core,
                pe,
                "Wait for Gate/up BF16 carry",
                "qwen.wait",
                {"layer": layer, "task_id": task, "source_core": source, "payload_bytes": size},
                "X",
                dur=(end - start) / 1000,
            )
            self.sync["gate_up_carry_wait_pe_ns"] += end - start

    def gate_carry_transfer(self, layer, core, pe, source, source_offset, target, target_offset, size, begin, end):
        evidence = self.gate_carries.pop((layer, source, pe, target, target_offset, size), None)
        require(
            evidence
            and core == source
            and source_offset == target_offset
            and evidence[0] <= begin <= end <= evidence[1],
            "Invalid or duplicate Gate/up BF16 carry",
        )
        for read in evidence[2]:
            stop, receiver, receiver_pe = read[1:4]
            fold = self.gate_folds[layer, receiver, receiver_pe][0]
            require(end <= stop <= fold, "Gate/up PE consumed an incomplete transfer")
            self.edge(
                (end, source, pe, {"layer": layer, "payload_bytes": size}),
                (fold, receiver, receiver_pe, {"layer": layer, "payload_bytes": size}),
                "Gate/up BF16 carry",
            )
        return {
            "fragment_bytes": list(evidence[3]),
            "encoding": "Packed BF16" if evidence[3] != evidence[4] else "BF16",
        }

    def lane_sync(self, lane_events, norm_publications):
        completions = defaultdict(list)
        wait_ns = 0
        for layer in self.manifest["layers"]:
            root = (4 * layer + layer % 4) % self.deployed_cores
            qkv = len(self.execution_cores[layer, "QKV"])
            for lane in range(self.pes):
                rows = lane_events.pop((layer, lane), [])
                first_rank = lane * (qkv // self.pes)
                writers = {
                    ((root + rank) % self.deployed_cores, pe)
                    for rank in range(first_rank, first_rank + qkv // self.pes, 2)
                    for pe in range(self.pes)
                }
                if self.output_cuts:
                    writers = {(self.attention_owner(layer, lane), pe) for pe in range(self.pes)}
                elif self.coalesced_output:
                    writers = {(core, self.packet_uploads[layer, core][0]) for core, _ in writers}
                consumers = {
                    (core, lane)
                    for core in range(self.deployed_cores)
                    if not self.gate or gate_input_span(self.gate[layer][core], self.gate_cut, lane)
                }
                refetches = {}
                if self.gate:
                    owner = self.down_group_cores(layer, self.pes - 1)[lane]
                    refetches = down_residual_refetches(owner, self.gate[layer], self.gate_cut, lane)
                reset = root if self.column_groups else (root + 1) % self.deployed_cores
                writes, reads, latest_begin = self.residual_lane_word(
                    rows, writers, consumers, (reset, lane), ("attention", layer, lane), refetches.keys()
                )
                completions[layer].append(latest_begin)
                for start, _, core, pe, _, _, _ in writes:
                    self.attention_publications[layer, core, pe] = start
                for start, end, core, pe, task, _, value in sorted(reads):
                    if (core, pe) not in consumers:
                        first, stop = refetches[core, pe]
                        source = self.attention_owner(layer, lane)
                        so = self.scratch["attention_fallback"]["offset"] + first * 2
                        do = self.scratch["after_attention"]["offset"] + first * 2
                        require(end > self.gate_folds[layer, core, pe][1], "Down residual read precedes Gate/up")
                        if source != core:
                            self.down_residual_acquires[layer, source, core, pe, so, do, (stop - first) * 2] = end
                        self.add(
                            start,
                            core,
                            pe,
                            "Wait for Down residual",
                            "qwen.wait",
                            {"layer": layer, "task_id": task, "lane": lane},
                            "X",
                            dur=(end - start) / 1000,
                        )
                        continue
                    consumers.remove((core, pe))
                    self.attention_acquires[layer, core, pe] = end
                    wait_ns += end - start
                    self.add(
                        start,
                        core,
                        pe,
                        "Wait for attention lane",
                        "qwen.wait",
                        {
                            "layer": layer,
                            "task_id": task,
                            "lane": lane,
                            ("payload_bytes" if self.packed_residual else "observed_shards"): (
                                self.residual_packet_payload("attention", layer, lane, core)[2] if self.gate else value
                            ),
                        },
                        "X",
                        dur=(end - start) / 1000,
                    )
        require(not lane_events, "Unexpected attention lane")
        early = Counter()
        for (layer, core, pe), (publish_begin, publish_end, task) in norm_publications.items():
            acquired = self.attention_acquires[layer, core, pe]
            self.residual_input_compute(
                (layer, core, pe),
                layer,
                acquired,
                (publish_begin, publish_end, task),
                "FFN",
                "Load FFN residual and RMS partial" if self.packed_residual else "FFN input and RMS partial",
                "attention",
            )
            if publish_end < max(completions[layer]):
                early[layer] += 1
        require(norm_publications.keys() == self.attention_acquires.keys(), "Missing fused RMS publication")
        self.sync.update(
            attention_wait_pe_ns=wait_ns,
            early_rms_partial_count=sum(early.values()),
            early_rms_layers=len(early),
        )

    def packed_ffn_sync(self, rows, layer, lane, collector_ready, reset, consumers, producers, shards):
        _, acquired, collector, _, _, _, _ = collector_ready
        publishes = [r for r in rows if r[5] and r[6]]
        reads = [r for r in rows if not r[5]]
        require(len(publishes) == 1 and publishes[0][2:4] == (collector, lane), "Invalid packed FFN publisher")
        start, _, _, _, task, _, size = publishes[0]
        records = sum((shards[layer, c][1] - shards[layer, c][0]) // 32 for c in producers)
        require(acquired <= start and records * 46 <= size <= records * 65, "Invalid packed FFN range")
        require(
            len(reads) == len(consumers) and {(r[2], r[3]) for r in reads} == {(c, lane) for c in consumers},
            "Invalid packed FFN consumers",
        )
        self.ffn_stream_sizes[layer, lane] = collector, size
        self.add(
            acquired,
            collector,
            lane,
            "Pack FFN input",
            "qwen.stage",
            {"layer": layer, "task_id": task, "lane": lane, "payload_bytes": size},
            "X",
            dur=(start - acquired) / 1000,
        )
        for begin, end, core, pe, task, _, value in reads:
            require(
                begin <= end <= reset[0] and start <= end and value == size,
                "Invalid packed FFN lifetime",
            )
            self.ffn_acquires[layer, core, pe] = end
            self.add(
                begin,
                core,
                pe,
                "Wait for packed FFN input",
                "qwen.wait",
                {"layer": layer, "task_id": task, "lane": lane, "payload_bytes": size},
                "X",
                dur=(end - begin) / 1000,
            )

    def record_ffn_publications(self, layer, producers, writes):
        if self.gate:
            publications = defaultdict(list)
            for begin, _, core, pe, _, _, _ in sorted(writes):
                publications[core, pe].append(begin)
            for logical in producers:
                actor = self.ffn_publisher(layer, logical)
                dates = publications[actor]
                self.ffn_slot_publications[layer, logical] = dates.pop(0)
        else:
            for begin, _, core, pe, _, _, _ in writes:
                self.ffn_publications[layer, core, pe] = begin

    def collector_sync(self, collector_events, input_publications, packed_events):
        if not self.down_fused:
            return
        width = self.deployed_cores // self.pes
        layers = self.manifest["layers"]
        shards, down_rows = self.ffn_weight_shards()
        last_publish = {}
        early = set()
        for layer in layers:
            down_cores = {core for layer_id, core in down_rows if layer_id == layer}
            reset_layer = min(layer + 1, layers[-1])
            reset_core = (4 * reset_layer + reset_layer % 4) % self.deployed_cores
            for lane in range(self.pes):
                rows = collector_events.pop((layer, lane), [])
                writes = [row for row in rows if row[5] and row[6]]
                clears = [row for row in rows if row[5] and not row[6]]
                reads = [row for row in rows if not row[5]]
                producers = self.ffn_upload_slots(layer, lane * width, (lane + 1) * width)
                packets = len(producers)
                require(
                    len(writes) == packets
                    and Counter((row[2], row[3]) for row in writes)
                    == Counter(self.ffn_publisher(layer, core) for core in producers)
                    and {row[6] for row in writes} == set(range(1, packets + 1)),
                    "Invalid FFN collector publishers",
                )
                consumers = {self.ffn_collector(layer, lane, down_cores)} if self.ffn_stream else down_cores
                require(
                    len(reads) == len(consumers) and {row[2] for row in reads} == consumers,
                    "Invalid FFN collector consumers",
                )
                require(len(clears) == 1 and clears[0][2:4] == (reset_core, lane), "Invalid FFN collector reset")
                completion = max(row[0] for row in writes)
                last_publish[layer] = max(last_publish.get(layer, 0), completion)
                self.record_ffn_publications(layer, producers, writes)
                for begin, end, core, pe, task, _, value in reads:
                    require(
                        pe == lane and value == packets and completion <= end <= clears[0][0], "FFN collector lifetime"
                    )
                    if not self.ffn_stream:
                        self.ffn_acquires[layer, core, pe] = end
                    if self.column_groups:
                        self.ffn_collector_acquires[layer, lane] = end
                    self.add(
                        begin,
                        core,
                        pe,
                        "Wait for FFN collector",
                        "qwen.wait",
                        {
                            "layer": layer,
                            "task_id": task,
                            "lane": lane,
                            ("observed_packets" if self.ffn_coalesced else "observed_shards"): value,
                        },
                        "X",
                        dur=(end - begin) / 1000,
                    )
                if self.ffn_stream and not self.column_groups:
                    self.packed_ffn_sync(
                        packed_events.pop((layer, lane), []),
                        layer,
                        lane,
                        reads[0],
                        clears[0],
                        down_cores,
                        producers,
                        shards,
                    )
        require(not packed_events, "Unexpected packed FFN archive")
        if self.column_groups:
            require(not collector_events, "Unexpected FFN collector")
            return
        require(not collector_events and self.ffn_acquires.keys() == input_publications.keys(), "Missing down input")
        for (layer, core, pe), (begin, end, task) in input_publications.items():
            acquired = self.ffn_acquires[layer, core, pe]
            require(acquired <= begin, "Down input published before acquiring its collector")
            self.add(
                acquired,
                core,
                pe,
                "Down input gather and decode",
                "qwen.stage",
                {"layer": layer, "task_id": task, "lane": pe},
                "X",
                dur=(begin - acquired) / 1000,
            )
            if end < last_publish[layer]:
                self.sync["early_down_inputs"] += 1
                early.add(layer)
        self.sync["layers_with_early_down_input"] = len(early)
        if self.manifest.get("down_local_chunks", False):
            self.down_local_compute(input_publications)

    def down_local_compute(self, input_publications):
        require(self.down_local_chunks.keys() == input_publications.keys(), "Missing Down local GEMV interval")
        last_input = defaultdict(int)
        for (layer, core, _), (begin, _, _) in input_publications.items():
            last_input[layer, core] = max(last_input[layer, core], begin)
        for (layer, core, pe), (begin, end) in self.down_local_chunks.items():
            _, published, task = input_publications[layer, core, pe]
            start, stop, _, _ = self.windows[layer, 3, core, pe]
            require(start <= published <= begin <= end <= stop, "Down local GEMV outside its input lifetime")
            overlap = max(0, min(end, last_input[layer, core]) - begin)
            self.sync["down_local_compute_before_all_inputs_pe_ns"] += overlap
            self.sync["down_local_compute_before_all_inputs"] += bool(overlap)
            self.add(
                begin,
                core,
                pe,
                "Down GEMV from local input lane",
                "qwen.stage",
                {"layer": layer, "task_id": task, "lane": pe, "before_last_input_ns": overlap},
                "X",
                dur=(end - begin) / 1000,
            )

    def down_group_cores(self, layer, group):
        groups = self.manifest.get("down_group_cores")
        if groups:
            return tuple(groups[layer][group])
        owners = self.manifest.get("hidden_archive_cores", ()) if self.column_groups else ()
        return down_group_cores(layer, group, owners[layer] if owners else (), resident_placement=False)

    def ffn_column_ranges(self, words, layer, shards):
        cuts = self.manifest["down_column_cuts"][layer]
        archive = self.scratch["ffn_archive"]
        panel = self.scratch["panel"]
        width = self.deployed_cores // self.pes
        owners = {core for group in range(self.pes) for core in self.down_group_cores(layer, group)}
        rotations = self.manifest.get("ffn_first_shards", ())
        bounds = ffn_row_bounds(layer)
        for lane in range(self.pes):
            rotation = rotations[layer][lane] if rotations else 0
            split = bounds[lane * width + rotation] if rotation else None
            collector = self.ffn_collector(layer, lane, owners)
            low, high = shards[layer, lane * width][0], shards[layer, (lane + 1) * width - 1][1]
            for group in range(self.pes):
                first, stop = max(low, cuts[group]), min(high, cuts[group + 1])
                if first >= stop:
                    continue
                records = (stop + 31) // 32 - first // 32
                rows = words.pop((layer, 21, collector, group), [])
                stores = [r for r in rows if r[5] and r[6]]
                clears = [r for r in rows if r[5] and not r[6]]
                require(len(stores) == len(clears) == 1, "FFN column range publication or reset")
                start, _, _, _, _, _, raw = stores[0]
                packet = (
                    direct_ffn_packet(layer, cuts, self.gate[layer], lane, group)
                    if self.manifest.get("direct_ffn_spill")
                    else None
                )
                publisher = (collector, lane)
                source = collector
                if packet is not None:
                    publisher = self.ffn_publisher(layer, packet)
                    decoded = decode_ffn_spill(raw)
                    if decoded is None:
                        raise ValueError("Missing FFN producer slice")
                    source, offset, size = decoded
                    require(
                        source == publisher[0]
                        and offset + size <= FFN_SPILL_BYTES
                        and start <= self.ffn_slot_publications[layer, packet],
                        "Invalid FFN producer slice",
                    )
                    self.sync["direct_ffn_ranges"] += 1
                    src = self.scratch["ffn_spill"]["offset"] + layer * FFN_SPILL_BYTES + offset
                else:
                    offset, size = divmod(raw, 1 << 12)
                    require(
                        self.ffn_collector_acquires[layer, lane] <= start and offset + size <= (high - low) // 32 * 65,
                        "Invalid packed FFN column range",
                    )
                    src = archive["offset"] + width * self.ffn_source_slot_bytes + offset
                require(
                    stores[0][2:4] == publisher
                    and clears[0][2:4] == (collector, lane)
                    and start <= clears[0][0]
                    and records * 46 <= size <= records * 65,
                    "Invalid FFN column range",
                )
                receives = [r for r in rows if not r[5]]
                cores = self.down_group_cores(layer, group)
                require(
                    len(receives) == len(cores) and {r[2:4] for r in receives} == {(c, lane) for c in cores},
                    "Missing FFN column consumer",
                )
                for begin, acquired, core, pe, task, _, observed in receives:
                    require(start <= acquired <= clears[0][0] and observed == raw, "FFN column range lifetime")
                    self.ffn_acquires[layer, core, pe] = acquired
                    self.ffn_range_publications[layer, core, pe] = start
                    if core != source:
                        dst = panel["offset"] + lane * (panel["bytes"] // self.pes)
                        edge = (
                            local_ffn_edge(
                                layer, self.gate[layer], lane, core, first // 32 * 32, (stop + 31) // 32 * 32, split
                            )
                            if self.manifest.get("ffn_local_edges") and packet is None
                            else None
                        )
                        lifetime = acquired, clears[0][0]
                        if edge is None:
                            self.column_paths[layer, "FFN input gather", source, core, pe, src, dst, size] = lifetime
                        else:
                            self.ffn_edge_paths[layer, source, core, pe, dst] = lifetime, src, size, edge, split
                    elif packet is not None:
                        self.sync["direct_ffn_local_reads"] += 1
                    self.add(
                        begin,
                        core,
                        pe,
                        "Wait for FFN producer slice" if packet is not None else "Wait for FFN column range",
                        "qwen.wait",
                        {
                            "layer": layer,
                            "task_id": task,
                            "column_group": group,
                            "collector_band": lane,
                            "payload_bytes": size,
                            "source_core": source,
                        },
                        "X",
                        dur=(acquired - begin) / 1000,
                    )

    def down_input_sync(self, words, layer, core):
        acquired = defaultdict(dict)
        published = {}
        for pe in range(self.pes):
            if self.chunk_schedule and (layer, core, pe) not in self.ffn_acquires:
                continue
            rows = words.pop((layer, 12, core, pe), [])
            writes, loads, _ = self.counted_word(rows, {(core, pe)}, {(core, p) for p in range(self.pes)}, (core, pe))
            published[pe] = writes[0][0]
            self.sync["down_input_acquires"] += len(loads)
            self.sync["down_input_wait_pe_ns"] += sum(row[1] - row[0] for row in loads)
            if (layer, core, pe) in self.ffn_acquires:
                require(self.ffn_acquires[layer, core, pe] <= writes[0][0], "Down input published before range")
            for row in loads:
                acquired[row[3]][pe] = row[1]
        return acquired, max(published.values())

    def down_compute_spans(self, layer, core, pe, acquired, dependencies):
        if not self.chunk_schedule:
            begin, end = self.down_local_chunks.pop((layer, core, pe))
            require(max(acquired.values()) <= begin, "Down GEMV precedes its inputs")
            return [(begin, end, [])]
        batches = self.down_chunk_batches.pop((layer, core, pe), [])
        full_mask = (1 << len(dependencies)) - 1
        completed = 0
        spans = []
        for begin, end, mask in sorted(batches):
            require(0 < mask <= full_mask and not (mask & completed), "Invalid or duplicated Down chunk")
            chunks = [i for i in range(len(dependencies)) if mask & (1 << i)]
            needed = {lane for i in chunks for lane in dependencies[i]}
            require(
                needed <= acquired.keys() and all(acquired[lane] <= begin for lane in needed),
                "Down chunk precedes its inputs",
            )
            spans.append((begin, end, chunks))
            completed |= mask
        require(completed == full_mask, "Missing Down chunk")
        return spans

    def down_group_compute(self, words, layer, group, lane, core, dependencies):
        acquired, last_input = self.down_input_sync(words, layer, core)
        prefix = down_local_prefix(self.manifest, layer, group, core)
        first_column, end_column = self.manifest["down_column_cuts"][layer][group : group + 2]
        stage = "segment" if prefix and (prefix[0] - first_column) % DOWN_ROUND_STEP else "prefix"
        carry_published = None
        carry_waits = {}
        if group:
            source = self.down_group_cores(layer, group - 1)[lane]
            pe, ready, deadline = self.packet_uploads[layer, source]
            rows = words.pop((layer, 22, core, 0), [])
            [value] = [r[6] for r in rows if r[5] and r[6]]
            [write], loads, _ = self.counted_word(
                rows, {(source, pe)}, {(core, p) for p in range(self.pes)}, (core, 0), published_value=value
            )
            carry_published = write[0]
            interval = down_carry_interval(value, self.pes, self.packed_down_carry)
            if interval is None:
                raise ValueError("Invalid Down carry payload")
            offset, size = interval
            region = self.scratch["output_input"]
            require(offset + size <= region["bytes"], "Down carry exceeds its scratch")
            address = region["offset"] + offset
            self.column_paths[layer, "Down BF16 carry", source, core, pe, address, address, size] = (
                ready,
                min(carry_published, deadline),
            )
            carry_waits = {row[3]: row[0] for row in loads}
            for begin, end, _, target_pe, task, _, _ in loads:
                self.add(
                    begin,
                    core,
                    target_pe,
                    "Wait for Down BF16 carry",
                    "qwen.wait",
                    {"layer": layer, "task_id": task, "source_core": source, "payload_bytes": size},
                    "X",
                    dur=(end - begin) / 1000,
                )
        for pe in range(self.pes):
            start, stop, task, _ = self.windows[layer, 3, core, pe]
            overlap = early = 0
            if prefix:
                key = layer, core, pe
                acquired_at = self.down_prefix_acquires.pop(key)
                begin, end = self.down_prefix_stages.pop(key)
                band = core // (self.deployed_cores // self.pes)
                ready = self.ffn_range_publications[layer, core, band]
                require(
                    start <= acquired_at <= begin <= end <= carry_waits.get(pe, stop),
                    "Early Down input outside its lifetime",
                )
                self.sync[f"down_{stage}_intervals"] += 1
                self.sync[f"down_{stage}_intervals_before_remote"] += begin < ready
                self.sync[f"down_{stage}_intervals_completed_before_remote"] += end <= ready
                self.add(
                    begin,
                    core,
                    pe,
                    f"Down local {stage} GEMV",
                    "qwen.stage",
                    {
                        "layer": layer,
                        "task_id": task,
                        "input_columns": [list(prefix)],
                        "column_group": group,
                        "collector_band": band,
                        "before_remote_ready_ns": max(0, min(end, ready) - begin),
                    },
                    "X",
                    dur=(end - begin) / 1000,
                )
                start = end
            for begin, end, chunks in self.down_compute_spans(layer, core, pe, acquired[pe], dependencies):
                require(start <= begin <= end <= carry_waits.get(pe, stop), "Down column GEMV outside its PE stage")
                span_before_carry = max(0, min(end, carry_published) - begin) if carry_published is not None else 0
                span_before_input = max(0, min(end, last_input) - begin)
                overlap += span_before_carry
                early += span_before_input
                columns = [
                    (
                        first_column + chunk * DOWN_ROUND_STEP,
                        min(end_column, first_column + (chunk + 1) * DOWN_ROUND_STEP),
                    )
                    for chunk in chunks
                ] or [(first_column, end_column)]
                if prefix:
                    columns = [
                        (begin_column, end_column)
                        for lo, hi in columns
                        for begin_column, end_column in ((lo, min(hi, prefix[0])), (max(lo, prefix[1]), hi))
                        if begin_column < end_column
                    ]
                    if not columns:
                        start = end
                        continue
                self.add(
                    begin,
                    core,
                    pe,
                    "Down column GEMV",
                    "qwen.stage",
                    {
                        "layer": layer,
                        "task_id": task,
                        "column_group": group,
                        "input_columns": columns,
                        "before_carry_ns": span_before_carry,
                        "before_last_input_ns": span_before_input,
                    },
                    "X",
                    dur=(end - begin) / 1000,
                )
                start = end
            self.sync["down_compute_before_carry"] += bool(overlap)
            self.sync["down_compute_before_carry_pe_ns"] += overlap
            if self.chunk_schedule:
                self.sync["down_local_compute_before_all_inputs"] += bool(early)
                self.sync["down_local_compute_before_all_inputs_pe_ns"] += early

    def down_dependencies(self, layer, group, shards):
        cut = self.manifest["down_column_cuts"][layer]
        col0, col1 = cut[group : group + 2]
        width = self.deployed_cores // self.pes
        edges = [shards[layer, lane * width][0] for lane in range(self.pes)]
        edges.append(shards[layer, self.deployed_cores - 1][1])
        return [
            tuple(
                lane
                for lane, (start, stop) in enumerate(zip(edges, edges[1:]))
                if begin < stop and start < min(begin + DOWN_ROUND_STEP, col1)
            )
            for begin in range(col0, col1, DOWN_ROUND_STEP)
        ]

    def column_group_sync(self, words):
        self.ffn_edge_paths = {}
        if not self.column_groups:
            return
        self.ffn_range_publications = {}
        shards, _ = self.ffn_weight_shards()
        for layer in self.manifest["layers"]:
            self.ffn_column_ranges(words, layer, shards)
            for group in range(self.pes):
                dependencies = self.down_dependencies(layer, group, shards)
                for lane, core in enumerate(self.down_group_cores(layer, group)):
                    self.down_group_compute(words, layer, group, lane, core, dependencies)
        require(
            not words
            and not self.down_local_chunks
            and not self.down_chunk_batches
            and not self.down_prefix_stages
            and not self.down_prefix_acquires,
            "Unexpected Down column records",
        )

    def split_output_packet(self, rows, expected):
        writes = [item for item in rows if item[6]]
        clears = [item for item in rows if not item[6]]
        require(
            len(writes) == len(expected)
            and {item[3] for item in writes} == set(expected)
            and {item[6] for item in writes} == set(range(1, len(expected) + 1)),
            "Invalid output packet publishers",
        )
        last = next(item for item in writes if item[6] == len(expected))
        require(
            len(clears) == 1 and clears[0][3] == last[3] and last[1] <= clears[0][0],
            "Invalid output packet clear",
        )
        return writes, (last[3], last[1], clears[0][0])

    def output_packet_sync(self, packets):
        for layer in self.manifest["layers"]:
            root = self.layer_root(layer)
            for rank in range(len(self.execution_cores[layer, "QKV"])):
                width = output_packet_pes(
                    rank,
                    self.pes,
                    self.column_groups,
                    self.output_cuts,
                    self.output_carry_pes,
                    self.output_layer_ranks(layer),
                )
                if not width:
                    continue
                core = (root + rank) % self.deployed_cores
                for slot, first in enumerate(range(0, self.pes, width)):
                    rows = packets.pop((layer, core, slot), [])
                    writes, upload = self.split_output_packet(rows, range(first, first + width))
                    if width == self.pes:
                        self.packet_uploads[layer, core] = upload
                    else:
                        self.output_pair_uploads[layer, core, slot] = upload
                    for begin, _, _, pe, _, _, _ in writes:
                        self.packet_publications[layer, core, pe] = begin
        require(not packets, "Unexpected output packet word")

    def kernel_sync_roles(self):
        initial = "Embedding lane ready" if self.manifest.get("packed_embedding") else "QKV RMS partial"
        softmax = (
            "Attention softmax ready" if self.manifest.get("cached_attention_exponents") else "Vocabulary RMS partial"
        )
        roles = [initial, "FFN RMS partial", softmax]
        placed = self.manifest["mode"] in ("placed", "compact")
        if placed:
            roles += [
                "QKV norm ready",
                "FFN norm ready",
                "Vocabulary norm ready",
                "QKV input ready",
                "Rotary and KV ready",
                "Scores ready",
                "Weighted value ready",
            ]
        if self.manifest.get("attention_output") == "row_sharded":
            roles.append("Context ready on output core")
        if self.manifest.get("ffn_output") == "row_sharded":
            roles.extend(("Gate/up shard ready for collector", "Down input ready on output core"))
        if self.lane_residual:
            roles.append("Attention residual lane ready")
        if self.down_fused:
            roles.append("FFN collector ready")
        if self.coalesced_output:
            roles.append("Projection output packet ready")
        if self.cross_layer:
            roles.extend(("Hidden residual lane ready", "QKV head ready"))
        if self.resident_decoder:
            roles.append("Attention context head ready")
        if self.resident_tail:
            roles.extend(("Vocabulary PE done", "Vocabulary core done"))
        if self.column_groups:
            roles.extend(("FFN column range", "Down BF16 carry"))
        if self.shared_hidden_rms:
            roles.append("Hidden RMS")
        if self.shared_attention_rms:
            roles.append("Attention RMS")
        if self.output_cuts:
            roles.append("Output BF16 carry")
        if self.qkv_cuts:
            roles.append("QKV BF16 carry")
        if self.gate:
            roles.extend(("Gate/up PE finished", "Gate/up BF16 carry"))
        return roles

    def counted_word(self, records, producers, readers, reset, *, published_value=None):
        size = len(producers)
        values = set(range(1, size + 1)) if published_value is None else {published_value}
        final_value = size if published_value is None else published_value
        writes = [row for row in records if row[5] and row[6]]
        reads = [row for row in records if not row[5]]
        clears = [row for row in records if row[5] and not row[6]]
        require(
            len(writes) == size and {row[2:4] for row in writes} == producers and {row[6] for row in writes} == values,
            "Unexpected cross-layer publishers",
        )
        require(len(clears) == 1 and clears[0][2:4] == reset, "Unexpected cross-layer reset")
        require(len(reads) == len(readers) and {row[2:4] for row in reads} == readers, "Unexpected cross-layer readers")
        last = max(row[0] for row in writes)
        require(
            last <= clears[0][0] and all(row[6] == final_value and last <= row[1] <= clears[0][0] for row in reads),
            "Cross-layer read outside its publication lifetime",
        )
        return writes, reads, last

    def qkv_projection_sync(self, counters):
        for layer in self.manifest["layers"]:
            for core in self.execution_cores[layer, "QKV"]:
                records = counters.pop((layer, core), [])
                last = [row for row in records if row[5] and row[6] == self.pes]
                require(len(last) == 1, "QKV projection missing its final PE")
                _, start, _, pe, task, _, _ = last[0]
                self.counted_word(records, {(core, p) for p in range(self.pes)}, set(), (core, pe))
                finish = next(row[0] for row in records if not row[6])
                require(start <= finish, "Prepared head published before its projection")
                self.prepared_heads[layer, core] = pe, start, finish
                projection = self.qkv_rank(layer, core) % self.pes
                args: dict[str, object] = {"layer": layer, "task_id": task}
                name = "Prepare QKV head"
                if self.qkv_cuts and (layer or self.manifest.get("embedding_qkv_columns", False)):
                    pair = projection & ~1
                    args["projections"] = [pair, pair + 1]
                    name = "Pack QKV carry" if projection % 2 else "Prepare QKV heads"
                    if projection % 2 == 0:
                        self.sync["qkv_head_prepare_pe_ns"] += finish - start
                else:
                    args["projection"] = projection
                self.add(
                    start,
                    core,
                    pe,
                    name,
                    "qwen.stage",
                    args,
                    "X",
                    dur=(finish - start) / 1000,
                )
        require(not counters, "Unexpected QKV local projection counter")
        if self.qkv_rotary_reuse:
            self.record_qkv_rotary()

    def record_qkv_rotary(self):
        first_layers = {}
        for layer in self.manifest["layers"][1:]:
            for core in self.execution_cores[layer, "QKV"]:
                if self.qkv_rank(layer, core) % 2 == 0:
                    first_layers.setdefault(core, layer)
        require(
            set(self.qkv_rotary_spans) == {(layer, core) for core, layer in first_layers.items()},
            "Each finishing QKV core prepares its rotary coefficients once",
        )
        for (layer, core), (begin, end) in self.qkv_rotary_spans.items():
            start, stop, task, _ = self.windows[layer, 1, core, 0]
            require(
                start <= begin <= end <= min(stop, self.prepared_heads[layer, core][1]),
                "Rotary coefficients available too late",
            )
            self.sync["qkv_rotary_prepares"] += 1
            self.add(
                begin,
                core,
                0,
                "QKV rotary coefficients",
                "qwen.stage",
                {"layer": layer, "task_id": task},
                "X",
                dur=(end - begin) / 1000,
            )

    def context_sync(self, words, layer, root):
        if not self.resident_decoder:
            return
        for head in range(8):
            leader = (root + head * self.pes) % self.deployed_cores
            writers = {(leader, pe) for pe in range(self.pes)}
            readers = {((root + rank) % self.deployed_cores, head % self.pes) for rank in range(0, 32, 2)}
            reset = leader, (layer + head) % self.pes
            rows = words.pop((layer, 18, leader, 0), [])
            if self.output_cuts:
                readers = context_readers(
                    self.output_cuts, head, root, self.deployed_cores, self.pes, self.output_layer_ranks(layer)
                )
            if self.paired_context or self.output_cuts:
                reads, last = self.context_packet_sync(rows, layer, head, writers, readers, reset)
            else:
                _, reads, last = self.counted_word(rows, writers, readers, reset)
            self.last_context_release[layer] = max(self.last_context_release.get(layer, 0), last)
            for begin, end, core, pe, task, _, value in reads:
                self.context_acquires[layer, core, pe, leader] = end
                args = {"layer": layer, "task_id": task, "kv_head": head}
                if self.paired_context or self.output_cuts:
                    first, last, _, size = self.context_input(layer, core, head, value)
                    if core == leader and self.manifest.get("raw_local_inputs"):
                        size = (last - first) * 2
                        args["encoding"] = "BF16"
                    args.update(
                        payload_bytes=size, input_columns=[first, last], source_core=leader, local=core == leader
                    )
                    if core == leader:
                        self.sync["context_local_reads"] += 1
                        self.sync["context_local_payload_bytes"] += size
                else:
                    args["observed_pes"] = value
                self.add(
                    begin,
                    core,
                    pe,
                    "Wait for attention context",
                    "qwen.wait",
                    args,
                    "X",
                    dur=(end - begin) / 1000,
                )

    def output_context_reads(self, layer, core, lanes, signals, roles):
        reads = {pe: {} for pe in range(self.pes)}
        for lane in range(lanes):
            slot = ((layer * roles + OUTPUT_CONTEXT_READY) * self.deployed_cores + core) * self.pes + lane
            rows = signals[layer, slot * 4, 1]
            [publication] = [row for row in rows if row[4] == "publish"]
            self.local_context_publications[layer, core, lane] = publication[0]
            loads = [row for row in rows if row[4] == "acquire"]
            require(
                publication[2:4] == (core, lane)
                and len(loads) == self.pes
                and {row[2:4] for row in loads} == {(core, pe) for pe in reads}
                and all(row[1] >= publication[0] for row in loads),
                "Output Context consumers",
            )
            for _, end, _, pe, *_ in loads:
                reads[pe][lane] = end
            if self.manifest.get("raw_local_inputs"):
                acquired = self.context_acquires.get((layer, core, lane, core))
                if acquired is not None:
                    ready, _, _, _, _, _, task, _ = publication
                    require(acquired <= ready, "Local Context consumed before acquisition")
                    args = {"layer": layer, "task_id": task, "encoding": "BF16", "lane": lane}
                    self.add(
                        acquired,
                        core,
                        lane,
                        "Copy local Context",
                        "qwen.compute",
                        args,
                        "X",
                        dur=(ready - acquired) / 1000,
                    )
        return reads

    def output_column_sync(self, words, signals, roles):
        interval_count = 0
        scheduled = self.manifest.get("output_context_chunk_schedule")
        for layer in self.manifest["layers"]:
            root = self.layer_root(layer)
            for group, (first, last) in enumerate(zip(self.output_cuts, self.output_cuts[1:])):
                lanes = (last - 1) // CONTEXT_HEAD_COLUMNS - first // CONTEXT_HEAD_COLUMNS + 1
                for lane in range(self.pes):
                    core = output_core(root, self.deployed_cores, group, lane, self.pes, self.output_layer_ranks(layer))
                    waits = self.output_carry_sync(words, layer, root, group, lane, core)
                    reads = self.output_context_reads(layer, core, lanes, signals, roles) if scheduled else {}
                    for pe in range(self.pes):
                        if scheduled:
                            self.output_chunk_spans(layer, core, pe, first, last, waits.get(pe), reads[pe])
                        else:
                            self.output_column_span(layer, core, pe, first, last, waits.get(pe))
                        interval_count += 1
        require(len(self.output_computes) == interval_count, "Unexpected output computation actor")
        require(not self.output_batches, "Unexpected Output K-block actor")

    def output_carry_sync(self, words, layer, root, group, lane, core):
        if not group:
            return {}
        source = output_core(root, self.deployed_cores, group - 1, lane, self.pes, self.output_layer_ranks(layer))
        if self.output_carry_pes < self.pes:
            return self.partial_output_carry_sync(words, layer, source, core, group, lane)
        pe, assembled, reset = self.packet_uploads[layer, source]
        rows = words.pop((layer, 25, core, 0), [])
        _, reads, ready = self.counted_word(rows, {(source, pe)}, {(core, p) for p in range(self.pes)}, (core, 0))
        offset, size = self.output_carry_interval()
        self.output_routes[layer, "Output BF16 carry", source, pe, source, offset, core, offset, size] = (
            assembled,
            min(ready, reset),
        )
        return self.record_output_carry_waits(layer, source, pe, reads, ready, size)

    def partial_output_carry_sync(self, words, layer, source, target, group, lane):
        offset, total = self.output_carry_interval()
        carry_pes = self.output_carry_pes
        width = total // self.pes * carry_pes
        packet = self.scratch["hidden_packet"]
        waits = {}
        for slot, first in enumerate(range(0, self.pes, carry_pes)):
            members = range(first, first + carry_pes)
            rows = words.pop((layer, 25, target, slot), [])
            [release] = [r for r in rows if r[5] and r[6]]
            [reset] = [r for r in rows if r[5] and not r[6]]
            reads = [r for r in rows if not r[5]]
            ready, _, sender, issuer, _, _, word = release
            end_compute = max(self.output_computes[layer, source, pe][1] for pe in members)
            if carry_pes > 1:
                author, assembled, source_clear = self.output_pair_uploads[layer, source, slot]
                require(issuer == author and end_compute <= assembled <= ready <= source_clear, "Output pair release")
                end_compute = assembled
            has_tail = self.manifest.get("output_tail_carry") and output_tail_route(layer, group, lane, slot, self.pes)
            tail_bytes = 0
            if has_tail:
                parts = output_tail_carry_parts(word)
                require(parts, "Invalid output residual carry lengths")
                carry_bytes, tail_bytes = parts
                size = carry_bytes + tail_bytes
                require(
                    self.hidden_acquires[layer, source, lane] <= end_compute, "Output carry reforwards unready data"
                )
            else:
                size = output_carry_bytes(word, carry_pes)
                if size is None:
                    raise ValueError("Invalid partial output carry length")
            require(
                sender == source
                and issuer in members
                and reset[2:4] == (target, first)
                and len(reads) == carry_pes
                and {r[2:4] for r in reads} == {(target, pe) for pe in members}
                and end_compute <= ready <= reset[0]
                and all(ready <= r[1] <= reset[0] and r[6] == word for r in reads),
                "Invalid partial output carry",
            )
            dst = offset + slot * width
            src = dst
            if has_tail:
                dst = self.scratch["output_tail_packet"]["offset"]
                src = packet["offset"] + issuer * (packet["bytes"] // self.pes)
            elif size < width:
                dst -= total
                src = packet["offset"] + issuer * (packet["bytes"] // self.pes)
            self.sync["packed_output_carries"] += size - tail_bytes < width
            route = layer, "Output BF16 carry", source, issuer, source, src, target, dst, size
            self.output_routes[route] = end_compute, ready
            if has_tail:
                self.output_tail_copies[route] = tail_bytes
                self.sync["output_carries_with_residual"] += 1
            waits.update(self.record_output_carry_waits(layer, source, issuer, reads, ready, size))
        return waits

    def record_output_carry_waits(self, layer, source, sender, reads, ready, size):
        waits = {}
        for begin, end, core, reader, task, _, _ in reads:
            waits[reader] = (ready, begin)
            self.add(
                begin,
                core,
                reader,
                "Wait for output BF16 carry",
                "qwen.wait",
                {"layer": layer, "task_id": task, "source_core": source, "source_pe": sender, "payload_bytes": size},
                "X",
                dur=(end - begin) / 1000,
            )
        return waits

    def output_column_span(self, layer, core, pe, first, last, carry_wait):
        carry, wait = carry_wait if carry_wait is not None else (None, None)
        start, stop, task, _ = self.windows[layer, 3, core, pe]
        begin, end = self.output_computes[layer, core, pe]
        require(start <= begin <= end <= (wait if wait is not None else stop), "Output GEMV outside its PE stage")
        overlap = max(0, min(end, carry) - begin) if carry is not None else 0
        self.sync["output_gemvs_before_carry"] += overlap > 0
        self.sync["output_gemv_before_carry_pe_ns"] += overlap
        self.add(
            begin,
            core,
            pe,
            "Output column GEMV",
            "qwen.stage",
            {"layer": layer, "task_id": task, "input_columns": [first, last], "before_carry_ns": overlap},
            "X",
            dur=(end - begin) / 1000,
        )

    def output_chunk_spans(self, layer, core, pe, first, last, carry_wait, reads):
        carry, wait = carry_wait if carry_wait is not None else (None, None)
        start, stop, task, _ = self.windows[layer, 3, core, pe]
        blocks = [(low, min(low + OUTPUT_K_BLOCK_COLUMNS, last)) for low in range(first, last, OUTPUT_K_BLOCK_COLUMNS)]
        first_head = first // CONTEXT_HEAD_COLUMNS
        pending = (1 << len(blocks)) - 1
        previous = start
        all_ready = max(self.local_context_publications[layer, core, lane] for lane in reads)
        for begin, end, batch in self.output_batches.pop((layer, core, pe), ()):
            require(batch & pending == batch, "Repeated or out-of-range output K block")
            ranges = [span for index, span in enumerate(blocks) if batch & (1 << index)]
            lanes = {
                head - first_head
                for low, high in ranges
                for head in range(low // CONTEXT_HEAD_COLUMNS, (high - 1) // CONTEXT_HEAD_COLUMNS + 1)
            }
            inputs_ready = max(reads[lane] for lane in lanes)
            require(
                max(previous, inputs_ready) <= begin <= end <= (wait if wait is not None else stop),
                "Output K block ran before its Context input or outside its PE stage",
            )
            before_carry = max(0, min(end, carry) - begin) if carry is not None else 0
            before_context = max(0, min(end, all_ready) - begin)
            self.sync["output_gemvs_before_carry"] += before_carry > 0
            self.sync["output_gemv_before_carry_pe_ns"] += before_carry
            self.sync["output_k_batches_before_last_context"] += before_context > 0
            self.sync["output_k_before_last_context_pe_ns"] += before_context
            self.add(
                begin,
                core,
                pe,
                "Output K blocks",
                "qwen.stage",
                {
                    "layer": layer,
                    "task_id": task,
                    "input_columns": ranges,
                    "before_carry_ns": before_carry,
                    "before_last_context_ns": before_context,
                },
                "X",
                dur=(end - begin) / 1000,
            )
            previous = end
            pending ^= batch
        require(not pending, "Missing Output K blocks")

    def context_packet_sync(self, rows, layer, head, writers, readers, reset):
        counts, _, _ = self.counted_word([r for r in rows if r[6] <= self.pes], writers, set(), reset)
        _, last_merge, leader, author, _, _, _ = next(r for r in counts if r[6] == self.pes)
        releases = [r for r in rows if r[5] and r[6] > self.pes]
        clear = next(r[0] for r in rows if not r[6])
        require(len(releases) == 1 and releases[0][2:4] == (leader, author), "Context publisher differs from last PE")
        ready, _, _, _, _, _, word = releases[0]
        cuts = self.output_cuts if self.output_context_slices else ()
        require(
            last_merge <= ready <= clear and context_segments(cuts, head, word),
            "Invalid context length publication",
        )
        reads = [r for r in rows if not r[5]]
        require(
            len(reads) == len(readers)
            and {row[2:4] for row in reads} == readers
            and all(row[6] == word and ready <= row[1] <= clear for row in reads),
            "Context packet read outside its published lifetime",
        )
        self.context_packets[layer, head] = word, author, last_merge, ready, clear
        return reads, ready

    def qkv_operand_sync(self, words, layer, head, leader):
        paired = self.manifest.get("attention_query_pair_ready", False)
        labels = ("Q0 and Q1" if paired else "Q0", "Q1", "K append", "V append")
        read_pes = (range(self.pes), (1,), (self.pes - 1,), (self.pes - 1,))
        for projection in (0, 2, 3) if paired else range(len(labels)):
            label, readers = labels[projection], read_pes[projection]
            owner = (leader + (projection & ~1 if self.qkv_cuts else projection)) % self.deployed_cores
            prepare_pe, start, ready = self.prepared_heads[layer, owner]
            records = words.pop((layer, 17, leader, projection), [])
            _, reads, release = self.counted_word(
                records, {(owner, prepare_pe)}, {(leader, p) for p in readers}, (leader, projection)
            )
            require(
                (start <= release <= ready) if self.qkv_cuts else ready <= release,
                "QKV operand released outside its preparation",
            )
            key = layer, leader, projection
            self.qkv_head_releases[key] = release
            for begin, end, core, pe, task, _, _ in reads:
                self.qkv_head_acquires[(*key, pe)] = end
                args = {
                    "layer": layer,
                    "task_id": task,
                    "kv_head": head,
                    "operand": label,
                    "producer_core": owner,
                    "producer_pe": prepare_pe,
                }
                self.add(begin, core, pe, f"Wait for {label}", "qwen.wait", args, "X", dur=(end - begin) / 1000)
                if owner != core:
                    self.edge((release, owner, prepare_pe, args), (end, core, pe, args), f"{label} ready")

    def qkv_carry_sync(self, words, layer, root):
        gathered = self.scratch["gathered"]
        capacity = gathered["bytes"] // 2
        staging = self.scratch["hidden_packet"]
        for rank in range(0, 32, 2):
            target = (root + rank) % self.deployed_cores
            source = (target + 1) % self.deployed_cores
            offset = gathered["offset"] + (capacity if rank % self.pes == 0 else 0)
            writer, begin, stop = self.prepared_heads[layer, source]
            clearer = self.prepared_heads[layer, target][0]
            rows = words.pop((layer, 26, target, 0))
            [lengths] = [row[6] for row in rows if row[5] and row[6]]
            fragments = qkv_carry_sizes(lengths, self.pes)
            require(fragments, "Invalid QKV carry fragment lengths")
            size = sum(fragments)
            start_offset = offset if size == capacity else staging["offset"] + writer * (staging["bytes"] // self.pes)
            [release], reads, _ = self.counted_word(
                rows,
                {(source, writer)},
                {(target, pe) for pe in range(self.pes)},
                (target, clearer),
                published_value=lengths,
            )
            require(begin <= release[0] <= stop, "QKV carry released outside its source")
            self.qkv_routes[
                layer,
                "QKV BF16 carry",
                source,
                writer,
                source,
                start_offset,
                target,
                offset,
                size,
            ] = (begin, release[0])
            for start, end, _, pe, task, _, _ in reads:
                args = {
                    "layer": layer,
                    "task_id": task,
                    "source_core": source,
                    "payload_bytes": size,
                    "fragment_bytes": fragments[pe],
                }
                self.qkv_carry_waits[layer, target, pe] = start, release[0]
                self.sync["qkv_carry_wait_pe_ns"] += end - start
                self.add(start, target, pe, "Wait for QKV BF16 carry", "qwen.wait", args, "X", dur=(end - start) / 1000)

    def hidden_writers(self, layer, lane):
        if self.column_groups:
            sink = self.manifest["hidden_archive_cores"][layer][lane]
            return {(sink, pe) for pe in range(self.pes)}
        root = self.layer_root(layer)
        cores = {(root + rank) % self.deployed_cores for rank in range(lane * 8 + 1, (lane + 1) * 8, 2)}
        return {(core, self.packet_uploads[layer, core][0]) for core in cores}

    def residual_rms_word(self, rows, publisher, readers, reset):
        [store] = [row for row in rows if row[5] and row[6]]
        [clear] = [row for row in rows if row[5] and not row[6]]
        loads = [row for row in rows if not row[5]]
        require(
            store[2:4] == publisher
            and clear[2:4] == reset
            and store[6] & (1 << 31)
            and len(loads) == len(readers)
            and {row[2:4] for row in loads} == readers
            and all(store[0] <= row[1] <= clear[0] and row[6] == store[6] for row in loads),
            "Invalid residual RMS word lifetime",
        )
        return store, loads

    def has_shared_rms(self, kind):
        return self.shared_hidden_rms if kind == "hidden" else self.shared_attention_rms

    def attention_rms_reducer(self, words, layer, scale_owner, publishers):
        rows = words.pop((layer, 24, scale_owner, 2))
        writes, _, _ = self.counted_word(rows, set(publishers), set(), (scale_owner, 0))
        [last] = [row for row in writes if row[6] == self.pes]
        return last[2:4], last[1]

    def residual_rms_sync(self, words, kind):
        attention = kind == "attention"
        role = 24 if attention else 23
        last_publisher = attention and self.manifest.get("attention_rms_last_publisher")
        layers = self.manifest["layers"]
        for layer in layers:
            root = self.layer_root(layer)
            owners_by_lane = (
                [self.attention_owner(layer, lane) for lane in range(self.pes)]
                if attention
                else self.manifest["hidden_archive_cores"][layer]
            )
            scale_owner = owners_by_lane[0]
            publishers = [
                self.residual_publishers.get((layer, kind, lane), (owner, lane))
                for lane, owner in enumerate(owners_by_lane)
            ]
            if last_publisher:
                reducer, counted = self.attention_rms_reducer(words, layer, scale_owner, publishers)
            else:
                reducer, counted = publishers[0], 0
            peers = []
            first_lane = 0 if last_publisher else 1
            for lane, owner in enumerate(owners_by_lane[first_lane:], first_lane):
                actor = publishers[lane]
                _, [read] = self.residual_rms_word(
                    words.pop((layer, role, owner, max(lane, 1))), actor, {reducer}, (owner, lane)
                )
                require(read[0] >= counted, "RMS reduction started before the last arrival")
                peers.append(read[1])
                self.sync[f"{kind}_rms_partial_acquires"] += 1
                self.sync[f"{kind}_rms_partial_acquire_ns"] += read[1] - read[0]
                self.add(
                    read[0],
                    *reducer,
                    "Read attention RMS partial" if last_publisher else f"Wait for {kind} RMS partial",
                    "qwen.kernel.sync" if last_publisher else "qwen.wait",
                    {"layer": layer, "task_id": read[4], "source_core": actor[0], "source_pe": actor[1]},
                    "X",
                    dur=(read[1] - read[0]) / 1000,
                )
            final = layer == layers[-1]
            target_layer = layer if final or attention else layer + 1
            target_cores = (
                range(self.deployed_cores) if final or attention else self.execution_cores[target_layer, "QKV"]
            )
            readers = {
                (core, pe)
                for core in target_cores
                for pe in range(self.pes)
                if final or attention or self.qkv_reads_lane(target_layer, core, pe)
                if not (self.gate and attention) or gate_input_span(self.gate[layer][core], self.gate_cut, pe)
            }
            sink = self.layer_root(layers[-1])
            reset = (scale_owner, 0) if attention else (sink, sink % self.pes)
            scale_word_core = scale_owner if attention else root
            scale, loads = self.residual_rms_word(words.pop((layer, role, scale_word_core, 0)), reducer, readers, reset)
            require(max(peers) <= scale[0], "RMS scale precedes its partials")
            self.scale_releases[kind, layer] = scale[0]
            if not attention:
                self.add(
                    scale[0],
                    *reducer,
                    "Publish hidden RMS scale",
                    "qwen.kernel.sync",
                    {"layer": layer, "task_id": scale[4]},
                    "X",
                    dur=(scale[1] - scale[0]) / 1000,
                )
            for begin, end, core, pe, task, _, _ in loads:
                self.scale_waits[kind, layer, core, pe] = begin, end
                self.sync[f"{kind}_rms_scale_acquires"] += 1
                self.add(
                    begin,
                    core,
                    pe,
                    f"Wait for {kind} RMS scale",
                    "qwen.wait",
                    {
                        "layer": target_layer,
                        "task_id": task,
                        "source_layer": layer,
                        "source_core": reducer[0],
                        "source_pe": reducer[1],
                    },
                    "X",
                    dur=(end - begin) / 1000,
                )
                self.sync[f"{kind}_rms_scale_wait_ns"] += end - begin

    def residual_input_compute(self, actor, source_layer, acquired, publication, label, legacy_name, kind="hidden"):
        layer, core, pe = actor
        begin, _, task = publication
        args = {"layer": layer, "task_id": task, "lane": pe}
        if self.has_shared_rms(kind):
            poll, ready = self.scale_waits[kind, source_layer, core, pe]
            require(acquired <= poll <= ready <= begin, "Hidden packet and RMS scale must precede normalization")
            if (
                kind == "hidden"
                and self.manifest.get("raw_local_inputs")
                and self.manifest["hidden_archive_cores"][source_layer][pe] == core
            ):
                args["encoding"] = "BF16"
                args["source_core"] = core
            self.add(acquired, core, pe, f"Load {label} input", "qwen.compute", args, "X", dur=(poll - acquired) / 1000)
            self.add(ready, core, pe, f"Normalize {label} input", "qwen.compute", args, "X", dur=(begin - ready) / 1000)
        else:
            require(acquired <= begin, "Input was prepared before its hidden residual lane was acquired")
            self.add(acquired, core, pe, legacy_name, "qwen.compute", args, "X", dur=(begin - acquired) / 1000)

    def hidden_lane_sync(self, words, layer, lane, root, previous_root):
        writers = self.hidden_writers(layer - 1, lane)
        readers = {
            (core, lane) for core in self.execution_cores[layer, "QKV"] if self.qkv_reads_lane(layer, core, lane)
        }
        recorded = words.pop((layer - 1, 16, previous_root, lane), [])
        writes, reads, last = self.residual_lane_word(
            recorded, writers, readers, (root, lane), ("hidden", layer - 1, lane)
        )
        if self.qkv_cuts and not self.manifest.get("output_tail_carry"):
            self.residual_refetch_sync(layer, lane, recorded, last)
        for begin, _, core, pe, _, _, _ in writes:
            self.hidden_releases[layer - 1, core, pe] = begin
        for begin, end, core, pe, task, _, value in reads:
            self.hidden_acquires[layer, core, pe] = end
            args = {"layer": layer, "task_id": task, "lane": lane}
            if self.packed_residual:
                args["payload_bytes"] = self.residual_packet_payload("hidden", layer - 1, lane, core)[2]
            else:
                args["observed_packets"] = value
            self.add(
                begin,
                core,
                pe,
                "Wait for hidden residual lane",
                "qwen.wait",
                args,
                "X",
                dur=(end - begin) / 1000,
            )
        return last

    def cross_layer_sync(self, words, input_publications, signals, roles):
        self.output_tail_copies = {}
        if not self.cross_layer:
            return
        last_lane_release = {}
        layers = self.manifest["layers"]
        if self.shared_hidden_rms:
            self.residual_rms_sync(words, "hidden")
        if self.paired_context or self.output_cuts:
            self.context_sync(words, layers[0], self.layer_root(layers[0]))
        first = layers[0]
        root = self.layer_root(first)
        if self.manifest.get("embedding_qkv_columns", False):
            self.qkv_carry_sync(words, first, root)
        for layer in layers[1:]:
            root, previous_root = self.layer_root(layer), self.layer_root(layer - 1)
            last_lane_release[layer] = max(
                self.hidden_lane_sync(words, layer, lane, root, previous_root) for lane in range(self.pes)
            )
            self.context_sync(words, layer, root)
            if self.qkv_cuts:
                self.qkv_carry_sync(words, layer, root)
        first_attention_index = int(not self.manifest.get("fused_first_attention", False))
        for layer in layers[first_attention_index:]:
            root = self.layer_root(layer)
            for head in range(8):
                leader = (root + head * self.pes) % self.deployed_cores
                if self.head_owned_qkv:
                    self.qkv_operand_sync(words, layer, head, leader)
                    continue
                writers = {
                    ((leader + rank) % self.deployed_cores, pe) for rank in range(self.pes) for pe in range(self.pes)
                }
                readers = {(leader, pe) for pe in range(self.pes)}
                recorded = words.pop((layer, 17, leader, 0), [])
                _, reads, _ = self.counted_word(recorded, writers, readers, (leader, (layer + head) % self.pes))
                for begin, end, core, pe, task, _, value in reads:
                    self.add(
                        begin,
                        core,
                        pe,
                        "Wait for QKV head",
                        "qwen.wait",
                        {"layer": layer, "task_id": task, "kv_head": head, "observed_pes": value},
                        "X",
                        dur=(end - begin) / 1000,
                    )
        if self.output_cuts:
            self.output_column_sync(words, signals, roles)
        if self.resident_tail:
            self.vocab_sync(words, signals, roles)
        require(
            not words and self.hidden_acquires.keys() == input_publications.keys(), "Incomplete cross-layer capture"
        )
        require(not self.qkv_refetch_words, "Unexpected residual refetch word")
        early_layers = set()
        for (layer, core, pe), publication in input_publications.items():
            acquired = self.hidden_acquires[layer, core, pe]
            self.residual_input_compute(
                (layer, core, pe),
                layer - 1,
                acquired,
                publication,
                "QKV",
                "Load QKV residual and RMS partial" if self.packed_residual else "QKV input and RMS partial",
            )
            if publication[1] < last_lane_release[layer]:
                self.sync["early_qkv_inputs"] += 1
                early_layers.add(layer)
        self.sync["layers_with_early_qkv_input"] = len(early_layers)
        if self.qkv_chunk_schedule:
            self.qkv_compute_spans(signals, roles)

    def residual_refetch_sync(self, layer, lane, recorded, published):
        ranges = output_residual_refetches(
            self.layer_root(layer),
            self.deployed_cores,
            lane,
            self.pes,
            self.qkv_cuts,
            self.output_cuts,
            self.output_layer_ranks(layer),
        )
        reads = self.qkv_refetch_words.pop((layer, lane), [])
        require(
            len(reads) == len(ranges) and {row[2:4] for row in reads} == ranges.keys(),
            "Unexpected output residual consumers",
        )
        [clear] = [row[0] for row in recorded if row[5] and not row[6]]
        previous = layer - 1
        word = self.residual_packets["hidden", previous, lane]
        source = self.manifest["hidden_archive_cores"][previous][lane]
        raw = self.scratch["hidden_fallback"]["offset"] + previous * self.scratch["hidden"]["bytes"]
        for begin, end, core, pe, task, _, value in reads:
            first, stop = ranges[core, pe]
            size = (stop - first) * 2
            require(value == word and published <= end <= clear, "Residual refetch outside its lifetime")
            self.add(
                begin,
                core,
                pe,
                "Wait for output residual",
                "qwen.wait",
                {"layer": layer, "task_id": task, "input_columns": [first, stop]},
                "X",
                dur=(end - begin) / 1000,
            )
            if source != core:
                self.qkv_routes[
                    layer,
                    "Output residual refetch",
                    core,
                    pe,
                    source,
                    raw + first * 2,
                    core,
                    self.scratch["hidden"]["offset"] + first * 2,
                    size,
                ] = end, clear

    def qkv_compute_spans(self, signals, roles):
        width = self.scratch["normalized"]["bytes"] // 2
        lane_width = width // self.pes
        columns = [(start, min(start + GATE_UP_ROUND_STEP, width)) for start in range(0, width, GATE_UP_ROUND_STEP)]
        require(len(columns) == QKV_CHUNKS, "Unexpected QKV block count")
        dependencies = [range(first // lane_width, (last - 1) // lane_width + 1) for first, last in columns]
        for layer in self.manifest["layers"][int(not self.manifest.get("embedding_qkv_columns", False)) :]:
            for core in self.execution_cores[layer, "QKV"]:
                begin, stop = qkv_columns(self.qkv_rank(layer, core), self.qkv_cuts) if self.qkv_cuts else (0, width)
                needed = sum(1 << i for i, (first, end) in enumerate(columns) if begin <= first and end <= stop)
                offset = ((layer * roles + QKV_INPUT_READY) * self.deployed_cores + core) * self.pes * 4
                acquired = defaultdict(dict)
                published = []
                for lane in range(self.pes):
                    if not self.qkv_reads_lane(layer, core, lane):
                        require(not signals.get((layer, offset + lane * 4, 1)), "Unused QKV lane published")
                        continue
                    rows = signals[layer, offset + lane * 4, 1]
                    [release] = [row for row in rows if row[4] == "publish"]
                    reads = [row for row in rows if row[4] == "acquire"]
                    require(
                        release[2:4] == (core, lane)
                        and len(reads) == self.pes
                        and {row[2:4] for row in reads} == {(core, pe) for pe in range(self.pes)}
                        and all(release[0] <= row[1] for row in reads),
                        "Invalid QKV local input words",
                    )
                    published.append(release[0])
                    for read in reads:
                        acquired[read[3]][lane] = read[1]
                for pe in range(self.pes):
                    self.qkv_pe_compute(layer, core, pe, columns, dependencies, acquired[pe], max(published), needed)
        require(not self.qkv_chunk_batches, "Unexpected QKV projection actor")

    def qkv_pe_compute(self, layer, core, pe, columns, dependencies, acquired, last_input, needed):
        start, stop, task, _ = self.windows[layer, 1, core, pe]
        carry_wait = self.qkv_carry_waits.get((layer, core, pe))
        if carry_wait:
            stop = min(stop, carry_wait[0])
        completed = 0
        for begin, end, mask in sorted(self.qkv_chunk_batches.pop((layer, core, pe), [])):
            require(
                mask and not mask & ~needed and not mask & completed and start <= begin <= end <= stop,
                "Unexpected QKV compute batch",
            )
            chunks = [i for i in range(len(columns)) if mask & (1 << i)]
            require(
                all(acquired[lane] <= begin for chunk in chunks for lane in dependencies[chunk]),
                "QKV batch reads input before local acquisition",
            )
            overlap = max(0, min(end, last_input) - begin)
            carry_overlap = max(0, min(end, carry_wait[1]) - begin) if carry_wait else 0
            self.sync["qkv_batches_before_last_input"] += overlap > 0
            self.sync["qkv_compute_before_last_input_pe_ns"] += overlap
            self.sync["qkv_compute_before_carry_pe_ns"] += carry_overlap
            self.add(
                begin,
                core,
                pe,
                "QKV K-block GEMV",
                "qwen.stage",
                {
                    "layer": layer,
                    "task_id": task,
                    "input_k_blocks": [columns[i] for i in chunks],
                    "before_last_local_input_ns": overlap,
                    "before_carry_ns": carry_overlap,
                },
                "X",
                dur=(end - begin) / 1000,
            )
            completed |= mask
            start = end
        require(completed == needed, "Missing QKV projection block")

    def vocab_sync(self, words, signals, roles):
        layer = self.manifest["layers"][-1]
        root = self.layer_root(layer)
        selector = root, root % self.pes
        publication_bounds = []
        for lane in range(self.pes):
            writers = self.hidden_writers(layer, lane)
            readers = {(core, lane) for core in range(self.deployed_cores)}
            writes, reads, last = self.residual_lane_word(
                words.pop((layer, 16, root, lane), []), writers, readers, selector, ("hidden", layer, lane)
            )
            publication_bounds.append(last)
            for begin, _, core, pe, _, _, _ in writes:
                self.hidden_releases[layer, core, pe] = begin
            for begin, end, core, pe, task, _, value in reads:
                self.vocab_acquires[layer, core, pe] = end
                self.add(
                    begin,
                    core,
                    pe,
                    "Wait for final residual lane",
                    "qwen.wait",
                    {
                        "layer": layer,
                        "task_id": task,
                        "lane": pe,
                        ("payload_bytes" if self.packed_residual else "observed_packets"): value,
                    },
                    "X",
                    dur=(end - begin) / 1000,
                )
        for (_, core, pe), acquired in self.vocab_acquires.items():
            role = 5 if self.shared_hidden_rms else 2
            offset = ((layer * roles + role) * self.deployed_cores + core) * self.pes * 4 + pe * 4
            (publication,) = [row for row in signals[layer, offset, 1] if row[4] == "publish"]
            self.residual_input_compute(
                (layer, core, pe),
                layer,
                acquired,
                (publication[0], publication[1], publication[6]),
                "vocabulary",
                "Load final residual and RMS partial" if self.packed_residual else "Vocabulary input and RMS partial",
            )
            if publication[1] < max(publication_bounds):
                self.sync["early_vocab_inputs"] += 1
        self.candidate_sync(words, layer, root, selector)

    def candidate_sync(self, words, layer, root, selector):
        publishers = set()
        for core in range(self.deployed_cores):
            rows = words.pop((layer, 19, core, 0), [])
            last = [row for row in rows if row[5] and row[6] == self.pes]
            require(len(last) == 1, "Missing final vocabulary PE")
            author = last[0][2:4]
            self.counted_word(rows, {(core, pe) for pe in range(self.pes)}, set(), author)
            publishers.add(author)
        rows = words.pop((layer, 20, root, 0), [])
        _, reads, _ = self.counted_word(rows, publishers, {selector}, selector)
        begin, acquired, core, pe, task, _, value = reads[0]
        self.candidate_interval = acquired, next(row[0] for row in rows if row[5] and not row[6])
        self.candidate_sources = set(range(self.deployed_cores)) - {root}
        self.add(
            begin,
            core,
            pe,
            "Wait for vocabulary candidates",
            "qwen.wait",
            {"layer": layer, "task_id": task, "observed_cores": value},
            "X",
            dur=(acquired - begin) / 1000,
        )

    def tail_scope(self, word_layer, role, store, value):
        if not self.resident_tail or word_layer != self.manifest["layers"][-1]:
            return None
        if role == 16:
            return word_layer, self.ffn_stage if store and value else "GREEDY" if store else "VOCAB"
        if role == 19:
            require(store, "Vocabulary local counter is only modified by its PEs")
            return word_layer, "LOCAL_BEST"
        if role == 20:
            return word_layer, "LOCAL_BEST" if store and value else "GREEDY"
        return None

    def check_cross_layer_word(self, layer, name, word_layer, role, owner, store, value):
        if role == 26:
            require(self.qkv_cuts and (layer, name) == (word_layer, "QKV"), "QKV column carry phase")
            return
        if role in (24, 25):
            scope = (self.manifest["layers"][-1], "VOCAB") if store and not value else (word_layer, self.ffn_stage)
            enabled = self.shared_attention_rms if role == 24 else self.output_cuts
            require(enabled and (layer, name) == scope, "Attention RMS or output carry phase")
            return
        if self.shared_hidden_rms and role == 23:
            require((layer, name) == self.hidden_rms_scope(word_layer, owner, store, value), "Hidden RMS phase")
            return
        if self.packed_residual and role == 16 and not store and value == self.pes:
            require((layer, name) == (word_layer, self.ffn_stage), "Packed hidden acquire outside its producer")
            return
        tail = self.tail_scope(word_layer, role, store, value)
        if tail is not None:
            require((layer, name) == tail, "Vocabulary word accessed in wrong phase")
            return
        reset = store and not value
        if self.resident_decoder and reset:
            expected, owner_layer = "VOCAB", self.manifest["layers"][-1]
        elif role == 16:
            expected = self.ffn_stage if store or (self.qkv_cuts and name == self.ffn_stage) else "QKV"
            owner_layer = word_layer + (reset or not store)
        elif role == 18:
            expected, owner_layer = ("ATTENTION" if store else self.ffn_stage), word_layer
        else:
            expected = self.ffn_stage if reset else "QKV" if store else "ATTENTION"
            owner_layer = word_layer
        require(layer == owner_layer and name == expected, "Cross-layer word accessed in wrong phase")

    def hidden_rms_scope(self, layer, owner, store, value):
        last = self.manifest["layers"][-1]
        scale = owner == self.layer_root(layer)
        if store and not value:
            return (last, "GREEDY" if scale else "VOCAB")
        if store or not scale:
            return layer, self.ffn_stage
        return (last, "VOCAB") if layer == last else (layer + 1, "QKV")

    def collector_scope(self, word_layer, clear):
        last = self.manifest["layers"][-1]
        if not clear:
            return word_layer, self.ffn_stage
        if self.resident_decoder or word_layer == last:
            return last, "VOCAB"
        return word_layer + 1, self.ffn_stage if self.cross_layer else "QKV"

    def attention_lane_scope(self, word_layer, clear):
        if self.column_groups and clear:
            return self.manifest["layers"][-1], "VOCAB"
        return word_layer, "DOWN_PROJECT" if not self.down_fused and clear else self.ffn_stage

    def record_column_word(self, address, actor, record, gate_words, column_words, norm_publications):
        wlayer, role, wcore, slot = address
        layer, name = actor
        beg, end, core, pe, task, store, value = record
        if self.gate and (
            role in (GATE_PART_DONE, GATE_CARRY_READY) or role == FFN_NORM_READY and self.gate[wlayer][wcore]
        ):
            local_prefix = (
                self.manifest.get("down_local_prefix") and role == GATE_PART_DONE and slot == DOWN_LOCAL_READY_SLOT
            )
            reset = (role == FFN_NORM_READY or local_prefix) and store and not value
            scope = (self.manifest["layers"][-1], "VOCAB") if reset else (wlayer, self.ffn_stage)
            require(
                (layer, name) == scope and (role == FFN_NORM_READY or slot == 0 or local_prefix),
                "Gate/up synchronization scope",
            )
            gate_words[address].append(record)
            if role == FFN_NORM_READY and store and value:
                norm_publications[layer, core, pe] = beg, end, task
            return True
        if self.column_groups and role in (12, 21, 22):
            scope = (self.manifest["layers"][-1], "VOCAB") if store and not value else (wlayer, self.ffn_stage)
            require((layer, name) == scope, "Down column word outside its phase")
            column_words[address].append(record)
            return True
        return False

    def index_residual_publishers(self, attention, words):
        publishers = {}
        if self.manifest.get("residual_last_writer"):
            for layer in self.manifest["layers"]:
                root = self.layer_root(layer)
                for lane, owner in enumerate(self.manifest["hidden_archive_cores"][layer]):
                    attn_owner = self.attention_owner(layer, lane)
                    source = residual_source_row(attention[layer, lane], self.pes, attn_owner, lane, True)
                    publishers[layer, "attention", lane] = source[2:4]
                    source = residual_source_row(words[layer, 16, root, lane], self.pes, owner, lane, True)
                    publishers[layer, "hidden", lane] = source[2:4]
        return publishers

    def kernel_signals(self):
        # Software instrumentation provides the actual store or successful polling interval.
        # Match a nonzero value only if exactly one same-run publication can explain it.
        roles = self.kernel_sync_roles()
        total = read_json(self.run / "layout.json")["sync"]["bytes"]
        signals = defaultdict(list)
        lane_events = defaultdict(list)
        norm_publications = {}
        collector_events = defaultdict(list)
        packed_events = defaultdict(list)
        input_publications = {}
        packets = defaultdict(list)
        cross_layer_words = defaultdict(list)
        column_words = defaultdict(list)
        qkv_input_publications = {}
        qkv_projections = defaultdict(list)
        gate_words = defaultdict(list)
        local_counters = {
            6: ("QKV", qkv_projections, self.head_owned_qkv),
            15: (self.ffn_stage, packets, self.coalesced_output),
        }
        for beg, end, layer, stage, core, pe, offset, store, value in events(self.run, "sync"):
            task, name = self.window(beg, end, layer, stage, core, pe)
            key = layer, stage, core, pe
            require(offset % 4 == 0 and 0 <= offset <= total - 4 and store in (0, 1), "Outside kernel sync allocation")
            op = "clear" if store and not value else "publish" if store else "acquire"
            self.sync["kernel_" + op] += 1
            word = offset // 4
            region, wcore = divmod(word // self.pes, self.deployed_cores)
            wlayer, role = divmod(region, len(roles))
            direct_partial_read = (
                role == 24 and word % self.pes != 0 and self.manifest.get("attention_rms_last_publisher")
            )
            if not store and not direct_partial_read:
                self.wait_spans[self.inline_owner.get(key, key)].append((beg, end))
            record = beg, end, core, pe, task, store, value
            if self.record_column_word(
                (wlayer, role, wcore, word % self.pes),
                (layer, name),
                record,
                gate_words,
                column_words,
                norm_publications,
            ):
                continue
            if self.cross_layer and role >= 16:
                self.check_cross_layer_word(layer, name, wlayer, role, wcore, store, value)
                records = (
                    self.qkv_refetch_words[layer, word % self.pes]
                    if self.qkv_cuts and role == 16 and not store and layer == wlayer + 1 and name == self.ffn_stage
                    else cross_layer_words[wlayer, role, wcore, word % self.pes]
                )
                records.append((beg, end, core, pe, task, store, value))
                continue
            counter = local_counters.get(role)
            if counter and counter[2]:
                stage_name, records, _ = counter
                slot = word % self.pes
                rank = (core - self.layer_root(layer)) % self.deployed_cores
                width = (
                    output_packet_pes(
                        rank,
                        self.pes,
                        self.column_groups,
                        self.output_cuts,
                        self.output_carry_pes,
                        self.output_layer_ranks(layer),
                    )
                    if role == 15
                    else self.pes
                )
                require(
                    name == stage_name
                    and wlayer == layer
                    and wcore == core
                    and store
                    and width
                    and slot == pe // width,
                    "Invalid local projection counter",
                )
                actor = (layer, core, slot) if role == 15 else (layer, core)
                records[actor].append((beg, end, core, pe, task, store, value))
                continue
            if self.down_fused and role == 14:
                require(
                    (layer, name) == self.collector_scope(wlayer, store and not value)
                    and wcore == (4 * wlayer + wlayer % 4) % self.deployed_cores,
                    "FFN collector word is outside its phase or owner",
                )
                packed = self.ffn_stream and value > self.deployed_cores // self.pes
                target = packed_events if packed else collector_events
                target[wlayer, word % self.pes].append((beg, end, core, pe, task, store, value))
                continue
            if self.lane_residual and role == 13:
                require(
                    (layer, name) == self.attention_lane_scope(wlayer, store and not value)
                    and wcore == self.layer_root(wlayer),
                    "Attention lane word is outside its phase or owner",
                )
                lane_events[wlayer, word % self.pes].append((beg, end, core, pe, task, store, value))
                continue
            if self.lane_residual and role == (4 if self.shared_attention_rms else 1) and store and value == 1:
                norm_publications[layer, core, pe] = beg, end, task
            if (
                name == "QKV"
                and layer > self.manifest["layers"][0]
                and key in self.inline_owner
                and role == (3 if self.shared_hidden_rms else 0)
                and store
                and value == 1
            ):
                qkv_input_publications[layer, core, pe] = beg, end, task
            if self.down_fused and role == 12 and store and value == 1:
                input_publications[layer, core, pe] = beg, end, task
            softmax_word = role == 2 and self.manifest.get("cached_attention_exponents")
            local_clear = (
                (
                    self.output_ranks
                    and 7 <= role <= 10
                    or self.manifest.get("packed_embedding")
                    and role == 0
                    or softmax_word
                )
                and store
                and not value
            )
            clears_finished_phase = (
                store
                and value == 0
                and (
                    (name in ("O_PROJECT", self.ffn_stage) and role in (0, 3))
                    or (name in ("DISTRIBUTE_O", "REDUCE_O") and role == 10)
                    or (name == "DISTRIBUTE_DOWN" and role == 12)
                    or (
                        self.lane_residual
                        and name == (self.ffn_stage if self.down_fused else "DOWN_PROJECT")
                        and role == 10
                        and wcore == (core - 1) % self.deployed_cores
                    )
                )
            )
            require(
                (local_clear and layer == self.manifest["layers"][-1] and name == "VOCAB" and wcore == core)
                or (
                    not local_clear
                    and wlayer == layer
                    and (wcore == core or clears_finished_phase)
                    and (not softmax_word or name == "ATTENTION")
                ),
                "Synchronization issuer differs from application word owner",
            )
            if store and value != 0:
                require(word % self.pes == pe, "Publisher PE differs from allocated word")
            if value != 0:
                signals[layer, offset, value].append((beg, end, core, pe, op, name, task, roles[role]))
        self.residual_publishers = self.index_residual_publishers(lane_events, cross_layer_words)
        if self.coalesced_output:
            self.output_packet_sync(packets)
        if self.lane_residual:
            self.attention_sync(cross_layer_words, lane_events, norm_publications)
        self.gate_column_sync(gate_words, signals, len(roles))
        self.collector_sync(collector_events, input_publications, packed_events)
        self.column_group_sync(column_words)
        if self.head_owned_qkv:
            self.qkv_projection_sync(qkv_projections)
        self.cross_layer_sync(cross_layer_words, qkv_input_publications, signals, len(roles))
        return signals

    def kernel_sync(self):
        released = 0
        self.softmax_ready = {}
        self.softmax_first_acquire = {}
        self.score_releases = {}
        for (layer, off, value), rows in self.kernel_signals().items():
            pubs = [r for r in rows if r[4] == "publish"]
            loads = [r for r in rows if r[4] == "acquire"]
            if len(pubs) != 1:
                self.sync["ambiguous_kernel_words"] += 1
                continue
            pub = pubs[0]
            if pub[7] == "Scores ready":
                self.score_releases[layer, pub[2], pub[3]] = pub[0]
            if pub[7] == "Attention softmax ready":
                key = layer, pub[2]
                self.softmax_ready[key] = max(pub[0], self.softmax_ready.get(key, 0))
                for begin, _, core, pe, *_ in loads:
                    actor = layer, core, pe
                    self.softmax_first_acquire[actor] = min(begin, self.softmax_first_acquire.get(actor, begin))
            # The trace remains readable with one witnessed cross-PE reader per address.
            consumers = [r for r in loads if r[2:4] != pub[2:4] and pub[1] <= r[1]]
            if not consumers:
                self.sync["kernel_words_without_ordered_cross_pe_consumer"] += 1
                continue
            consumer = min(consumers, key=lambda r: r[1])
            points = []
            for r in (pub, consumer):
                beg, end, core, pe, op, stage, task, role = r
                args = {
                    "layer": layer,
                    "stage": stage,
                    "task_id": task,
                    "sync_offset": off,
                    "value": value,
                    "semantic": role,
                    "operation": op,
                    "interval_start_ns": beg,
                    "interval_end_ns": end,
                }
                self.add(end, core, pe, f"{role} · {op}", "qwen.kernel.sync", args)
                points.append((end, core, pe, args))
            self.edge(*points, "Kernel sync word")
            released += 1
        self.sync["kernel_edges"] = released

    def kernel_spans_excluding_waits(self):
        spans = []
        for key, (start, stop, _, _) in self.calendar_windows.items():
            for begin, end in merge_intervals(self.wait_spans.get(key, ())):
                spans.append((start, begin))
                start = end
            spans.append((start, stop))
        return spans

    def result(self, trace_path):
        self.calendars()
        if self.cross_layer:
            self.inline_stages()
        require(set(self.layer_spans) == set(range(28)), "Missing a decoder layer")
        self.kernel_sync()
        self.transfers()
        per_layer = {layer: merge_intervals(spans) for layer, spans in self.layer_spans.items()}
        kernel_spans = [(start, stop) for start, stop, _, _ in self.calendar_windows.values()]
        all_spans = merge_intervals(kernel_spans)
        start, end = all_spans[0][0], all_spans[-1][1]
        wall = end - start
        union = elapsed(all_spans)
        layer_envelopes = merge_intervals((spans[0][0], spans[-1][1]) for spans in per_layer.values())
        semantic_union = elapsed(merge_intervals(s for spans in per_layer.values() for s in spans))
        pe_time = elapsed(kernel_spans)
        non_wait_spans = self.kernel_spans_excluding_waits()
        qkv, attention = defaultdict(list), defaultdict(list)
        for (layer, _, _, _), (begin, end_ns, _, name) in self.windows.items():
            if name == "QKV":
                qkv[layer].append((begin, end_ns))
            if name == "ATTENTION":
                attention[layer].append((begin, end_ns))
        overlaps = {}
        for layer in qkv.keys() & attention.keys():
            projection_ns = elapsed(merge_intervals(qkv[layer]))
            attention_ns = elapsed(merge_intervals(attention[layer]))
            union_ns = elapsed(merge_intervals(qkv[layer] + attention[layer]))
            overlaps[layer] = projection_ns + attention_ns - union_ns
        timing = {
            "first_kernel_ns": start,
            "last_kernel_ns": end,
            "elapsed_ns": wall,
            "any_kernel_ns": union,
            "no_kernel_ns": wall - union,
            "no_kernel_excluding_recorded_waits_ns": wall - elapsed(merge_intervals(non_wait_spans)),
            "between_layer_envelopes_ns": wall - elapsed(layer_envelopes),
            "inside_layer_envelopes_without_kernel_ns": elapsed(layer_envelopes) - semantic_union,
            "occupied_pe_ns": pe_time,
            "occupied_pe_excluding_recorded_waits_ns": elapsed(non_wait_spans),
            "available_pe_ns": wall * self.cores * self.pes,
            "calls": len(self.calendar_windows),
            "cores": self.cores,
            "pes_per_core": self.pes,
            "qkv_attention_overlap_ns": sum(overlaps.values()),
            "layers_with_qkv_attention_overlap": sum(overlap > 0 for overlap in overlaps.values()),
            "per_layer": [
                {"layer": layer, "first_ns": spans[0][0], "last_ns": spans[-1][1], "any_kernel_ns": elapsed(spans)}
                for layer, spans in sorted(per_layer.items())
            ],
        }
        tracks = [
            {
                "ph": "M",
                "pid": 1,
                "name": "process_name",
                "args": {"name": self.run.name + " · PE execution and communication"},
            }
        ]
        for c in range(self.cores):
            for p in range(self.pes):
                tid = c * self.pes + p + 1
                tracks.extend(
                    [
                        {
                            "ph": "M",
                            "pid": 1,
                            "tid": tid,
                            "name": "thread_name",
                            "args": {"name": f"Core {c} / PE {p}"},
                        },
                        {"ph": "M", "pid": 1, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}},
                    ]
                )
        write_json(
            trace_path,
            {
                "traceEvents": tracks + self.records,
                "displayTimeUnit": "ns",
                "metadata": {
                    "clock": "CLOCK_MONOTONIC",
                    "timeline_origin_ns": self.origin,
                    "run": self.run.name,
                    "payload": "completed software copies",
                },
            },
        )
        rows = [
            {"layer": layer, "category": cat, "operation": op, **v}
            for (layer, cat, op), v in sorted(self.stats.items())
        ]
        by_cat = defaultdict(Counter)
        for (layer, cat, op), v in self.stats.items():
            by_cat[cat].update(v)
        return {
            "directory": self.run.name,
            "manifest": self.manifest,
            "timing": timing,
            "launches": self.launch_spans,
            "trace": trace_path.name,
            "layer0_examples": self.samples,
            "reduction_inbox": {
                "verified_writes": sum(self.mailbox_writes.values()),
                "physical_slots_touched": len(self.mailboxes),
                "by_layer_stage": [
                    {"layer": layer, "stage": stage, "writes": n}
                    for (layer, stage), n in sorted(self.mailbox_writes.items())
                ],
            },
            "by_category": dict(by_cat),
            "by_layer_category": rows,
            "sync": dict(self.sync),
            "links": [
                {"category": g, "source": s, "destination": d, "bytes": n}
                for (g, s, d), n in sorted(self.links.items())
            ],
        }


def summary(before, after):
    def n(x):
        return f"{x:,}"

    def diff(x):
        return f"{x:+,}"

    def seconds(x):
        return f"{x / 1e9:.6f} s"

    def rows(values):
        return "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in values)

    def table(headers, data):
        return (
            "<table><thead><tr>"
            + "".join(f"<th>{escape(h)}</th>" for h in headers)
            + "</tr></thead><tbody>"
            + rows(data)
            + "</tbody></table>"
        )

    def totals(run, layer=None, remote=False):
        result = Counter()
        for r in run["by_layer_category"]:
            if (layer is None or r["layer"] == layer) and (not remote or r["operation"].startswith("remote")):
                result.update({k: r[k] for k in ("count", "bytes")})
        return result

    groups = sorted(set(before["by_category"]) | set(after["by_category"]))
    categories = []
    for g in groups:
        a = before["by_category"].get(g, Counter())
        b = after["by_category"].get(g, Counter())
        categories.append(
            (g, n(a["bytes"]), n(b["bytes"]), diff(b["bytes"] - a["bytes"]), n(a["count"]), n(b["count"]))
        )

    def metric(label, a, b):
        return label, seconds(a), seconds(b)

    times = [
        metric(label, before["timing"][key], after["timing"][key])
        for label, key in [
            ("First kernel start to last kernel end", "elapsed_ns"),
            ("At least one PE in a kernel", "any_kernel_ns"),
            ("All PEs outside kernels", "no_kernel_ns"),
            ("No active PE after subtracting recorded kernel waits", "no_kernel_excluding_recorded_waits_ns"),
            ("Gaps between layer envelopes", "between_layer_envelopes_ns"),
            ("Gaps inside layer envelopes", "inside_layer_envelopes_without_kernel_ns"),
            ("Overlap of QKV and attention", "qkv_attention_overlap_ns"),
        ]
    ]

    def occupancy(run):
        return f"{run['timing']['occupied_pe_ns'] / run['timing']['available_pe_ns']:.2%}"

    times.append(("Percent of all PE time spent inside kernels", occupancy(before), occupancy(after)))
    times.append(
        (
            "Layers with QKV and attention overlap",
            n(before["timing"]["layers_with_qkv_attention_overlap"]),
            n(after["timing"]["layers_with_qkv_attention_overlap"]),
        )
    )
    for label, key in (
        ("Gate/up K blocks before carry publication (sum across PEs)", "gate_up_compute_before_carry_pe_ns"),
        ("Gate/up BF16 carry wait (sum across PEs)", "gate_up_carry_wait_pe_ns"),
    ):
        if key in before["sync"] or key in after["sync"]:
            times.append(metric(label, before["sync"].get(key, 0), after["sync"].get(key, 0)))
    if "qkv_batches_before_last_input" in after["sync"] or "qkv_batches_before_last_input" in before["sync"]:
        times.append(
            (
                "QKV GEMV batches before the last local input",
                n(before["sync"].get("qkv_batches_before_last_input", 0)),
                n(after["sync"].get("qkv_batches_before_last_input", 0)),
            )
        )
        times.append(
            metric(
                "QKV GEMV before the last local input (sum across PEs)",
                before["sync"].get("qkv_compute_before_last_input_pe_ns", 0),
                after["sync"].get("qkv_compute_before_last_input_pe_ns", 0),
            )
        )
    count = "down_local_compute_before_all_inputs"
    time = "down_local_compute_before_all_inputs_pe_ns"
    if count in after["sync"] or count in before["sync"]:
        times.append(
            (
                "Down PE calls doing GEMV before their last local input",
                n(before["sync"].get(count, 0)),
                n(after["sync"].get(count, 0)),
            )
        )
        times.append(
            metric(
                "Down GEMV before the last local input (sum across PEs)",
                before["sync"].get(time, 0),
                after["sync"].get(time, 0),
            )
        )
    count = "down_compute_before_carry"
    time = "down_compute_before_carry_pe_ns"
    if count in after["sync"] or count in before["sync"]:
        times.append(
            (
                "Down PE calls doing GEMV before the carry",
                n(before["sync"].get(count, 0)),
                n(after["sync"].get(count, 0)),
            )
        )
        times.append(
            metric(
                "Down GEMV before the carry (sum across PEs)", before["sync"].get(time, 0), after["sync"].get(time, 0)
            )
        )
    count = "down_input_acquires"
    time = "down_input_wait_pe_ns"
    if count in after["sync"] or count in before["sync"]:
        times.append(("Down local input acquires", n(before["sync"].get(count, 0)), n(after["sync"].get(count, 0))))
        times.append(
            metric("Down local input wait (sum across PEs)", before["sync"].get(time, 0), after["sync"].get(time, 0))
        )
    times.append(("Device launches", n(len(before["launches"])), n(len(after["launches"]))))
    times.append(("PE kernel calls", n(before["timing"]["calls"]), n(after["timing"]["calls"])))
    layers = []
    for i in range(28):
        a, b = [totals(x, i, True) for x in (before, after)]
        layers.append((i, n(a["bytes"]), n(b["bytes"]), diff(b["bytes"] - a["bytes"]), n(a["count"]), n(b["count"])))
    example = max(
        groups,
        key=lambda g: abs(
            before["by_category"].get(g, Counter())["bytes"] - after["by_category"].get(g, Counter())["bytes"]
        ),
    )
    a, b = (totals(x, remote=True) for x in (before, after))
    change = b["bytes"] - a["bytes"]
    hdr = ("Transfer category", "Before (B)", "After (B)", "Delta (B)", "Before (copies)", "After (copies)")

    def row_detail(i):
        def val(x, g):
            r = [v for v in x["by_layer_category"] if v["layer"] == i and v["category"] == g]
            return (sum(v["bytes"] for v in r), sum(v["count"] for v in r))

        raw = []
        for g in groups:
            ab, ac = val(before, g)
            bb, bc = val(after, g)
            if ac or bc:
                raw.append((g, n(ab), n(bb), diff(bb - ab), n(ac), n(bc)))
        return f"<details><summary>Layer {i} transfer categories</summary>{table(hdr, raw)}</details>"

    def witness(x):
        sync = x["sync"]
        return (
            x["directory"],
            n(sync.get("calendar_successful_checks", 0)),
            n(sync.get("calendar_edges", 0)),
            n(sync.get("kernel_publish", 0)),
            n(sync.get("kernel_acquire", 0)),
            n(sync.get("kernel_clear", 0)),
            n(sync.get("kernel_edges", 0)),
        )

    def concrete_examples(run):
        out = []
        for group in (
            "QKV gather",
            "Context scatter",
            "Context pair contribution",
            "Context gather",
            "O reduction",
            "Attention output shard",
            "Attention residual broadcast",
            "FFN activation shard",
            "FFN input gather",
            "Output BF16 carry",
            "Down BF16 carry",
            "FFN output shard",
            "Hidden archive read",
        ):
            record = run["layer0_examples"].get(group)
            if record:
                out.append(
                    (
                        group,
                        record["stage"],
                        f"Core {record['core_id']} / PE {record['pe_id']}",
                        record["operation"],
                        f"{record['source']} → {record['destination']}",
                        n(record["payload_bytes"]),
                    )
                )
        return out

    template = Template(Path(__file__).with_suffix(".html").read_text())
    return template.substitute(
        before_bytes=n(a["bytes"]),
        after_bytes=n(b["bytes"]),
        change=diff(change),
        before_count=n(a["count"]),
        after_count=n(b["count"]),
        largest_change=escape(example),
        before_trace=before["trace"],
        after_trace=after["trace"],
        categories=table(hdr, categories),
        inbox_note=(
            f"Verified {n(after['reduction_inbox']['verified_writes'])} partial-sum writes. "
            "Each write reached the assigned slot before reduction. Slots were reused after the consumer finished."
            if after["reduction_inbox"]["verified_writes"]
            else ""
        ),
        examples=table(("Transfer category", "Task", "Issuer", "Access", "Path", "B"), concrete_examples(after)),
        times=table(("Elapsed time", "Before", "After"), times),
        sync=table(
            (
                "Run",
                "Calendar checks",
                "Dependency flows",
                "Kernel publications",
                "Kernel acquires",
                "Kernel clears",
                "Kernel sync flows",
            ),
            [witness(before), witness(after)],
        ),
        layers=table(("Layer", "Before (B)", "After (B)", "Delta (B)", "Before (copies)", "After (copies)"), layers),
        details="".join(row_detail(i) for i in range(28)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    a, b = [
        Communication(run).result(options.output / f"{run.name}-communication.json")
        for run in (options.before, options.after)
    ]
    for field in ("model", "case", "token_id", "position", "layers", "greedy"):
        require(a["manifest"][field] == b["manifest"][field], f"Cannot compare different {field}")
    write_json(options.output / "communication.json", {"before": a, "after": b})
    (options.output / "communication.html").write_text(summary(a, b))


if __name__ == "__main__":
    main()
