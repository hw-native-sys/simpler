# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose the original L20, L24 and L25 entries on one resident Worker."""

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from simpler.task_interface import CallConfig, DataType

from .....common import host_binding
from .....common.deployment import FA_GROUPS, require_die
from .....common.exchange.native import upload
from .....common.index_traffic import trace_handoff
from .....common.tensor_transfer import Endpoint
from .....layers.l0_swa.kernels.orchestration.deploy import validate_stage_placements
from .....layers.l20_c1_full import program as l20_program
from .....layers.l24_c1_reindex import program as l24_program
from .....layers.l25_c1_reuse import program as l25_program
from .layout import CODE_OFFSET, STACK_BYTES, STACK_OFFSET, allocate

__all__ = ["deploy", "CODE_OFFSET", "STACK_OFFSET", "STACK_BYTES"]


@dataclass
class Binding:
    worker: object
    device_ids: tuple
    layers: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    handoffs: list = field(default_factory=list)
    initializers: list = field(default_factory=list)
    gm_ledger: list = field(default_factory=list)
    allocation_ledger: tuple = ()
    next_global_offset: int = 0

    def close(self):
        """Release all three layers after the last observation or downstream reader."""
        self.layers[25].batch.close()

    @property
    def completion(self):
        return self.layers[25].completion

    @property
    def runs(self):
        return tuple(run for layer in (20, 24, 25) for run in self.layers[layer].runs)


def _trace_attention(binding, layer, fetch, selection, producer):
    fetch_name = f"L{layer}.fetch_sparse_shard"
    selected, records = {}, {}
    for key, source in selection.items():
        fields = fetch.endpoints[key]
        owner = source.child * 30 + source.core
        if not host_binding.same_span(fields["selection"], source):
            raise ValueError(f"L{layer} Fetch selection differs from its producer")
        selected[owner] = source
        if key[2]:
            records[owner] = fields["records"]
    if len(selected) != 80 or len(records) != 64:
        raise ValueError("Fetch requires eighty local headers and sixty-four record buffers")
    trace_handoff(binding.handoffs, f"l{layer}.selection_fa_to_fetch", selected, producer, fetch_name)
    trace_handoff(
        binding.handoffs, f"l{layer}.fetch_to_fa_records", records, fetch_name, f"L{layer}.execute_sparse_attn"
    )


def _resident(binding):
    binding.completion.wait()
    return {
        name: dict(endpoints=tuple(binding.outputs[name]), completion=binding.completion) for name in ("x", "pre_mix")
    }


def _preflight(worker, device_ids, ledger):
    memories = require_die(worker, device_ids)
    writes = []
    for child, memory in enumerate(memories):
        for core in range(30):
            window = memory.get_base_addr(coreid=core)
            for entry in ledger:
                writes.append(
                    (
                        f"L{entry['layer']}.{entry['stage']}[{child},{core}]",
                        Endpoint(window + entry["offset"], entry["reserved"], child, core, device_ids[child]),
                    )
                )
    host_binding.validate(memories, device_ids, live=(), writes=writes)
    # Fixed arenas stay live across subsequent layers' alloc_local calls and final readback.
    for _, endpoint in writes:
        memories[endpoint.child].bind_input(endpoint.tensor(), shape=(endpoint.nbytes,), dtype=DataType.UINT8)


def _compressed_pages(binding, table, offset):
    """Bind the source multi-layer immutable page input to its eighty fetch Cores."""
    memories = require_die(binding.worker, binding.device_ids)
    payload = table.tobytes()
    endpoints = {}
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                child, core = divmod(FA_GROUPS[2 * token + half][lane], 30)
                endpoint = Endpoint(
                    memories[child].get_base_addr(coreid=core) + offset,
                    len(payload),
                    child,
                    core,
                    binding.device_ids[child],
                )
                endpoints[token, half, lane] = endpoint
                upload(binding.worker, endpoint.address, payload)
    binding.initializers.append(
        dict(
            name="compressed_pages",
            source="inputs[20].attention.table",
            sha256=hashlib.sha256(payload).hexdigest(),
            nbytes=len(payload),
            endpoints=[
                dict(
                    key=key,
                    address=endpoint.address.base,
                    child=endpoint.child,
                    core=endpoint.core,
                    device_id=endpoint.device_id,
                )
                for key, endpoint in endpoints.items()
            ],
        )
    )
    return endpoints


def _layer_placements(stage_placements):
    placements = {}
    if stage_placements is None:
        stage_placements = {}
    if not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary keyed by layer number")
    for layer, stages in stage_placements.items():
        if type(layer) is not int or layer not in (20, 24, 25):
            raise ValueError(f"unsupported layer placement: {layer}")
        if not isinstance(stages, dict):
            raise ValueError(f"layer {layer} requires a dictionary of stage placements")
        placements[layer] = validate_stage_placements(stages)
    return placements


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * 1024 * 1024,
    config=None,
    pto_isa_root=None,
    stage_placements=None,
):
    if tuple(sorted(inputs)) != (20, 24, 25):
        raise ValueError("the resident case requires original layers 20, 24 and 25")
    placements = _layer_placements(stage_placements)
    values = {layer: dict(sample if isinstance(sample, dict) else vars(sample)) for layer, sample in inputs.items()}
    for layer, sample in values.items():
        if (
            sample["options"]["layer"] != layer
            or sample["options"]["index_start"] != 8
            or sample["options"]["index_ratio"] != 1
        ):
            raise ValueError("the original three-layer layout requires short-history start8/ratio1")
        if sample.get("remote_expert_outputs") is None:
            raise ValueError("original EP3..5 return fixtures must be generated independently before launch")
    if values[20]["attention"]["pool"].shape != (256, 320) or values[20]["attention"]["table"].shape != (2,):
        raise ValueError("the original resident cache must retain its 256 rows and two main pages")
    stage_offsets, ledger, _ = allocate()
    _preflight(worker, tuple(device_ids), ledger)
    binding = Binding(worker, tuple(device_ids), allocation_ledger=ledger)
    with ExitStack() as retained:
        _launch(
            binding, retained, values, built, build_dir, global_offset, config, pto_isa_root, placements, stage_offsets
        )
        binding.layers[25].stages["front"]["cleanup"].callback(retained.pop_all().close)
    return binding


def _retain(layer, retained):
    """Transfer completed stage allocations before another batch acquires this Worker."""
    for name in ("front", "wo_input", "wo_projection", "hc_ffn", "gate", "ffn"):
        retained.callback(layer.stages[name]["cleanup"].pop_all().close)


def _launch(
    binding, retained, values, built, build_dir, global_offset, config, pto_isa_root, placements, stage_offsets
):
    worker, device_ids = binding.worker, binding.device_ids
    config = config or CallConfig()
    prefix = config.output_prefix
    build_dir = Path(build_dir)

    config.output_prefix = prefix + "-l20" if prefix else ""
    l20 = l20_program.deploy(
        worker,
        dict(values[20], publish_layer_output=True),
        built=built[20],
        build_dir=build_dir / "l20",
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
        stage_offsets=stage_offsets[20],
        stage_placements=placements.get(20),
        cache_offsets={
            name: stage_offsets[20][name]
            for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
        },
        main_page_offset=stage_offsets[20]["main_pages"],
    )
    binding.layers[20] = l20
    _retain(l20, retained)
    incoming = l20_program.resident_outputs(l20)
    binding.gm_ledger.append(
        dict(
            layer=20,
            start=global_offset,
            end=incoming["global_high_watermark"],
            pool_offset=incoming["pool"]["global_offset"],
            pool_bytes=incoming["pool"]["nbytes"],
        )
    )
    pages = _compressed_pages(binding, values[20]["attention"]["table"], stage_offsets[20]["compressed_pages"])
    incoming.update(table=None, page_bindings=pages, page_count=2)
    if not {"pool_binding", "index_cache", "cand_pool", "global_high_watermark"} <= incoming.keys():
        raise ValueError("L20 must publish actual resident cache and candidate producers")

    config.output_prefix = prefix + "-l24" if prefix else ""
    l24_options = dict(values[24]["options"])
    for option in ("li_hadamard_transpose", "index_transform"):
        if option in values[20]["options"]:
            l24_options.setdefault(option, values[20]["options"][option])
    l24 = l24_program.deploy(
        worker,
        dict(
            values[24],
            options=l24_options,
            publish_layer_output=True,
            resident=_resident(l20),
            incoming=incoming,
        ),
        built=built[24],
        build_dir=build_dir / "l24",
        device_ids=device_ids,
        global_offset=incoming["global_high_watermark"],
        config=config,
        pto_isa_root=pto_isa_root,
        stage_offsets=stage_offsets[24],
        stage_placements=placements.get(24),
    )
    binding.layers[24] = l24
    _retain(l24, retained)
    selected = l24_program.resident_outputs(l24)
    binding.gm_ledger.append(
        dict(
            layer=24,
            start=incoming["global_high_watermark"],
            end=selected["global_high_watermark"],
            pool_offset=selected["pool"]["global_offset"],
            pool_bytes=selected["pool"]["nbytes"],
        )
    )
    if "selection_fa" not in selected or len(selected["selection_fa"]) != 80:
        raise ValueError("L24 must retain all eighty actual selection_fa records")

    config.output_prefix = prefix + "-l25" if prefix else ""
    l25 = l25_program.deploy(
        worker,
        dict(values[25], publish_layer_output=True, resident=_resident(l24), incoming=selected),
        built=built[25],
        build_dir=build_dir / "l25",
        device_ids=device_ids,
        global_offset=selected["global_high_watermark"],
        config=config,
        pto_isa_root=pto_isa_root,
        stage_offsets=stage_offsets[25],
        stage_placements=placements.get(25),
    )
    binding.layers[25] = l25
    l25.completion.wait()
    binding.next_global_offset = l25_program.resident_outputs(l25)["global_high_watermark"]
    binding.gm_ledger.append(
        dict(
            layer=25,
            start=selected["global_high_watermark"],
            end=binding.next_global_offset,
            pool_offset=selected["pool"]["global_offset"],
            pool_bytes=selected["pool"]["nbytes"],
        )
    )
    memories = require_die(worker, device_ids)
    for entry in binding.gm_ledger:
        if (
            entry["end"] < entry["start"]
            or entry["end"] < entry["pool_offset"] + entry["pool_bytes"]
            or any(entry["end"] > memory.get_base_addr(memory="global").nbytes for memory in memories)
        ):
            raise ValueError("resident GM high watermark must cover live pool and remain in the actual home window")
    for source, target in ((20, 24), (24, 25)):
        for name in ("x", "pre_mix"):
            trace_handoff(
                binding.handoffs,
                f"l{source}-to-l{target}-{name}",
                dict(enumerate(binding.layers[source].outputs[name])),
                f"L{source}.combine_expert_residual",
                f"L{target}.input_window",
            )
    full_scan = "L20.retrieval_scan_and_select"
    pool_scan = "L24.retrieval_scan_and_select"
    trace_handoff(
        binding.handoffs,
        "l20.candidate_blocks_to_pool",
        l20.stages["retrieve"].output_addresses["candidate_blocks"],
        full_scan,
        "L20.gen_cand_pool",
    )
    trace_handoff(binding.handoffs, "l24.cand_pool_to_scan", l20.outputs["cand_pool"], "L20.gen_cand_pool", pool_scan)
    _trace_attention(binding, 20, l20.stages["indexed_attention"], l20.outputs["selection_fa"], full_scan)
    _trace_attention(binding, 24, l24.stages["indexed_attention"], l24.outputs["selection_fa"], pool_scan)
    _trace_attention(binding, 25, l25.stages["c1_reuse_fa"], l24.outputs["selection_fa"], pool_scan)
    binding.outputs = {
        f"l{layer}_{name}": value
        for layer, child in binding.layers.items()
        for name, value in child.outputs.items()
        if name != "selection_fa"
    }
