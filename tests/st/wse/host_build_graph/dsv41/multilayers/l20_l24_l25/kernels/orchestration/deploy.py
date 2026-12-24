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

from simpler.task_interface import CallConfig
from simpler.wse import SramBinding

from .....common import host_binding
from .....common.deployment import require_die
from .....common.index_traffic import trace_handoff
from .....common.indexer_qw import require_index_cache_basis
from .....layers.l0_swa.kernels.orchestration.deploy import output_bindings, validate_stage_placements
from .....layers.l0_swa.program import create_binding
from .....layers.l3_c2_reuse import program as reuse
from .....layers.l20_c1_full import program as l20_program
from .....layers.l24_c1_reindex import program as l24_program
from .....layers.retirement import deployment
from .layout import CODE_OFFSET, CONTEXT, PAGES, STACK_BYTES, STACK_OFFSET, resident_ledger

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


def _trace_attention(binding, layer, fa, selection, producer):
    fetch_name = f"L{layer}.K134.paged_read"
    selected, records = {}, {}
    for key, source in selection.items():
        fields = fa["endpoints"][key]
        owner = source.child * 30 + source.core
        if not host_binding.same_span(fields["selection"], source):
            raise ValueError(f"L{layer} attention selection differs from its producer")
        selected[owner] = source
        if "records" in fields:
            records[owner] = fields["records"]
    if len(selected) != 80 or len(records) != 64:
        raise ValueError("1K attention requires 80 local headers and 32 reader pairs")
    trace_handoff(binding.handoffs, f"l{layer}.selection_fa_to_fetch", selected, producer, fetch_name)
    trace_handoff(binding.handoffs, f"l{layer}.fetch_to_fa_records", records, fetch_name, f"L{layer}.K134.attention")


def _resident(binding):
    return {name: dict(endpoints=tuple(binding.outputs[name]), completion=binding) for name in ("x", "pre_mix")}


def _compressed_pages(binding, table):
    """Keep the actual L20 reader prefixes for the two later layers without copying them."""
    pages = binding.layers[20].candidate_publication.retain_pages(table)
    binding.initializers.append(
        dict(
            name="compressed_pages",
            source="L20.K134",
            sha256=hashlib.sha256(table.tobytes()).hexdigest(),
            nbytes=sum(ep.nbytes for ep in pages.values()),
            extra_upload_bytes=0,
            endpoints=[
                dict(key=key, address=ep.address.base, child=ep.child, core=ep.core, device_id=ep.device_id)
                for key, ep in pages.items()
            ],
        )
    )
    return pages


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
            or sample["options"]["index_start"] != CONTEXT - 8
            or sample["options"]["index_ratio"] != 1
        ):
            raise ValueError("the three-layer layout requires 1K context, eight decode tokens and ratio 1")
        if sample.get("remote_expert_outputs") is None:
            raise ValueError("original EP3..5 return fixtures must be generated independently before launch")
    if values[20]["attention"]["pool"].shape != (CONTEXT, 320) or values[20]["attention"]["table"].shape != (PAGES,):
        raise ValueError("the resident cache requires 1024 rows and eight main pages")
    binding = Binding(worker, tuple(device_ids))
    config = config or CallConfig()
    with ExitStack() as scope:
        with SramBinding(worker) as batch:
            owners = ExitStack()
            batch.callback(owners.close)
            handles = {}
            for number in (20, 24, 25):
                layer = create_binding(
                    worker,
                    built=built[number],
                    build_dir=Path(build_dir) / f"l{number}",
                    device_ids=device_ids,
                    global_offset=global_offset,
                    config=config,
                    pto_isa_root=pto_isa_root,
                    stage_placements=placements.get(number),
                )
                binding.layers[number] = layer
                scope.enter_context(deployment(layer))
                layer.batch = batch
                layer.workspace_bytes_per_stage = 64 << 10
                if config.output_prefix:
                    layer.capture_prefix = f"{config.output_prefix}-l{number}"
                handles[number] = _plan(binding, number, values)
                pool = binding.layers[20].indexed.cache.main_cache["pool"]
                end = (layer.next_global_offset + 63) // 64 * 64
                binding.gm_ledger.append(
                    dict(
                        layer=number,
                        start=global_offset,
                        end=end,
                        pool_offset=pool["global_offset"],
                        pool_bytes=pool["nbytes"],
                    )
                )
                global_offset = end
            binding.next_global_offset = global_offset
            binding.allocation_ledger = tuple(resident_ledger(binding))
            _check_gm(binding)
        _execute(binding, values, handles)
        _trace(binding)
        # On submit failure deployment() first settles the active writers.
        # Only successful runs delegate cleanup to close or batch replacement.
        for layer in binding.layers.values():
            owners.callback(layer.calls.resources.close)
    return binding


def _plan(binding, number, values):
    layer = binding.layers[number]
    inputs = dict(values[number], publish_layer_output=True)
    if number == 20:
        offset = l20_program.prepare_contract(layer, inputs)
        plan = l20_program.planner.prepare(layer, inputs, pool_offset=offset)
        layer.outputs.update(main_cache=plan.cache.main_cache, index_cache=plan.cache.index_cache)
        program = l20_program
    else:
        previous = binding.layers[20 if number == 24 else 24]
        inputs.update(previous_layer=previous, resident=_resident(previous))
        full = binding.layers[20].indexed
        main = full.cache.main_cache
        origin = full.attention
        pages = {key: row["pages"] for key, row in origin["endpoints"].items() if "pages" in row}
        sparse = dict(
            main_cache=main,
            pool=main["pool"],
            table=main["table"],
            page_source=origin,
            page_bindings=pages,
            page_count=PAGES,
        )
        layer.layer_contract = dict(
            dsv41_layer=number,
            predecessor_outputs=[],
            task_traffic_peer_bytes=True,
            max_steps=inputs["options"].get("step_budget", 2_000_000_000),
        )
        if number == 25:
            scan = previous.indexed.scan
            sparse.update(selection_scan=scan, selection_fa=scan.outputs["selection_fa"])
            tasks = reuse.planner.prepare(layer, dict(inputs, compensated_wq_b=True), sparse)
            return reuse.register_layer(layer, tasks, reuse.ORCHESTRATION)
        options = dict(inputs["options"])
        for option in ("li_hadamard_transpose", "index_transform"):
            if option in values[20]["options"]:
                options.setdefault(option, values[20]["options"][option])
        require_index_cache_basis(full.cache.basis, options)
        fields = dict(
            index_cache=full.cache.index_cache, cand_pool=full.scan.outputs["cand_pool"], candidate_scan=full.scan
        )
        plan = l20_program.planner.prepare_rescan(layer, dict(inputs, options=options), fields, sparse)
        program = l24_program
    layer.indexed = plan
    layer.outputs.update(plan.scan.outputs)
    output_bindings(layer)
    return reuse.register_layer(layer, plan.tasks, program.ORCHESTRATION, children=layer.built["children"])


def _execute(binding, values, handles):
    l20, l24, l25 = binding.layers.values()
    l20_program.execute_indexed(l20, values[20], handles[20], shared=True)
    incoming = l20_program.resident_outputs(l20)
    pages = _compressed_pages(binding, values[20]["attention"]["table"])
    incoming.update(page_bindings=pages, page_count=PAGES)
    l24.resident_inputs = incoming
    source = l20.candidate_publication
    source.verify(
        binding.worker, binding.device_ids, dict(incoming, start=values[24]["options"]["index_start"], ratio=1)
    )
    l20_program.execute_indexed(l24, values[24], handles[24], shared=True, source=source)
    l25.resident_inputs = l24_program.resident_outputs(l24)
    source.selection.verify(binding.worker, binding.device_ids, l25.resident_inputs)
    reuse.submit_reuse(l25, l25.bindings.arguments(), handles[25])
    l25.outputs["provenance"] = l25.resident_inputs["provenance"]


def _check_gm(binding):
    memories = require_die(binding.worker, binding.device_ids)
    for entry in binding.gm_ledger:
        if (
            entry["end"] < entry["start"]
            or entry["end"] < entry["pool_offset"] + entry["pool_bytes"]
            or any(entry["end"] > memory.get_base_addr(memory="global").nbytes for memory in memories)
        ):
            raise ValueError("resident GM high watermark must cover live pool and remain in the actual home window")


def _trace(binding):
    l20, l24, l25 = binding.layers.values()
    for source, target in ((20, 24), (24, 25)):
        for name in ("x", "pre_mix"):
            trace_handoff(
                binding.handoffs,
                f"l{source}-to-l{target}-{name}",
                dict(enumerate(binding.layers[source].outputs[name])),
                f"L{source}.combine_expert_residual",
                f"L{target}.input_window",
            )
    full_scan = "L20.K138.scan_and_select"
    pool_scan = "L24.K138.rescan_and_select"
    trace_handoff(
        binding.handoffs,
        "l20.candidate_blocks_to_pool",
        l20.stages["retrieve"].output_addresses["candidate_blocks"],
        full_scan,
        "L20.K138.candidate_replicas",
    )
    trace_handoff(
        binding.handoffs, "l24.cand_pool_to_scan", l20.outputs["cand_pool"], "L20.K138.candidate_replicas", pool_scan
    )
    _trace_attention(binding, 20, l20.stages["attention"], l20.outputs["selection_fa"], full_scan)
    _trace_attention(binding, 24, l24.stages["attention"], l24.outputs["selection_fa"], pool_scan)
    _trace_attention(binding, 25, l25.stages["attention"], l24.outputs["selection_fa"], pool_scan)
    binding.outputs = {
        f"l{layer}_{name}": value
        for layer, child in binding.layers.items()
        for name, value in child.outputs.items()
        if name != "selection_fa"
    }
