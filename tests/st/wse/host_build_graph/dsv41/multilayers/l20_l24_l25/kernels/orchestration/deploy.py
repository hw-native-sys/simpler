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
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from simpler.task_interface import CallConfig
from simpler.wse import SramBinding

from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.index_traffic import trace_handoff
from .....common.indexer_qw import require_index_cache_basis
from .....common.topology import FA_GROUPS, device_id, interleaved_owner, physical_core_id
from .....layers.l0_swa.kernels.orchestration.deploy import output_bindings, validate_stage_placements
from .....layers.l0_swa.program import create_binding
from .....layers.l2_c2_full.kernels.orchestration import cache_producers
from .....layers.l2_c2_full.program import _abort_updates
from .....layers.l3_c2_reuse.kernels.orchestration import deploy as reuse
from .....layers.l20_c1_full import program as l20_program
from .....layers.l20_c1_full.kernels.orchestration import deploy as full
from .....layers.l24_c1_reindex import program as l24_program
from .....layers.retirement import Calls, deployment
from .....operators.sparse_attn import program as attention
from .graph import compile_chain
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
    batch: SramBinding | None = field(default=None, init=False, repr=False)
    calls: Calls = field(init=False, repr=False)

    def __post_init__(self):
        self.calls = Calls(self.worker)

    def _release_completed(self):
        # On failure, rollback must settle the cache writers before releasing their reservations.
        if self.calls.completed:
            self.calls.resources.close()

    def close(self):
        """Release all three layers after the last observation or downstream reader."""
        if self.batch is not None:
            self.batch.close()

    @property
    def completion(self):
        (run,) = self.calls.completed
        return run

    @property
    def runs(self):
        return self.calls.completed


def _trace_attention(binding, layer, fa, selection, producer):
    fetch_name = f"L{layer}.K134.paged_read"
    selected, records = {}, {}
    for key, source in selection.items():
        fields = fa["endpoints"][key]
        token, half, lane = key
        owner = FA_GROUPS[2 * token + half][lane]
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
    combine = binding.stages["combine"]
    if combine.batch is not binding.batch or any(
        binding.outputs[name] is not combine.outputs[name] for name in ("x", "pre_mix")
    ):
        raise ValueError("HC requires the original Combine output in this batch")
    combine.validate()
    return {name: dict(endpoints=combine.outputs[name], completion=binding) for name in ("x", "pre_mix")}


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


def _tail_groups(placements):
    """A cross-region slot has one ordered membership for the entire Run."""

    def members(placement):
        return tuple(sorted(physical_core_id(interleaved_owner(rank), placement) for rank in range(80)))

    # Group 3 is the dense HC/Combine set. Groups 5 and 6 can remain live
    # across layers. IDs 0 and 1 also name local Scan/FA groups, so each
    # can carry only one additional cross-region declaration.
    dense = members(None)
    layouts = {
        n: tuple(members(placements.get(n, {}).get(stage)) for stage in ("wo_projection", "hc_ffn"))
        for n in (20, 24, 25)
    }
    # Consecutive WO and HC declarations with the same members share one native definition.
    counts = Counter(row for pair in layouts.values() for row in dict.fromkeys(pair) if row != dense)
    groups = {dense: 3}
    for (row, uses), slot in zip(counts.most_common(), (6, 5, 1, 0)):
        if slot >= 5 or uses == 1:
            groups[row] = slot
    if counts.keys() - groups.keys():
        raise ValueError("resident tail placements exceed the available cross-Device Groups")
    return {n: tuple(groups[row] for row in pair) for n, pair in layouts.items()}


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=None,
    global_offset=160 * 1024 * 1024,
    config=None,
    pto_isa_root=None,
    stage_placements=None,
):
    if tuple(sorted(inputs)) != (20, 24, 25):
        raise ValueError("the resident case requires original layers 20, 24 and 25")
    placements = _layer_placements(stage_placements)
    groups = _tail_groups(placements)
    devices = (device_id(worker, device_ids),)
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
    binding = Binding(worker, devices)
    config = config or CallConfig()
    all_placements = tuple(row for layer_p in placements.values() for row in layer_p.values())
    with deployment(binding):
        with SramBinding(worker) as batch:
            binding.batch = batch
            batch.callback(binding._release_completed)
            for number in (20, 24, 25):
                layer = create_binding(
                    worker,
                    built=built[number],
                    build_dir=Path(build_dir) / f"l{number}",
                    device_ids=devices,
                    global_offset=global_offset,
                    config=config,
                    pto_isa_root=pto_isa_root,
                    stage_placements=placements.get(number),
                    extra_placements=all_placements,
                )
                binding.layers[number] = layer
                layer.calls = binding.calls
                layer.tail_groups = groups[number]
                layer.batch = batch
                layer.workspace_bytes_per_stage = 64 << 10
                layer.chain_tasks = _plan(binding, number, values)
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
            program, tasks = compile_chain(binding.layers)
            handle = worker.register(program)
            binding.calls.batch_registration(batch, handle)
        _execute(binding, values, handle, tasks)
        _trace(binding)
    return binding


def _plan(binding, number, values):
    layer = binding.layers[number]
    inputs = dict(values[number], publish_layer_output=True)
    if number == 20:
        offset = l20_program.prepare_contract(layer, inputs)
        plan = full.prepare(layer, inputs, pool_offset=offset)
        layer.outputs.update(main_cache=plan.cache.main_cache, index_cache=plan.cache.index_cache)
    else:
        previous = binding.layers[20 if number == 24 else 24]
        inputs.update(previous_layer=previous, resident=_resident(previous))
        producer = binding.layers[20].indexed
        main = producer.cache.main_cache
        origin = producer.attention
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
            return reuse.prepare(layer, dict(inputs, compensated_wq_b=True), sparse)
        options = dict(inputs["options"])
        for option in ("li_hadamard_transpose", "index_transform"):
            if option in values[20]["options"]:
                options.setdefault(option, values[20]["options"][option])
        require_index_cache_basis(producer.cache.basis, options)
        fields = dict(
            index_cache=producer.cache.index_cache,
            cand_pool=producer.scan.outputs["cand_pool"],
            candidate_scan=producer.scan,
        )
        plan = full.prepare_rescan(layer, dict(inputs, options=options), fields, sparse)
    layer.indexed = plan
    layer.outputs.update(plan.scan.outputs)
    output_bindings(layer)
    return plan.tasks


def _submit(binding, handle, tasks, publications):
    """Hold both Scan destinations and the cache updates through the same terminal wait."""
    worker = binding.worker
    l20 = binding.layers[20]
    cache = l20.indexed.cache
    for layer in binding.layers.values():
        layer.bindings.require_live(binding.batch, layer.chain_tasks)
        layer.stages["combine"].validate()
        layer.stages["attention"].validate()
    config = l20.config_for("layer")
    with ExitStack() as writers:
        pending = []
        for n, publication in zip((20, 24), publications, strict=True):
            indexed = binding.layers[n].indexed
            indexed.index.validate()
            writes = indexed.scan.fixed_writes
            permit = writers.enter_context(publication.held.writer(writes))
            indexed.scan.validate(permit=permit)
            pending.append((writes, permit))

        spans = []

        def before_submit():
            spans.extend((permit, storage.begin_writes(worker, writes, permit=permit)) for writes, permit in pending)

        cache_producers.begin_updates(cache)
        run = None
        try:
            run = binding.batch.launch(handle, tasks[0], config, before_submit=before_submit)
            for permit, sent in spans:
                storage.written(permit, sent)
            cache_producers.submitted(cache, run)
            binding.calls.complete(run, retry_timeout=True, batch=binding.batch)
        except BaseException as error:
            _abort_updates(binding, cache, run, error)
            raise
        l20.outputs.update(cache_producers.finish_updates(cache, run))
    binding.calls.retire(handle)
    for layer in binding.layers.values():
        layer.runs.append(run)
    for publication in publications:
        publication.seal()


def _execute(binding, values, handle, tasks):
    l20, l24, l25 = binding.layers.values()
    source = l20_program.prepare_publication(l20, l20.indexed, values[20], shared=True)
    selection = l20_program.prepare_publication(l24, l24.indexed, values[24], source=source)
    attention.publish_pool(l25.stages["attention"])
    _submit(binding, handle, tasks, (source, selection))
    l20_program.indexed_outputs(l20, values[20])
    incoming = l20_program.resident_outputs(l20)
    pages = _compressed_pages(binding, values[20]["attention"]["table"])
    incoming.update(page_bindings=pages, page_count=PAGES)
    l24.resident_inputs = incoming
    source.verify(
        binding.worker, binding.device_ids, dict(incoming, start=values[24]["options"]["index_start"], ratio=1)
    )
    l20_program.indexed_outputs(l24, dict(values[24], incoming=incoming))
    l25.resident_inputs = l24_program.resident_outputs(l24)
    source.selection.verify(binding.worker, binding.device_ids, l25.resident_inputs)
    output_bindings(l25)
    l25.outputs["provenance"] = l25.resident_inputs["provenance"]


def _check_gm(binding):
    memories = (binding.worker.device_memory(),)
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
