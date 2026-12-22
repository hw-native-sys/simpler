# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One resident four-reticle DSv4.1 backbone, from L0 through L39."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

from simpler.wse import SramBinding

from ...common import indexer_qw
from ...common.deployment import require_die
from ...common.fixed_global_regions import reclamation_pending
from ...layers.l0_swa import program as swa
from ...layers.l2_c2_full import program as c2_full
from ...layers.l2_c2_full.kernels.orchestration import deploy as edge
from ...layers.l2_c2_full.kernels.orchestration.backbone import prepare_front, prepare_tail
from ...layers.l2_c2_full.kernels.orchestration.deploy import _cache_sizes
from ...layers.l3_c2_reuse import program as c2_reuse
from ...layers.l3_c2_reuse.kernels.orchestration import deploy as reuse
from ...layers.l20_c1_full import program as c1_full
from ...layers.l20_c1_full.kernels.orchestration import deploy as c1
from ...layers.l24_c1_reindex import program as c1_reindex
from ...layers.l25_c1_reuse import program as c1_reuse
from ...layers.sources import layer_sources
from ...operators.retrieval.kernels.orchestration.layout import HEADER
from .launch import execute


class Step(NamedTuple):
    layer: int
    family: str
    cache: int | None
    selection: int | None


def schedule():
    """Resolve the cache and selection producers independently of the residual edge."""
    return tuple(Step(i, *layer_sources(i)) for i in range(40))


def _placements(i):
    # A cross-device group has immutable membership throughout a submission.
    # Keep WO projection on 10..29 and pack on its first 16 members. Rotate
    # six of those weight shards over 10..19, which also hold Query weights.
    row = (*range(20, 30), *(10 + (j + 3 * i) % 10 for j in range(10)), *range(10))
    return dict(wo_input=(row,) * 4, wo_projection=(row[:20],) * 4)


def _swa(layer, inputs):
    front = swa.prepare_input_window(layer, inputs, group_ids=(3, 4, 7))
    visible, sink = inputs["sliding"]
    attended = swa.attention.prepare(
        layer.worker,
        dict(query=front["outputs"]["query"], window=front["outputs"]["window"], visible=visible, sink=sink),
        device_ids=layer.device_ids,
        batch=layer.batch,
        group_id=2,
    )
    layer.stages["swa"] = attended
    layer.bindings.add("front", front["bindings"])
    layer.bindings.add("swa", attended["bindings"])
    swa.prepare_output_ffn(layer, inputs, front, attended.output_endpoints)
    swa.binding_api.bind_output_ffn(layer, projection_group=6, hc_group=5, score_group=5, local_packets=True)
    layer.bindings.seal(layer.batch, dependencies=front["dependencies"])


def _c2_reuse(layer, inputs, scan, main):
    front = prepare_front(layer, dict(inputs, compensated_wq_b=True))
    abi, batch = layer.bindings, layer.batch
    abi.bind_home(batch, main["pool"]["home_tensors"], writer_children=())
    abi.bind_operands(batch, main["pages"]["pending"].values())
    fields = dict(
        inputs["attention"], front=front, scan=scan, main_cache=main, table=main["table"], fixed_receivers=False
    )
    attended = edge.attention.prepare(batch, fields, device_ids=layer.device_ids, group_id=2, placement=None)
    layer.stages["attention"] = attended
    abi.add("attention", attended.task_args_by_device)
    prepare_tail(layer, inputs, front, attended)
    abi.seal(batch, dependencies=front["dependencies"])


class Backbone:
    """Plan a single forward pass with independent weights and private windows."""

    def __init__(self, worker, device_ids, build_dir):
        self.worker = worker
        self.devices = tuple(device_ids)
        self.root = Path(build_dir)
        self.programs = dict(
            swa=swa, c2_full=c2_full, c2_reuse=c2_reuse, c1_full=c1_full, c1_reindex=c1_reindex, c1_reuse=c1_reuse
        )
        self.built = {}
        self.steps = schedule()
        self.layers = []
        self.scans = {}
        self.caches = {}
        self.owners = ExitStack()
        self.run = None
        self.windows = tuple(
            worker.device_memory(worker_id=c).get_base_addr(coreid=k) for c in range(4) for k in range(30)
        )
        self.cursor = min(window.nbytes for window in self.windows)
        self.peak_bytes = {}

    def _check_sram(self):
        # The dynamic high-water mark includes allocator alignment. Fixed records
        # grow downward and the runtime reserve lies beyond the exposed window.
        high = {}
        for _, origin, start, size in self.worker._fixed_allocations.values():
            high[origin] = max(high.get(origin, 0), start + size)
        for i, window in enumerate(self.windows):
            device, core = divmod(i, 30)
            end = high.get(window.identity, 0)
            if end > self.cursor:
                raise MemoryError(f"Device {device} Core {core} overlaps the fixed backbone cache")
            self.peak_bytes[device, core] = end + (160 << 20) - self.cursor

    def _offsets(self, step, inputs):
        """Place long-lived fixed destinations above the ordinary frame allocator."""

        sizes = _cache_sizes(inputs) if step.family.endswith("_full") else {}
        if step.family == "c1_full":
            sizes["cand_pool"] = 2049 * 4
        if step.family in ("c1_full", "c1_reindex"):
            sizes["retrieve"] = HEADER + 513 * 4
        offsets = {}
        for name, size in sizes.items():
            self.cursor = (self.cursor - size) // 512 * 512
            if self.cursor < 0:
                raise MemoryError("backbone cache exceeds application SRAM")
            offsets[name] = self.cursor
        return offsets

    def plan(self, batch, step, sample, remote):
        if (
            len(self.layers) >= len(self.steps)
            or step != self.steps[len(self.layers)]
            or sample.options["layer"] != step.layer
        ):
            raise ValueError("backbone requires consecutive layers and their own inputs")
        root = self.root / step.family
        if step.family not in self.built:
            self.built[step.family] = self.programs[step.family].build(build_dir=root, publish_layer_output=True)
        inputs = dict(vars(sample), publish_layer_output=True, remote_expert_outputs=remote)
        if self.layers:
            previous = self.layers[-1]
            inputs["previous_layer"] = previous
            inputs["resident"] = {
                name: dict(endpoints=tuple(previous.outputs[name]), completion=previous) for name in ("x", "pre_mix")
            }
        offsets = self._offsets(step, inputs)
        layer = swa.create_binding(
            self.worker,
            built=self.built[step.family],
            build_dir=root,
            device_ids=self.devices,
            global_offset=160 << 20,
            stage_offsets=offsets,
            stage_placements=_placements(step.layer),
        )
        layer.batch = batch
        # A layer cannot claim all remaining SRAM while later layers still need their I/O.
        # Give each collective a private budget. The native layout checks the required size.
        layer.workspace_bytes_per_stage = 64 << 10
        # A failed submit can retire the SRAM batch synchronously. Cache owners
        # must outlive it until every writer permit has been settled.
        self.owners.callback(layer.calls.resources.close)
        layer.layer_contract = dict(dsv41_layer=step.layer)
        if step.family == "swa":
            _swa(layer, inputs)
        elif step.family == "c2_full":
            layer.layer_contract.update(index_cache_basis=indexer_qw.index_cache_basis(sample.options))
            placement = edge.plan_layout(sample.options, {})
            sources = edge.reserve_sources(layer, inputs, require_die(self.worker, self.devices))
            prepared = c2_full._prepare(layer, inputs, sources, placement)
            self.caches[step.layer] = prepared.producer.cache
            self.scans[step.layer] = prepared.scan
        elif step.family == "c2_reuse":
            _c2_reuse(layer, inputs, self.scans[step.selection], self.caches[step.cache].main_cache)
        elif step.family == "c1_full":
            cache_offsets = {name: offsets[name] for name in (*c1.CACHE_OFFSETS, "main_pages")}
            pool_offset = (2048 + step.layer) << 20
            sources = c1.Caches(layer, inputs, cache_offsets, pool_offset)
            prepared = c1.prepare(layer, inputs, sources=sources, offsets=cache_offsets, pool_offset=pool_offset)
            self.caches[step.layer] = prepared.cache
            self.scans[step.layer] = prepared.scan
        else:
            cache = self.caches[step.cache]
            main = cache.main_cache
            sparse = dict(main_cache=main, table=main["table"])
            if step.family == "c1_reindex":
                indexer_qw.require_index_cache_basis(cache.basis, sample.options)
                scan = self.scans[step.cache]
                fields = dict(index_cache=cache.index_cache, cand_pool=scan.outputs["cand_pool"], candidate_scan=scan)
                prepared = c1.prepare_rescan(layer, inputs, fields, sparse)
                self.scans[step.layer] = prepared.scan
            else:
                scan = self.scans[step.selection]
                sparse.update(selection_scan=scan, selection_fa=scan.outputs["selection_fa"])
                reuse.prepare(layer, dict(inputs, compensated_wq_b=True), sparse)
        swa.binding_api.output_bindings(layer)
        if step.layer in self.scans:
            scan = self.scans[step.layer]
            layer.outputs["selected_positions"] = scan.output_addresses["selected_positions"]
        self.layers.append(layer)
        self._check_sram()
        return layer


@contextmanager
def deploy(worker, samples, *, device_ids, build_dir):
    """Use one transaction for static writes and retain all owners through the readback."""
    model = Backbone(worker, device_ids, build_dir)
    batch = None
    try:
        with SramBinding(worker) as batch:
            for step, (inputs, remote) in zip(model.steps, samples, strict=True):
                model.plan(batch, step, inputs, remote)
        model.run = execute(model, batch)
        yield model
    finally:
        if batch is not None and not reclamation_pending(worker):
            try:
                batch.close()
            finally:
                # A cleanup callback can fail after the run has already retired.
                if not reclamation_pending(worker):
                    model.owners.close()
