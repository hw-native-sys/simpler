# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Plan the complete LI source, projection and packet graph in one SRAM batch."""

from dataclasses import dataclass, field

import numpy as np
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.common import indexer_runtime
from tests.st.wse.host_build_graph.dsv41.common.topology import (
    CORES,
    device_id,
    physical_core_id,
    placement_override,
)
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration import deploy as key
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration import deploy as query
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration import deploy as weights

from . import bound_producers


@dataclass
class Binding:
    root: object
    producer: object
    q_binding: object
    weight_binding: object
    k_binding: object
    frames: tuple
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        fields = () if self.producer is None else tuple(self.producer.outputs.items())
        return (
            id(self.root),
            id(self.producer),
            id(self.q_binding),
            id(self.weight_binding),
            id(self.k_binding),
            fields,
        )

    def __post_init__(self):
        self.original = self._signature()

    @property
    def worker(self):
        return self.root.batch.worker

    def validate(self):
        if self.original != self._signature():
            raise ValueError("LI changed its issued stages or source outputs")
        if self.producer is not None:
            self.producer.image.require(self.worker, 0)
        for stage in (self.q_binding, self.weight_binding, self.k_binding):
            stage.validate()


def _frames(batch, q, w, k):
    records = list(q.allocations)
    for item in records:
        item = dict(item)
        item.update(stage="q", field="arena", device_id=item["device"])
        yield item

    def entry(name, owner, field, ep):
        base = batch.worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core)
        return dict(
            stage=name,
            owner=owner,
            field=field,
            child=ep.child,
            core=ep.core,
            device_id=ep.device_id,
            offset=ep.address.base - base.base,
            bytes=ep.nbytes,
        )

    for rank, ep in enumerate(w.allocations):
        yield entry("weights", rank, "arena", ep)
    for (rank, name), ep in k.fields.items():
        yield entry("k", k.members[rank], name, ep)


def deploy(worker, inputs, *, device_ids, q_placement=None, k_placement=None, fixture_rows=None):
    device = device_id(worker, device_ids)
    devices = (device,)
    q_placement = placement_override(q_placement)
    k_placement = placement_override(k_placement)
    fixture_rows = placement_override(fixture_rows)
    with SramBinding(worker) as batch:
        bound = inputs["case"] == "li_chain_bound"
        producer = bound_producers.prepare(batch, inputs, device_ids=devices, placement=fixture_rows) if bound else None
        q_args = dict(inputs["q_inputs"])
        w_args = dict(mode="projection_pipeline", fixtures=inputs["weight_inputs"], kernel_id=2, resident_cores=80)
        k_args = dict(inputs["k_inputs"], kernel_id=3, gather_kernel_id=1, resident_cores=80)
        if producer is not None:
            q_args["sources"] = q_args["sources"].copy()
            size = q_args["plan"].exchanges()[0].source_bytes
            q_args["sources"][:, 64 : 64 + size] = 0xA5
            q_args["qr_source"] = producer.qr_source
            w_args["fixtures"] = [dict(part, x=np.full_like(part["x"], 0x3F80)) for part in w_args["fixtures"]]
            k_args.update(x=np.full_like(k_args["x"], 0x3F80), latent_source=producer.latent)
        q = query.prepare_packet(batch, q_args, device_ids=devices, placement=q_placement)
        w = weights.prepare(
            worker, w_args, batch=batch, device_ids=devices, norm_operands=producer.norm if bound else None
        )
        k = key.prepare(batch, k_args, device_ids=devices, placement=k_placement)
        stages = q.stages()
        stages.update(
            qa=(qa_norm.arguments(producer.qa, 0),) if bound else indexer_runtime.empty(1),
            weights=w.arguments,
            deliver=indexer_runtime.arguments(k.delivery, 1),
            key=indexer_runtime.local(k.arguments, 1),
        )
        kernels = dict(q=0, exchange=1, weights=2, k=3)
        if bound:
            kernels["qa"] = qa_norm.KERNEL_ID
        images = (q.image, w.image, k.image)
        if bound:
            images += (producer.image,)
        cores = tuple(
            dict.fromkeys(
                physical_core_id(o, layout)
                for layout in (None, q_placement, k_placement, fixture_rows)
                for o in range(CORES)
            )
        )
        root = indexer_runtime.Root(batch, device, stages, kernels, images=images, core_ids=cores, children=(0,))
        binding = Binding(root, producer, q, w, k, tuple(_frames(batch, q, w, k)))
    return binding


def outputs(binding):
    q = binding.q_binding
    first = q.inputs["plan"].li_receivers[0][0]
    return {
        "chain_q_records": (q.fields[first, "records"],),
        "chain_weights": (binding.weight_binding.weight,),
        **{"k_pipeline_" + name: (endpoint,) for name, endpoint in binding.k_binding.outputs.items()},
    }
