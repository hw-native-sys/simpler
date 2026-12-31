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
from simpler.task_interface import TaskArgs, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import device_id, placement_override
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    validate_root_budget,
)
from tests.st.wse.host_build_graph.dsv41.operators.indexer_head_weights import program as weights
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q import program as query

from . import bound_producers, program


@dataclass
class Binding:
    batch: SramBinding
    args: TaskArgs
    producer: object
    q_binding: object
    weight_binding: object
    k_binding: object
    image: key.CacheGeneration = field(init=False, repr=False)
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        fields = () if self.producer is None else tuple(self.producer.outputs.items())
        return (
            id(self.batch),
            id(self.image),
            id(self.producer),
            id(self.q_binding),
            id(self.weight_binding),
            id(self.k_binding),
            fields,
            tuple((self.args.tensor(i), self.args.tag(i)) for i in range(self.args.tensor_count())),
            tuple(self.args.scalar(i) for i in range(self.args.scalar_count())),
        )

    def __post_init__(self):
        # Only immutable inputs and per-receiver segment indices survive replay unchanged.
        regions = []
        for slot in range(self.args.tensor_count()):
            if self.args.tag(slot) == TensorArgType.INPUT:
                start, size = native_span(self.args.tensor(slot))
                regions.append(key.Region(f"LI input {slot}", (start,), size))
        self.image = key.CacheGeneration(self.batch.worker, regions, batch=self.batch)
        self.batch.callback(self.image.close)
        self.original = self._signature()

    def validate(self):
        self.image.require(self.batch.worker, 0, batch=self.batch)
        if self.original != self._signature():
            raise ValueError("LI changed its issued stages or source outputs")


def deploy(worker, inputs, *, device_ids, q_placement=None, k_placement=None, fixture_rows=None):
    program.require_available(worker)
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
        q = query.prepare_packet(
            batch, q_args, device_ids=devices, placement=q_placement, qa=producer.qa if bound else None
        )
        w = weights.prepare_in_graph(
            worker, w_args, batch=batch, device_ids=devices, norm_operands=producer.norm if bound else None
        )
        k = key.prepare_pipeline(batch, k_args, device_ids=devices, placement=k_placement)
        # QR delivery follows the QA task only for resident input. W and K have independent sources.
        args = TaskArgs()
        stages = [producer.qa.args] if bound else []
        stages.extend((q.args, w.args))
        stages.append(k.arguments)
        if k.delivery is not None:
            stages.append(k.delivery.arguments[0])
        for stage in stages:
            for slot in range(stage.tensor_count()):
                args.add_tensor(stage.tensor(slot), stage.tag(slot))
        args.add_scalar(int(bound))
        args.add_scalar(int(k.delivery is not None))
        for stage in stages:
            for slot in range(stage.scalar_count()):
                args.add_scalar(stage.scalar(slot))
        validate_root_budget(args)
        binding = Binding(batch, args, producer, q, w, k)
    return binding


def outputs(binding):
    q = binding.q_binding
    first = q.inputs["plan"].li_receivers[0][0]
    return {
        "chain_q_records": (q.fields[first, "records"],),
        "chain_weights": (binding.weight_binding.weight,),
        **{"k_pipeline_" + name: (endpoint,) for name, endpoint in binding.k_binding.outputs.items()},
    }
