# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Plan both C2 layers in one batch and fence L3 on the accepted L2 result."""

from dataclasses import dataclass
from pathlib import Path

from simpler.wse import SramBinding

from ...layers.l0_swa.program import create_binding
from ...layers.l2_c2_full import program as full
from ...layers.l2_c2_full.kernels.orchestration.publication import require_acceptance
from ...layers.l3_c2_reuse import program as reuse
from ...layers.retirement import deployment


@dataclass
class Binding:
    batch: SramBinding
    layers: dict

    def close(self):
        self.batch.close()


def deploy(worker, inputs, *, built, build_dir, device_ids, config, accept):
    values, successor = (inputs[i] if isinstance(inputs[i], dict) else vars(inputs[i]) for i in (2, 3))
    options = values["options"]
    if options["layer"] != 2 or successor["options"]["layer"] != 3:
        raise ValueError("expected the L2 to L3 resident pair")
    placement, _, basis = full.plan_layout(values)

    def layer(number, offset):
        binding = create_binding(
            worker,
            built=built[number],
            build_dir=Path(build_dir) / f"l{number}",
            device_ids=device_ids,
            config=config,
            global_offset=offset,
        )
        binding.workspace_bytes_per_stage = 64 << 10
        binding.layer_contract = dict(dsv41_layer=number)
        if config.output_prefix:
            binding.capture_prefix = f"{config.output_prefix}-l{number}"
        return binding

    producer = layer(2, 160 << 20)
    producer.layer_contract["index_cache_basis"] = basis
    memories = full.admit_pool(producer, values)
    with deployment(producer):
        with SramBinding(worker) as batch:
            prepared, registration = full.plan(batch, producer, values, placement, memories)
            reader = layer(3, producer.next_global_offset)
            reader.batch = batch
            main = prepared.producer.cache.main_cache
            tasks = reuse.planner.prepare_c2(reader, successor, prepared.scan, main)
            handle = reuse.register_layer(reader, tasks, reuse.ORCHESTRATION)
        session = full.activate(producer, prepared, registration)
        session.launch()
        session.close()
        # Consume the receipt exactly once, keeping Scan and cache ownership in this batch.
        prepared.exported = require_acceptance(producer, accept(producer))
        reuse.submit_reuse(reader, tasks, handle)
        return Binding(batch, {2: producer, 3: reader})
