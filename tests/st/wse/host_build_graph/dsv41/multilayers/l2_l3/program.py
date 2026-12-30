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

from ...layers.l2_c2_full import program as full
from ...layers.l3_c2_reuse import program as reuse

# ── Resource Planning ─────────────────


def _hold_selection(producer):
    """All selection allocations belong to the one live batch through reader readback."""
    for name, count in (("Cache.main_pages", 4), ("C2.root", 8), ("C2.fa", 80)):
        if len(producer.roots[name]) != count:
            raise ValueError(f"{name} requires {count} live allocations")
    producer.scan_producer.require_live()


# ── Request Preparation ───────────────


def _prepare_inputs(inputs):
    values, successor = (inputs[i] if isinstance(inputs[i], dict) else vars(inputs[i]) for i in (2, 3))
    if values["options"]["layer"] != 2 or successor["options"]["layer"] != 3:
        raise ValueError("expected the L2 to L3 resident pair")
    placement, _, basis = full.plan_layout(values)
    return values, successor, placement, basis


# ── Execution ─────────────────────────


def deploy(worker, inputs, *, built, build_dir, device_ids, config, accept):
    """Run Full and Reuse on one Worker. Close the returned binding after final readback."""
    values, successor, placement, basis = _prepare_inputs(inputs)

    def layer(program, number, offset):
        binding = program.create_binding(
            worker,
            built=built[number],
            build_dir=Path(build_dir) / f"l{number}",
            device_ids=device_ids,
            config=config,
            global_offset=offset,
        )
        binding.layer_contract = dict(dsv41_layer=number)
        if config.output_prefix:
            binding.config.output_prefix = f"{config.output_prefix}-l{number}-layer"
        return binding

    producer = layer(full, 2, 160 << 20)
    producer.layer_contract["index_cache_basis"] = basis
    full.check_pool(worker, values, replacing=True)
    batch = SramBinding(worker)
    active = producer
    try:
        with batch:
            prepared, registration = full.plan(batch, producer, values, placement)
            prepared.paired = True
            _hold_selection(producer)
            reader = layer(reuse, 3, producer.next_global_offset)
            reader.batch = batch
            tasks = reuse.prepare_c2(reader, successor, scan=prepared.scan, main=prepared.main)
            handle = reuse.register_c2(reader, tasks)

        session = full.activate(producer, prepared, registration)
        session.launch()  # Waits for Full and settles cache updates before retirement.
        session.close()

        manifest = accept(producer)
        prepared.exported = full.require_acceptance(producer, manifest)
        _hold_selection(producer)
        active = reader
        reuse.submit_reuse(reader, tasks, handle)
    except BaseException:
        active.abort()
        raise
    return Binding(batch, {2: producer, 3: reader})


# ── Results ───────────────────────────


@dataclass
class Binding:
    batch: SramBinding
    layers: dict

    def close(self):
        self.batch.close()
