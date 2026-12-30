# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Same-batch MLA and output operands for the C2 layer."""

from itertools import combinations

from .....common.tensor_transfer import Endpoint
from .....common.topology import physical_core_id, region_owner
from .....operators.hc_qa.kernels.orchestration.layout import FIELDS
from ....l0_swa.kernels.orchestration.deploy import bind_output_ffn
from ....l0_swa.program import prepare_input_window, prepare_output_ffn


def _projection_rows(active, heads):
    """Keep the 14 Query and six KV matches with the fixed FA receiver columns."""
    query_columns = (tuple(range(0, 20, 3)), tuple(range(1, 20, 3)))
    window_columns = tuple(core for core in range(20, 30) if core % 3 != 2)
    query_free, kv_free = range(2, 20, 3), range(20, 30, 3)

    def candidates():
        for a, b in combinations(query_free, 2):
            query = (*query_columns[0], a, *query_columns[1], b)
            missing = active.difference(query)
            for pair in combinations(kv_free, 2):
                cache = (*window_columns, *pair)
                copies = heads.difference(query, cache)
                # Each active Post reads a 128-byte slice of each local QB result.
                key = 128 * len(missing), 2048 * len(copies), len({8, 17, 26, 29}.difference(query, cache))
                yield key, query, (*cache, *(c for c in kv_free if c not in pair))

    _, query, kv = min(candidates())
    return query, kv


def prepare_front(binding, inputs, *, scan_plan=None):
    """Bind the actual QA, normalized X and QR replicas before the cache producers."""
    front_sites = tuple(tuple(physical_core_id(region_owner(shard, core)) for core in range(30)) for shard in range(4))
    active = set()
    if scan_plan is not None:
        active = {
            core
            for sites, rows in zip(scan_plan.sites, scan_plan.rows, strict=True)
            for (_, core), count in zip(sites, rows, strict=True)
            if count
        }
    pack = binding.stage_placements.get("wo_input")
    heads = set() if pack is None else {pack[region_owner(shard, i)] for shard in range(4) for i in range(16)}
    query, kv = zip(
        *(
            _projection_rows(
                {i for i, core in enumerate(row) if core in active}, {i for i, core in enumerate(row) if core in heads}
            )
            for row in front_sites
        ),
        strict=True,
    )
    front = prepare_input_window(
        binding,
        inputs,
        group_ids=(3, 4, 7),
        query_cores=query,
        kv_cores=kv,
    )
    binding.bindings.add("front", front["bindings"])
    return front


def _hc_sources(binding, front):
    """Every K1 participant has the same ordered reduction of all 24 coefficients."""
    hc = front["hc"]
    placement = binding.stage_placements.get("hc_ffn")
    residual, coefficients = [], []

    def field(child, core, name):
        offset, size = FIELDS[name]
        start = hc["allocations"][child][core] + offset
        return Endpoint(start, size, 0, core, binding.device_ids[0])

    for rank in range(80):
        child, block = rank % 4, rank // 4
        source = hc["cores"][child][block]
        dest = physical_core_id(region_owner(child, block), placement)
        residual.append(field(child, source, "x"))
        local = dest if dest in hc["allocations"][child] else source
        coefficients.append(field(child, local, "coefficients"))
    return dict(residual=tuple(residual), coeff=tuple(coefficients))


def prepare_tail(binding, inputs, front, attention):
    """Bind all sixteen pending FA outputs in token and half order."""
    if (
        front is not binding.stages["front"]
        or front["batch"] is not binding.batch
        or attention["batch"] is not binding.batch
    ):
        raise ValueError("the output chain requires this batch's front and attention")
    if len(attention.output_endpoints) != 16:
        raise ValueError("the output chain requires sixteen ordered FA roots")
    rows = tuple(
        core
        for shard, row in enumerate(front["qr_cores"])
        for core in (*row, *front["physical_cores"][region_owner(shard, 20) : region_owner(shard + 1, 0)])
    )
    prepare_output_ffn(
        binding,
        inputs,
        front,
        attention.output_endpoints,
        wo_input_placement=rows,
        hc_inputs=_hc_sources(binding, front),
    )
    packed = binding.stages["wo_input"]
    wo_cores = set(packed["cores"])
    local_packets = (
        len(packed["attention"]) == 16
        and not packed["remote"]
        and all(view.core in wo_cores for view in packed["attention"])
    )
    projection, hc = binding.tail_groups
    return bind_output_ffn(
        binding, projection_group=projection, hc_group=hc, score_group=hc, local_packets=local_packets
    )
