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

from .....common.deployment import core_lists
from .....common.tensor_transfer import Endpoint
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
    active = [set() for _ in binding.device_ids]
    if scan_plan is not None:
        for token in range(8):
            for (child, core), rows in zip(scan_plan.sites[token], scan_plan.rows[token], strict=True):
                if rows:
                    active[child].add(core)
    pack = binding.stage_placements.get("wo_input")
    query, kv = zip(
        *(_projection_rows(sites, set(pack[c][:16]) if pack else set()) for c, sites in enumerate(active)),
        strict=True,
    )
    front = prepare_input_window(
        binding,
        inputs,
        group_ids=(3, 4, 7),
        query_cores=query,
        kv_cores=kv,
        window_rms_epsilon=1e-6 if inputs["options"]["layer"] == 25 else 1e-20,
    )
    binding.bindings.add("front", front["bindings"])
    return front


def _hc_sources(binding, front):
    """Every K1 participant has the same ordered reduction of all 24 coefficients."""
    hc = front["hc"]
    rows = core_lists(binding.stage_placements.get("hc_ffn"), 20)
    residual, coefficients = [], []

    def field(child, core, name):
        offset, size = FIELDS[name]
        start = hc["allocations"][child][core] + offset
        return Endpoint(start, size, child, core, binding.device_ids[child])

    for rank in range(80):
        child, block = rank % 4, rank // 4
        source = hc["cores"][child][block]
        dest = rows[child][block]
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
    rows = tuple(row + tuple(range(20, 30)) for row in front["qr_cores"])
    prepare_output_ffn(
        binding,
        inputs,
        front,
        attention.output_endpoints,
        wo_input_placement=rows,
        hc_inputs=_hc_sources(binding, front),
    )
    return bind_output_ffn(binding, projection_group=6, hc_group=5, score_group=5, local_packets=True)
