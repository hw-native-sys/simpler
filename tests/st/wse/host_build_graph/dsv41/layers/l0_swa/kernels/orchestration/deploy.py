# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pending operand binding for the shared L0 input and output subgraphs."""

from .....common.deployment import core_lists
from .....common.workspace import allocate_workspaces
from .....operators.ffn import program as ffn
from .....operators.gate import program as gate
from .....operators.hc_ffn import program as hc_ffn
from .....operators.wo_input import program as wo_input
from .....operators.wo_projection import program as wo

FRONT_GROUPS = (2, 4, 7)


def index_projection(inputs):
    opts = inputs["options"]
    _, _, ww, wk, wg, gamma, state, cs = inputs["index"]["operands"]
    return dict(
        ww=ww,
        wk=wk,
        wg=wg,
        gamma=gamma,
        state=state,
        cs=cs,
        qweights=inputs["index"]["qweights"],
        start=opts["index_start"],
    )


def validate_stage_placements(stage_placements):
    """Normalize per-child output layouts before any operator writes SRAM."""
    counts = {"wo_input": 30, "wo_projection": 20, "hc_ffn": 20, "gate": 30, "ffn": 30}
    rows = {}
    if stage_placements is None:
        return rows
    if not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary")
    for name, placement in stage_placements.items():
        if name not in counts:
            raise ValueError(f"unsupported output stage placement: {name}")
        if placement is None:
            raise ValueError(f"{name} requires explicit placement rows")
        rows[name] = core_lists(placement, counts[name])
    return rows


def output_bindings(binding, *, observe_dispatch=False):
    result = gate.output_bindings(binding.worker, binding.stages["gate"], observe_dispatch=observe_dispatch)
    result.update(ffn.resident_outputs(binding.stages["ffn"]))
    if "front" in binding.stages:
        source = binding.stages["front"].outputs["window"]
        result["window"] = tuple(source[owner] for owner in sorted(source))
    binding.outputs.update(result)
    return binding.outputs


def bind_output_ffn(binding, *, projection_group=5, hc_group=6, score_group=3, local_packets=False):
    """Bind the shared tail stages without encoding or uploading Host payloads."""
    stages = binding.stages
    allocate_workspaces(
        binding.batch, stages["wo_input"], stages["hc_ffn"], bytes_per_stage=binding.workspace_bytes_per_stage
    )
    binding.bindings.add("wo_input", wo_input.arguments(stages["wo_input"], group_id=0, local_packets=local_packets))
    binding.bindings.add("wo", wo.arguments(stages["wo_projection"], group_id=projection_group))
    # Gate and FFN share the full-die Group with the MLA broadcasts.
    for name, module, groups in (
        ("hc_ffn", hc_ffn, dict(group_id=hc_group)),
        ("gate", gate, dict(group_ids=(score_group, FRONT_GROUPS[1]))),
        ("ffn", ffn, dict(group_ids=(FRONT_GROUPS[1],))),
    ):
        binding.bindings.add(
            name,
            [module.arguments(stages[name], child, **groups) for child in range(4)],
        )
    return stages["ffn"]


def prepare(binding):
    """Bind one complete layer from the children's prepared native resources."""
    stages = binding.stages
    binding.bindings.add("front", stages["front"]["bindings"])
    binding.bindings.add("swa", stages["swa"]["bindings"])
    bind_output_ffn(binding)
    return binding
