# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L25 CPU reference for the live L20/L24 handoff and four expert slots."""

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    bind_selection,
    private_window_and_cache,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.inputs import make_inputs as source_inputs

from ...common.test_support.inputs import EXPERT_UP, FA_GROUPS, expert_owners, interleaved_owner, physical_core_id
from ...common.test_support.layer_outputs import assemble, validate_c1_layout


def make_inputs(case):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 25

    base, cache, incoming = private_window_and_cache(inp, layer=25, cache_layer=20)
    bind_selection(inp, base, cache, incoming, id_layer=24)
    # The input factory already quantized the rows that other ranks request
    # with the round-up MX rule of production routing (``ep_mx``).
    return inp


cases = ("l25_c1_reuse", "l25_c1_reuse_128k", "l25_c1_reuse_standalone", "l25_c1_reuse_standalone_128k")


def output_owners(capacity):
    """Logical block order of each public L25 endpoint tuple."""
    owners = dict(
        window=sorted(rank for group in FA_GROUPS for rank in group), selected=list(range(8)), weights=list(range(8))
    )
    for slot, members in enumerate(EXPERT_UP):
        for field in ("count", "expert_input_q", "expert_input_s"):
            owners[f"slot{slot}_{field}"] = list(members)
        root = [members[0]]
        owners[f"slot{slot}_result"] = root
        if slot == 3:
            continue
        owners[f"slot{slot}_map"] = root
        for row in range(capacity):
            owners[f"slot{slot}_index_{row}"] = root
            owners[f"slot{slot}_weight_{row}"] = root
    return owners


def output_placement(owners, devices):
    """Selection follows the HC source shards. Dispatch and Down outputs follow expert placement."""
    if len(devices) != 1:
        raise ValueError("L25 requires one Device")
    experts = expert_owners()
    windows = []
    for rank in owners["window"]:
        windows.append((0, physical_core_id(rank), devices[0]))
    placement = {"window": windows}
    for name, ranks in owners.items():
        if name in ("selected", "weights"):
            placement[name] = [(0, physical_core_id(interleaved_owner(rank)), devices[0]) for rank in ranks]
        elif name != "window":
            placement[name] = [(0, experts[rank], devices[0]) for rank in ranks]
    return placement


def validate_records(records, expected, devices):
    """Match the archived readback against the independently bound producer views."""
    owners = output_owners(expected["slot3_expert_input_q"].shape[1])
    placement = output_placement(owners, devices)
    if records.keys() != owners.keys() or expected.keys() != owners.keys():
        raise ValueError("L25 output names differ from the declared layout")
    physical = {}
    for name, ranks in owners.items():
        output = records[name]
        value = expected[name]
        dtype = "bf16" if name.endswith("_result") else value.dtype.str
        validate_c1_layout(name, output, value, dtype, physical)
        if output["reference"] != f"reference/{name}.npy" or len(value) != len(ranks):
            raise ValueError(f"{name}: invalid L25 reference or replica count")
        for rank, location, entry in zip(ranks, placement[name], output["owners"], strict=True):
            if (entry["child"], entry["core"], entry["device_id"]) != location or entry["owner"] != rank:
                raise ValueError(f"{name}[{rank}]: L25 physical owner differs")
            if (
                entry["file"] != f"actual/{name}-{rank}.bin"
                or entry["shape"] != list(value.shape[1:])
                or entry["storage_dtype"] != dtype
                or entry["address_space"] != "sram"
            ):
                raise ValueError(f"{name}[{rank}]: L25 physical output binding differs")


def compare_outputs(case, actual, expected, owners, references):
    """Run the same bound final check on live and exported L25 observations."""
    if case not in cases or set(references) != {"window"}:
        raise ValueError("L25 requires the original case and its bound window reference")
    if owners != output_owners(expected["slot3_expert_input_q"].shape[1]):
        raise ValueError("L25 logical output ownership differs")
    views = assemble(actual, owners, references)
    comparisons = {}
    from . import golden  # noqa: PLC0415

    errors, _ = golden.check_precision(case, views, comparisons=comparisons, exported=expected)
    if bool(errors) != any(not result["passed"] for result in comparisons.values()):
        raise ValueError("L25 per-output verdict differs from the final check")
    return comparisons
