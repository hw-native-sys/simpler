# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full layer comparison and native public build/deploy entry."""

from ....common.deployment import EXPERT_UP, FA_GROUPS, balanced_expert_placement
from ....layers.l25_c1_reuse.program import build
from ....layers.l25_c1_reuse.program import deploy as deploy_component
from ...common.layer_outputs import assemble, validate_c1_layout
from .. import context
from ..context_selection import cpu_inputs
from . import golden

INTERFACE_VERSION = 2
cases = ("l25_c1_reuse", "l25_c1_reuse_128k", "l25_c1_reuse_standalone", "l25_c1_reuse_standalone_128k")
final_checks = {golden.PRECISION_CHECK: golden.check_precision}
__all__ = ["build", "deploy", "example", "cases", "final_checks"]


def deploy(worker, inputs, *, reference_dir, **kwargs):
    reference = golden.save_device_reference(cpu_inputs(inputs), reference_dir)
    binding = deploy_component(worker, inputs, observe_dispatch=True, **kwargs)
    binding.layer_contract["final_references"] = {"window": reference}
    return binding


def example(case, run, compare):
    inputs = context.make_inputs(25, case)
    for output in run(inputs).values():
        compare(output, final_check=golden.PRECISION_CHECK)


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
    experts = balanced_expert_placement(devices)
    if len({device // len(devices) for device in devices}) != 1:
        raise ValueError("L25 devices must share one GM domain")
    windows = []
    for rank in owners["window"]:
        child, core = divmod(rank, 30)
        windows.append((child, core, devices[child]))
    placement = {"window": windows}
    for name, ranks in owners.items():
        if name in ("selected", "weights"):
            placement[name] = [(rank % 4, rank // 4, devices[rank % 4]) for rank in ranks]
        elif name != "window":
            placement[name] = [experts[rank] for rank in ranks]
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
    errors, _ = final_checks[golden.PRECISION_CHECK](case, views, comparisons=comparisons, exported=expected)
    if bool(errors) != any(not result["passed"] for result in comparisons.values()):
        raise ValueError("L25 per-output verdict differs from the final check")
    return comparisons
