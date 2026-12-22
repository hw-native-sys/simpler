# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-layer invocation with native actual observations."""

import json
import os
from pathlib import Path

from simpler.task_interface import CallConfig

from ....common.deployment import LI_GROUPS
from ....common.tensor_transfer import Endpoint
from ....layers.l20_c1_full import program
from ...common.layer_outputs import (
    check_c1,
    collect,
    deploy_checked,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from ...common.native_predecessor import export_layer, target_fingerprint
from ...common.native_validation import verify_full_scan
from ...common.task_barrier import check_layer
from .. import context
from . import application


def fields(binding, expected):
    specs = tail_fields(binding, expected)
    for output in ("selected_positions",):
        if output in expected:
            owners = [g[0] for g in LI_GROUPS]
            endpoints = tuple(binding.outputs["selected_records"])
            specs[output] = dict(owners=owners, endpoints=endpoints, storage_dtype=expected[output].dtype.str)
    if "candidate_blocks" in expected:
        roots = [group[0] for group in LI_GROUPS]
        headers = binding.stages["retrieve"].output_addresses["candidate_blocks"]
        specs["candidate_blocks"] = dict(owners=roots, endpoints=tuple(headers[r] for r in roots), storage_dtype="|u1")
        specs["cand_pool"] = dict(
            owners=list(range(120)),
            endpoints=tuple(binding.outputs["cand_pool"][rank] for rank in range(120)),
            storage_dtype="|u1",
        )
    for field in ("split_k", "split_s", "combined_k"):
        if field in expected:
            cache = binding.outputs["index_cache"][field]
            specs[field] = dict(
                owners=list(range(8)), endpoints=tuple(cache["endpoints"][r] for r in range(8)), storage_dtype="|u1"
            )
    for field in ("compressed_pages", "combined_pages"):
        if field in expected:
            cache = (
                binding.outputs["main_cache"]["pages"]
                if field == "compressed_pages"
                else binding.outputs["index_cache"]["combined_pages"]
            )
            specs[field] = dict(owners=[0], endpoints=(cache["endpoints"][0],), storage_dtype="|u1")
    if "compressed_pool" in expected:
        pool = binding.outputs["main_cache"]["pool"]
        endpoint = Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0])
        specs["compressed_pool"] = dict(owners=[2**32 - 1], endpoints=(endpoint,), storage_dtype="|u1")
    return specs


def run_with_worker(
    worker,
    case,
    work,
    *,
    chip_level=0,
    built=None,
    config=None,
    pool_offset=None,
    pto_isa_root=None,
    device_ids=(0, 1, 2, 3),
):
    """Run exactly one original case on the caller's exclusively owned Worker."""
    work = Path(work)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    run_root = Path(os.environ["DSV41_RUN_ROOT"]).resolve()
    export_root = Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", run_root / "layers" / case / "run")).resolve()
    if export_root.exists():
        raise ValueError("native predecessor output directory must be fresh")
    if work.resolve().is_relative_to(export_root):
        raise ValueError("layer work files must stay outside the fresh native predecessor output directory")
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(20, case)
    if pool_offset is not None:
        inputs.attention["pool_offset"] = pool_offset
    expected = context.reference(inputs)
    expected["cand_pool"] = application.candidate_pool(expected["candidate_blocks"])
    built = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root) if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    binding = deploy_checked(
        program.deploy,
        worker,
        inputs,
        built=built,
        build_dir=work / "build",
        config=config,
        pto_isa_root=pto_isa_root,
        device_ids=device_ids,
    )
    sync_checked = check_layer(binding, 20)
    specs = fields(binding, expected)
    actual = collect(worker, binding, expected, specs=specs)
    checks = check_c1(application, case, actual, expected, {name: spec["owners"] for name, spec in specs.items()})
    functional = dict(
        indexer=verify_indexer(binding),
        candidate_replicas=verify_candidate_pool(binding),
        retrieve=verify_full_scan(worker, binding.stages["retrieve"]),
    )
    fetch_count = verify_c1_fetch(
        binding, 20, actual["selected_positions"], actual["compressed_pool"][0], inputs.attention["table"]
    )
    evidence = dict(
        verified_fetches=fetch_count,
        case=case,
        sync_checked=sync_checked,
        layer=inputs.options["layer"],
        chip_swimlane_level=int(config.enable_chip_swimlane),
        functional=functional,
        checks=checks,
        source_outputs=sorted(actual),
        runs=len(binding.runs),
        next_global_offset=binding.next_global_offset,
    )
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    failed = {name: result for name, result in checks.items() if not result["passed"]}
    if failed:
        raise AssertionError(json.dumps(failed, indent=2))
    assert binding.completion.finalized and binding.calls.completed == (binding.completion,)
    topology = []
    for child, device in enumerate(binding.device_ids):
        memory = worker.device_memory(worker_id=child)
        if memory.get_base_addr(coreid=29).nbytes <= 0:
            raise ValueError("Core29 has no application SRAM")
        try:
            memory.get_base_addr(coreid=30)
        except (ValueError, RuntimeError, IndexError):
            pass
        else:
            raise ValueError("native predecessor output requires the 30-Core runtime")
        topology.append(
            dict(device_id=device, core_count=30, pe_per_core=4, core29_accessible=True, core30_rejected=True)
        )
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / "CLAUDE.md").is_file())
    manifest = export_layer(
        binding,
        export_root,
        layer=inputs.options["layer"],
        case=case,
        fields=specs,
        expected=expected,
        profile=profile,
        topology=topology,
        target=target_fingerprint(checkout),
        provenance=inputs.incoming.get("provenance", ()),
    )
    evidence.update(native_export_root=str(export_root), native_run_id=manifest["run_id"], topology=topology)
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return binding, inputs, expected, actual, specs, evidence
