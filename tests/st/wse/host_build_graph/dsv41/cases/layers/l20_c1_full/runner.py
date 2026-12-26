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
from unittest.mock import patch

from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import (
    audit_layer_arguments,
    check_c1,
    collect,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program

from ....common.deployment import LI_GROUPS
from ....common.tensor_transfer import Endpoint
from ...common.layer_outputs import (
    tail_fields,
)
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


def run_case(case, work, *, platform, device_id, chip_level=0, pool_offset=None):
    """Run one layer and export its verified outputs when a run root is set."""
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(20, case)
    expected = context.reference(inputs)
    expected["cand_pool"] = application.candidate_pool(expected["candidate_blocks"])
    config = CallConfig()
    config.enable_dep_gen = True
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(work / "capture")
    built = program.build(build_dir=work / "build")
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        launch_inputs = inputs
        if pool_offset is not None:
            launch_inputs = dict(vars(inputs), attention=dict(inputs.attention, pool_offset=pool_offset))
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, launch_inputs, built=built, build_dir=work / "build", config=config)
        try:
            submit.assert_called_once()
            root = submit.call_args.args[1]
            audit_layer_arguments(binding, root)
            if pool_offset is not None:
                pool = binding.outputs["main_cache"]["pool"]
                assert pool["global_offset"] == pool_offset
                assert binding.next_global_offset >= pool_offset + pool["nbytes"]
                assert root.tensor(root.tensor_count() - 1) == pool["home_tensors"][0]
            assert len(binding.runs) == 1 and binding.completion.finalized
            specs = fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            checks = check_c1(
                application, case, actual, expected, {name: spec["owners"] for name, spec in specs.items()}
            )
            assert all(check["passed"] for check in checks.values()), {
                name: check for name, check in checks.items() if not check["passed"]
            }
            calendar = json.loads((work / "capture-layer/calendar.json").read_text())
            assert sum(bool(row) for row in calendar["cores"]) == 120
            sync_checked = check_layer(binding, 20)
            evidence = dict(
                verified_fetches=verify_c1_fetch(
                    binding, 20, actual["selected_positions"], actual["compressed_pool"][0], inputs.attention["table"]
                ),
                case=case,
                sync_checked=sync_checked,
                layer=20,
                chip_swimlane_level=int(config.enable_chip_swimlane),
                functional=dict(
                    indexer=verify_indexer(binding),
                    candidate_replicas=verify_candidate_pool(binding),
                    retrieve=verify_full_scan(worker, binding.stages["retrieve"]),
                ),
                checks=checks,
                source_outputs=sorted(actual),
                runs=len(binding.runs),
                next_global_offset=binding.next_global_offset,
            )
            if base := os.environ.get("DSV41_RUN_ROOT"):
                profile, topology = direct_profile(worker, device_id)
                checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
                manifest = export_layer(
                    binding,
                    Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", Path(base) / "layers" / case / "run")),
                    layer=20,
                    case=case,
                    fields=specs,
                    expected=expected,
                    profile=profile,
                    topology=topology,
                    target=target_fingerprint(checkout),
                    provenance=inputs.incoming.get("provenance", ()),
                )
                evidence.update(native_run_id=manifest["run_id"], topology=topology)
            (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            return evidence
        finally:
            binding.batch.close()
