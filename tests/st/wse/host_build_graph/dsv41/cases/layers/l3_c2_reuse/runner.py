# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Complete original layer cases and actual output export for successors."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import (
    tail_fields,
)
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    LI_GROUPS,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)

from ...common.graph_dependencies import assert_front_branch_independence
from ...common.layer_outputs import collect
from ...common.native_predecessor import direct_profile, export_layer, target_fingerprint
from .. import context
from . import application, golden


def fields(binding, expected):
    """List every original terminal owner, preserving its golden owner order."""
    specs = tail_fields(binding, expected)
    for name in set(expected) - set(specs):
        dtype = expected[name].dtype.str
        if name == "selected_positions":
            owners = [group[0] for group in LI_GROUPS]
            endpoints = tuple(binding.outputs[name][r] for r in owners)
        elif name == "c2_state":
            owners = list(range(8))
            endpoints = tuple(binding.outputs[name]["endpoints"][r] for r in owners)
        elif name in ("split_k", "split_s", "combined_k"):
            owners = list(range(8))
            endpoints = tuple(binding.outputs["index_cache"][name]["endpoints"][r] for r in owners)
        elif name in ("compressed_pages", "combined_pages"):
            cache = (
                binding.outputs["main_cache"]["pages"]
                if name == "compressed_pages"
                else (binding.outputs["index_cache"]["combined_pages"])
            )
            owners, endpoints = [0], (cache["endpoints"][0],)
        elif name == "compressed_pool":
            pool = binding.outputs["main_cache"]["pool"]
            owners = [2**32 - 1]
            endpoints = (Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0]),)
        else:
            raise ValueError(f"unmapped source terminal output: {name}")
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


def run_case(case, work, *, platform, device_id, chip_level=0):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(3, case)
    expected = context.reference(inputs)
    program = application.program
    built = program.build(build_dir=work / "build", pto_isa_root=None)
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        profile, topology = direct_profile(worker, device_id)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.enable_dep_gen = True
        config.output_prefix = str(work / "capture")
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, inputs, built=built, build_dir=work / "build", config=config)
        submit.assert_called_once()
        path = work / "capture-layer"
        graphs = [assert_front_branch_independence(doc) for doc in path.rglob("deps.json")]
        assert len(graphs) == 1
        specs = fields(binding, expected)
        actual = collect(worker, binding, expected, specs=specs)
        checks = golden.check(actual, expected)
        failures = {name: value for name, value in checks.items() if not value["passed"]}
        evidence = dict(
            layer=inputs.options["layer"],
            case=case,
            checks=checks,
            topology=topology,
            output_names=sorted(actual),
            runs=len(binding.runs),
            source_schedule="one L2 submission after the independently accepted predecessor",
            graphs=graphs,
            capture_requested=bool(config.enable_chip_swimlane),
            chip_swimlane_level=int(config.enable_chip_swimlane),
        )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        if failures:
            raise AssertionError(json.dumps(failures, indent=2))
        checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
        export_root = Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", work / "producer"))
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
        evidence["native_run_id"] = manifest["run_id"]
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return evidence
