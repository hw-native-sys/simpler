# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_layer
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    collect,
    tail_fields,
    verify_c1_fetch,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import same_span, tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import inputs as application
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.inputs import compare_outputs
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse import program
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse.program import build

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def deploy(worker, inputs, *, reference_dir, build_dir, **kwargs):
    reference = golden.save_device_reference(context.cpu_inputs(inputs), reference_dir)
    binding = program.deploy(worker, inputs, **kwargs)
    binding.layer_contract["final_references"] = {"window": reference}
    return binding


def fields(binding, expected):
    owners = application.output_owners(16)
    if binding.outputs.keys() - {"provenance"} != owners.keys() or expected.keys() != owners.keys():
        raise ValueError("L25 deployment and reference must include all dispatch and result views")
    for name, ranks in owners.items():
        endpoints = binding.outputs[name]
        if len(endpoints) != len(ranks) or any(not isinstance(endpoint, Endpoint) for endpoint in endpoints):
            raise ValueError(f"{name}: expected one native Endpoint per logical owner")
    placement = application.output_placement(owners, binding.device_ids)
    specs = tail_fields(binding, expected)
    windows = dict(zip(owners["window"], binding.outputs["window"], strict=True))
    specs["window"]["endpoints"] = tuple(windows[rank] for rank in owners["window"])
    memories = [binding.worker.device_memory(worker_id=child) for child in range(len(binding.device_ids))]
    for name, spec in specs.items():
        if spec["owners"] != owners[name]:
            raise ValueError(f"{name}: L25 producer owners differ")
        layout = []
        for rank, location, source, actual in zip(
            owners[name], placement[name], spec["endpoints"], binding.outputs[name], strict=True
        ):
            child, core, _ = location
            window = memories[child].get_base_addr(coreid=core)
            verified = tensor_endpoint(actual.tensor(), memories[child], child=child, core=core, device_id=location[2])
            value = expected[name]
            nbytes = value[0].size * (2 if spec["storage_dtype"] == "bf16" else value.itemsize)
            offset = actual.address.base - window.base
            if (
                (actual.child, actual.core, actual.device_id) != location
                or not same_span(source, actual)
                or verified.address.base != source.address.base
                or source.address.identity != window.identity
                and name != "window"
                or actual.nbytes != nbytes
                or offset < 0
                or nbytes > window.nbytes - offset
            ):
                raise ValueError(f"{name}[{rank}]: L25 output differs from its producer SRAM binding")
            layout.append(
                dict(
                    address=source.address.base,
                    base=window.base,
                    size=window.nbytes,
                    identity=repr(source.address.identity),
                    window_identity=repr(window.identity),
                )
            )
        spec.update(layout=layout)
    for name, reference in binding.layer_contract["final_references"].items():
        specs[name]["final_reference"] = reference
    return specs


def run_with_worker(worker, case, work, *, chip_level=0, built=None, config=None, device_ids=None):
    """Run exactly one original case on the caller's exclusively owned Worker."""
    work = Path(work)
    run_root = Path(os.environ["DSV41_RUN_ROOT"]).resolve()
    export_root = Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", run_root / "layers" / case / "run")).resolve()
    if export_root.exists():
        raise ValueError("native predecessor output directory must be fresh")
    if work.resolve().is_relative_to(export_root):
        raise ValueError("layer work files must stay outside the fresh native predecessor output directory")
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(25, case)
    built = build(build_dir=work / "build") if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
        binding = deploy(
            worker,
            inputs,
            reference_dir=work,
            built=built,
            build_dir=work / "build",
            config=config,
            device_ids=device_ids,
        )
    try:
        submit.assert_called_once()
        sync_checked = check_layer(binding, 25)
        references = binding.layer_contract["final_references"]
        expected = golden.load_device_reference(references["window"])
        specs = fields(binding, expected)
        actual = collect(worker, binding, expected, specs=specs)
        checks = compare_outputs(
            case, actual, expected, {name: spec["owners"] for name, spec in specs.items()}, references
        )
        fetch_count = verify_c1_fetch(binding, 25, None, inputs.incoming["pool"], inputs.incoming["table"])
        evidence = dict(
            verified_fetches=fetch_count,
            case=case,
            sync_checked=sync_checked,
            layer=inputs.options["layer"],
            chip_swimlane_level=int(config.enable_chip_swimlane),
            checks=checks,
            final_references=references,
            source_outputs=sorted(actual),
            runs=len(binding.runs),
            next_global_offset=binding.next_global_offset,
        )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        failed = {name: result for name, result in checks.items() if not result["passed"]}
        if failed:
            raise AssertionError(json.dumps(failed, indent=2))
        assert binding.completion.finalized and binding.runs == (binding.completion,)
        (device,) = binding.device_ids
        profile, topology = direct_profile(worker, device)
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
    except BaseException:
        binding.close()
        raise


def test_standalone(tmp_path, st_device_ids, st_platform, monkeypatch):
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding, *_ = run_with_worker(worker, "l25_c1_reuse_standalone", tmp_path / "work", device_ids=st_device_ids)
        binding.close()
