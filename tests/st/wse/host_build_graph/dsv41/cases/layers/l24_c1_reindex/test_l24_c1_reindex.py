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
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    check_c1,
    collect,
    tail_fields,
    verify_c1_fetch,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import inputs as application
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def fields(binding, expected):
    specs = tail_fields(binding, expected)
    for output in ("selected_positions",):
        if output in expected:
            owners = [g[0] for g in LI_GROUPS]
            endpoints = tuple(binding.outputs["selected_records"])
            specs[output] = dict(owners=owners, endpoints=endpoints, storage_dtype=expected[output].dtype.str)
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
    inputs = context.make_inputs(24, case)
    expected = context.reference(inputs)
    built = program.build(build_dir=work / "build") if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
        binding = program.deploy(
            worker,
            inputs,
            built=built,
            config=config,
            device_ids=device_ids,
        )
    try:
        submit.assert_called_once()
        sync_checked = check_layer(binding, 24)
        specs = fields(binding, expected)
        actual = collect(worker, binding, expected, specs=specs)
        checks = check_c1(
            application,
            case,
            actual,
            expected,
            {name: spec["owners"] for name, spec in specs.items()},
            provenance=inputs.incoming.get("provenance"),
        )
        functional = dict(
            indexer=verify_indexer(binding),
        )
        fetch_count = verify_c1_fetch(
            binding, 24, actual["selected_positions"], inputs.incoming["pool"], inputs.incoming["table"]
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
        binding, *_ = run_with_worker(worker, "l24_c1_reindex_standalone", tmp_path / "work", device_ids=st_device_ids)
        binding.close()


def test_reject_split_before_upload(tmp_path, st_device_ids, st_platform, monkeypatch):
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sample = context.make_inputs(24, "l24_c1_reindex_standalone")
    cache = sample.incoming["read_only_cache"]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "copy_to", side_effect=AssertionError("invalid split reached upload")):
            for name in ("split_s", "split_k"):
                invalid = dict(cache, **{name: cache[name][:-1]})
                sample.incoming["read_only_cache"] = invalid
                with pytest.raises(ValueError, match=f"invalid L20 {name} replica"):
                    program.prepare(worker, sample, built=None)
                assert not worker._fixed_allocations
