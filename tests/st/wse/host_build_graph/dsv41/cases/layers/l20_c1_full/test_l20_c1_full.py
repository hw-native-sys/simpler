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

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_layer
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    audit_layer_arguments,
    check_c1,
    collect,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import inputs as application
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def fields(binding, expected):
    specs = tail_fields(binding, expected)
    roots = [g[0] for g in LI_GROUPS]
    for name, key, owners in (
        ("selected_positions", "selected_records", roots),
        ("candidate_blocks", "candidate_blocks", roots),
        ("cand_pool", "cand_pool", list(range(120))),
        ("split_k", "split_k", list(range(8))),
        ("split_s", "split_s", list(range(8))),
        ("combined_k", "combined_k", list(range(8))),
        ("compressed_pages", "main_pages", [0]),
        ("combined_pages", "combined_pages", [0]),
        ("compressed_pool", "compressed_pool", [2**32 - 1]),
    ):
        if name in expected:
            specs[name] = dict(
                owners=owners, endpoints=binding.outputs[key][: len(owners)], storage_dtype=expected[name].dtype.str
            )
    return specs


def verify_scan(binding):
    ledger = {}
    for name in ("split_k", "split_s", "combined_k"):
        replicas = binding.outputs[name]
        assert len(replicas) == 8
        for core, ep in enumerate(replicas):
            assert ep.core == core and ep.device_id == binding.device_ids[0]
            window = binding.worker.device_memory().get_base_addr(coreid=core)
            assert window.base <= ep.address.base <= window.base + window.nbytes - ep.nbytes
        ledger[name] = [ep.address.base for ep in replicas]
    return ledger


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
            binding = program.deploy(worker, launch_inputs, built=built, config=config)
        try:
            submit.assert_called_once()
            root = submit.call_args.args[1]
            audit_layer_arguments(binding, root)
            if pool_offset is not None:
                pool = binding.outputs["compressed_pool"][0]
                assert pool.address.base - worker.device_memory().get_base_addr(memory="global").base == pool_offset
                assert binding.next_global_offset >= pool_offset + pool.nbytes
                assert root.tensor(360) == pool.address.tensor(inputs.attention["pool"].shape, program.DataType.UINT8)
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
                    retrieve=verify_scan(binding),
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


@pytest.mark.parametrize("pool_offset", [None, 16 << 20], ids=["default-offset", "explicit-offset"])
def test_single_device_l20(pool_offset, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_case("l20_c1_full", tmp_path, platform=st_platform, device_id=st_device_ids[0], pool_offset=pool_offset)


def test_single_device_combine(tmp_path, st_platform, st_device_ids, monkeypatch):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (  # noqa: PLC0415
        evaluate_recipes,
        layer_outputs,
        recipes_moe_tail,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.golden import (  # noqa: PLC0415
        nrms,
        remote_expert_outputs,
        x_shards,
    )

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sample = golden.make_inputs("l20_c1_full")
    reference = evaluate_recipes(sample, wse_mhc=True)
    remote = remote_expert_outputs(sample, reference)
    expected_x = recipes_moe_tail(sample, reference, remote_outputs=remote)["layer_output"]
    expected_pre_mix = reference["ffn_coeff"][:, :4]
    inputs = dict(vars(sample), publish_layer_output=True, remote_expert_outputs=remote)
    build_dir = tmp_path / "build"
    from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program as chain  # noqa: PLC0415

    built = chain.build(build_dir=build_dir, single=True)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = chain.deploy(worker, {20: inputs}, built=built, build_dir=build_dir, config=config)
        try:
            submit.assert_called_once()
            expected = layer_outputs(sample, reference)
            verify_candidate_pool(binding.layers[20])
            for name, key in (("candidate_blocks", "candidate_blocks"), ("selected_records", "selected_positions")):
                for ep, header in zip(binding.outputs[name], expected[key], strict=True):
                    np.testing.assert_array_equal(read(worker, ep, "u1", header.shape), header)
            x = np.stack([read(worker, ep, "bf16", (8, 4, 64)) for ep in binding.outputs["x"]]).reshape(80, 32, 64)
            pre_mix = np.stack([read(worker, ep, "<f4", (8, 4)) for ep in binding.outputs["pre_mix"]])
            assert nrms(x, x_shards(expected_x)) <= 0.008
            np.testing.assert_array_equal(pre_mix, np.broadcast_to(pre_mix[0], pre_mix.shape))
            np.testing.assert_allclose(pre_mix[0], expected_pre_mix, atol=0.002, rtol=0.012)
            assert nrms(pre_mix[0], expected_pre_mix) <= 0.008
        finally:
            binding.batch.close()
