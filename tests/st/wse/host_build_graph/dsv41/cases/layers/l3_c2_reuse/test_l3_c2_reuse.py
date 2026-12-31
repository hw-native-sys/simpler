# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check single-layer invocations with independent fixtures and completed archives."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TaskArgs, Tensor, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    assert_front_branch_independence,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as l3_golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as l3
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

# ── Execution ─────────────────────────

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _replace_tensor(root, index, value):
    copy = TaskArgs()
    for slot in range(root.tensor_count()):
        copy.add_tensor(value if slot == index else root.tensor(slot), root.tag(slot))
    return copy


def _check_reuse_entry(root, start):
    # CPU pages precede the ID slices. Both columns carry bytes in this entry.
    pages, segments = (1979, 8) if start == 1 else (2027, 32)
    l3._validate_ranges(root, start, resident=False, cross=False)
    assert (root.tensor_count(), root.scalar_count()) == (pages + 2 * segments, 0)
    for i in range(120):
        assert root.tag(80 + i) == TensorArgType.INOUT
        assert root.tag(1521 + i) == TensorArgType.INPUT
        assert root.tensor(80 + i).buffer.identity != root.tensor(1521 + i).buffer.identity
    with pytest.raises(ValueError, match="pool"):
        l3._validate_ranges(_replace_tensor(root, 360, root.tensor(401)), start, resident=False, cross=False)
    with pytest.raises(ValueError, match="count"):
        l3._validate_ranges(root, start, resident=True, cross=False)
    for slot in (pages, pages + segments):
        field = root.tensor(slot)
        words = Tensor(field.buffer, field.byte_offset, (field.shapes[0] // 4,), (1,), DataType.INT32)
        with pytest.raises(ValueError, match="UINT8"):
            l3._validate_ranges(_replace_tensor(root, slot, words), start, resident=False, cross=False)


@pytest.mark.parametrize("case", ["l3_c2_reuse_standalone", "l3_c2_reuse_standalone_128k"])
def test_independent(request, case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = make_inputs(case)
    assert inputs.incoming["cpu_fixture"] and not inputs.incoming.get("provenance")
    if case.endswith("_128k"):
        lengths = np.arange(131065, 131073)
        assert inputs.options["index_start"] == 131064 and inputs.options["index_ratio"] == 2
        np.testing.assert_array_equal(inputs.attention["visible"], (lengths[:, None] - 128 + np.arange(128)) % 256)
        for source in (inputs.attention, inputs.incoming):
            assert source["pool"].shape == (65536, 320)
            np.testing.assert_array_equal(np.sort(source["table"]), np.arange(512))
        for ids, limit in zip(inputs.incoming["ids"], lengths // 2, strict=True):
            assert len(ids) == len(np.unique(ids)) == 512 and np.all((0 <= ids) & (ids < limit))
    _run(inputs, tmp_path, st_platform, st_device_ids, requested_chip_level(request))


def run_case(case, work, *, platform, device_id, chip_level=0):
    """Produce the verified native archive for the independent or file-backed strict-chain run."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    return _run(make_inputs(case), work, platform, (device_id,), chip_level, case=case)


def _run(inputs, tmp_path, st_platform, st_device_ids, chip_level, *, case=None):
    expected = context.reference(inputs)
    work = tmp_path / "build"
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = l3.deploy_reuse(
                worker, inputs, built=l3.build_reuse(build_dir=work), build_dir=work, config=config
            )
        try:
            submit.assert_called_once()
            _check_reuse_entry(submit.call_args.args[1], inputs.options["index_start"])
            assert binding.completion.finalized and len(binding.runs) == 1
            specs = l3_golden.fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            (graph,) = (tmp_path / "capture-layer").rglob("deps.json")
            graph_evidence = assert_front_branch_independence(graph)
            tasks = json.loads(graph.read_bytes())["tasks"]
            kernels = [201, 229, 1, 14, 18, 20, 221, 226, 137, 216, 134, 26, 101, 234, 238, 244]
            blocks = [80, 120, 80, 80, 40, 32, 120, 80, 64, 120, 80, 64, 80, 80, 120, 120]
            assert [task["kernel_ids"] for task in tasks] == [[kernel, -1, -1] for kernel in kernels]
            assert [task["block_num"] for task in tasks] == blocks
            checks = l3_golden.check(actual, expected)
            failures = {name: result for name, result in checks.items() if not result["passed"]}
            if case is None:
                assert not failures, failures
                return

            # Publish only after the single Run has finalized and every logical owner has passed.
            profile, topology = direct_profile(worker, st_device_ids[0])
            evidence = dict(
                layer=3,
                case=case,
                checks=checks,
                topology=topology,
                output_names=sorted(actual),
                runs=len(binding.runs),
                source_schedule="one L2 submission after the independently accepted predecessor",
                graphs=[graph_evidence],
                capture_requested=bool(config.enable_chip_swimlane),
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            path = tmp_path / "evidence.json"
            path.write_text(json.dumps(evidence, indent=2) + "\n")
            assert not failures, failures
            checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
            manifest = export_layer(
                binding,
                Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", tmp_path / "producer")),
                layer=3,
                case=case,
                fields=specs,
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )
            evidence["native_run_id"] = manifest["run_id"]
            path.write_text(json.dumps(evidence, indent=2) + "\n")
            return evidence
        finally:
            binding.batch.close()
