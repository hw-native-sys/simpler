# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check single-layer invocations against completed predecessor archives."""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect, tail_fields
from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache  # noqa: F401
from tests.st.wse.host_build_graph.dsv41.cases.layers import context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as l3_golden
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as l3

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_predecessors"),
]


def test_whole_layer(tmp_path, st_platform, st_device_ids, monkeypatch):
    case, golden = "l3_c2_reuse", l3_golden
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    expected = context.reference(inputs)
    work = tmp_path / "build"
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = l3.deploy(worker, inputs, built=l3.build(build_dir=work), build_dir=work, config=config)
        try:
            submit.assert_called_once()
            assert binding.completion.finalized and len(binding.runs) == 1
            actual = collect(worker, binding, expected, specs=tail_fields(binding, expected))
            checks = golden.check(actual, expected)
            assert all(result["passed"] for result in checks.values()), {
                name: result for name, result in checks.items() if not result["passed"]
            }
        finally:
            binding.batch.close()

    original = Path(os.environ["DSV41_RUN_ROOT"]) / "layers/l2_c2_full/run"
    if not (original / "native-layer.json").is_file():
        original /= "l2_c2_full"
    manifest = json.loads((original / "native-layer.json").read_text())
    for fault in (
        "missing-native",
        "failed-precision",
        "empty-evidence",
        "missing-field",
        "missing-index-basis",
        "wrong-index-basis",
        "wrong-case",
        "wrong-layer",
        "wrong-root",
        "extra-observation",
    ):
        root = tmp_path / fault
        predecessor = root / "layers/l2_c2_full/run"
        shutil.copytree(original, predecessor, copy_function=os.link)
        path = predecessor / "native-layer.json"
        path.unlink()
        invalid = json.loads(json.dumps(manifest))
        if fault == "failed-precision":
            next(iter(invalid["comparisons"].values()))["passed"] = False
        elif fault == "empty-evidence":
            invalid["outputs"], invalid["comparisons"] = {}, {}
        elif fault == "missing-index-basis":
            del invalid["index_cache_basis"]
        elif fault == "wrong-index-basis":
            invalid["index_cache_basis"] = "different"
        elif fault == "missing-field":
            for field in ("slot1_result", "slot0_weight_0"):
                del invalid["outputs"][field], invalid["comparisons"][field]
        elif fault == "wrong-case":
            invalid["case"] = "with_engram"
        elif fault == "wrong-layer":
            invalid["layer"] = 14
            invalid["case"] = "with_engram"
        elif fault == "wrong-root":
            root_owner = invalid["outputs"]["selected_positions"]["owners"][0]
            root_owner["core"] = (root_owner["core"] + 1) % 144
        elif fault == "extra-observation":
            (predecessor / "actual/engram_y-0.bin").write_bytes(bytes(4096))
        if fault != "missing-native":
            path.write_text(json.dumps(invalid))
        with monkeypatch.context() as environment:
            environment.setenv("DSV41_RUN_ROOT", str(root))
            with pytest.raises(ValueError, match="native predecessor"):
                golden.make_inputs(case)
