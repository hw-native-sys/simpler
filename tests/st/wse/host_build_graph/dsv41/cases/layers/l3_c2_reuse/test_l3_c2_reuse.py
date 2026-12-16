# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The original full-size l3_c2_reuse layer case."""

import json
import os
import shutil
from pathlib import Path

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import runner
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.application import (
    cases,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_layer(request, case, tmp_path, st_device_ids, monkeypatch):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)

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
            root_owner["core"] = (root_owner["core"] + 1) % 30
        elif fault == "extra-observation":
            (predecessor / "actual/engram_y-0.bin").write_bytes(bytes(4096))
        if fault != "missing-native":
            path.write_text(json.dumps(invalid))
        started = []

        def reject_launch(*_args, **_kwargs):
            started.append(True)
            raise AssertionError("invalid predecessor reached compilation or Worker startup")

        with monkeypatch.context() as environment:
            environment.setenv("DSV41_RUN_ROOT", str(root))
            environment.setattr(runner.application.program, "build", reject_launch)
            environment.setattr(runner.Worker, "init", reject_launch)
            with pytest.raises(ValueError, match="native predecessor"):
                runner.run_case(
                    case, root / "consumer", chip_level=requested_chip_level(request), device_ids=st_device_ids
                )
        assert not started
        assert not list((root / "consumer").rglob("*kernel*.json"))
