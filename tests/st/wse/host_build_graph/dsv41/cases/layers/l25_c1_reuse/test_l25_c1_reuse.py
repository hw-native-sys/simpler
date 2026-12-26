# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check single-layer invocations against completed predecessor archives."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import NativeProducer
from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache  # noqa: F401
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import application as l25_case
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import golden as l25_golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.runner import fields as l25_fields

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_predecessors"),
]


def test_l25_c1_reuse(tmp_path, st_platform, st_device_ids, monkeypatch):
    case, golden = "l25_c1_reuse", l25_golden
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    work = tmp_path / "build"
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = l25_case.deploy(
                worker,
                inputs,
                built=l25_case.build(build_dir=work),
                build_dir=work,
                config=config,
                reference_dir=tmp_path,
            )
        try:
            submit.assert_called_once()
            assert binding.completion.finalized and len(binding.runs) == 1
            references = binding.layer_contract["final_references"]
            expected = golden.load_device_reference(references["window"])
            specs = l25_fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            owners = {name: spec["owners"] for name, spec in specs.items()}
            checks = l25_case.compare_outputs(case, actual, expected, owners, references)
            assert all(result["passed"] for result in checks.values()), {
                name: result for name, result in checks.items() if not result["passed"]
            }
        finally:
            binding.batch.close()

    root = Path(os.environ["DSV41_RUN_ROOT"]) / "layers"
    for layer, case in ((20, "l20_c1_full"), (24, "l24_c1_reindex")):
        actual = root / case / "run"
        if not (actual / "native-layer.json").is_file():
            actual /= case
        with TemporaryDirectory(dir=tmp_path) as scratch:
            _check_predecessor(actual, Path(scratch) / case, layer)


def _check_predecessor(source, root, layer):
    shutil.copytree(source, root)
    manifest = root / "native-layer.json"
    original = (source / "native-layer.json").read_text()
    faults = [
        "changed-reference",
        "missing-exact",
        "failed-final",
        "wrong-basis",
        "changed-address",
        "missing-output",
        "old-revision",
    ]
    if layer == 20:
        faults += [
            "missing-dequant",
            "wrong-hash",
            "overlapping-candidate",
            "candidate-padding",
            "missing-candidate",
            "changed-replica",
        ]
    else:
        faults.append("unrelated-execution")
    for fault in faults:
        data = json.loads(original)
        _inject_fault(data, fault, root)
        manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="native predecessor"):
            NativeProducer(root, layer)
        if fault == "candidate-padding":
            output = data["outputs"]["cand_pool"]
            for name in (output["owners"][119]["file"], output["reference"]):
                shutil.copyfile(source / name, root / name)
        elif fault == "changed-reference":
            name = data["outputs"]["window"]["reference"]
            shutil.copyfile(source / name, root / name)


def _damage_candidate(data, fault, root):
    output = data["outputs"]["cand_pool"]
    if fault == "overlapping-candidate":
        other = data["outputs"]["candidate_blocks"]["owners"][0]
        output["layout"][0]["address"] = output["owners"][0]["address"] = other["address"] + 4
    elif fault == "missing-candidate":
        output["owners"].pop()
    else:
        entry = output["owners"][119]
        path = root / entry["file"]
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
        _damage_reference(root, output, (119, 0, -1), 1)


def _damage_reference(root, output, index, mask):
    ref = root / output["reference"]
    values = np.load(ref, allow_pickle=False)
    values[index] ^= mask
    np.save(ref, values, allow_pickle=False)
    output["reference_sha256"] = hashlib.sha256(ref.read_bytes()).hexdigest()


def _inject_fault(data, fault, root):
    checks = data["comparisons"]["selected_positions"]["checks"]
    if fault == "changed-reference":
        _damage_reference(root, data["outputs"]["window"], (slice(None), 0, 0), 8)
    elif fault == "missing-exact":
        del checks["exact"]
    elif fault == "failed-final":
        checks["layer_precision"]["passed"] = False
    elif fault == "missing-dequant":
        del data["comparisons"]["combined_k"]["checks"]["combined_k_dequant"]
    elif fault == "wrong-basis":
        data["index_cache_basis"] = "different"
    elif fault == "changed-address":
        data["outputs"]["selected_positions"]["owners"][0]["address"] += 4
    elif fault == "missing-output":
        del data["outputs"]["slot1_weight_0"], data["comparisons"]["slot1_weight_0"]
    elif fault == "old-revision":
        data["source_revision"] = "0" * 40
    elif fault == "unrelated-execution":
        data["provenance"][1]["execution_sha256"] = "0" * 64
    elif fault == "wrong-hash":
        data["outputs"]["combined_k"]["owners"][7]["sha256"] = "0" * 64
    elif fault.endswith("-candidate") or fault == "candidate-padding":
        _damage_candidate(data, fault, root)
    elif fault == "changed-replica":
        entry = data["outputs"]["combined_k"]["owners"][7]
        path = root / entry["file"]
        payload = bytearray(path.read_bytes())
        payload[544] ^= 8
        path.write_bytes(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
