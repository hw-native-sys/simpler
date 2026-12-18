# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original layer case with caller-supplied serialized WSE resource."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import NativeProducer
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.runner import run_with_worker
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_l25_c1_reuse(request, wse_layer_worker, st_device_ids, tmp_path):
    work = Path(os.environ["DSV41_LAYER_WORK"]) / "l25_c1_reuse"
    run_with_worker(
        wse_layer_worker,
        "l25_c1_reuse",
        work,
        chip_level=requested_chip_level(request),
        pto_isa_root=None,
        device_ids=st_device_ids,
    )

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
