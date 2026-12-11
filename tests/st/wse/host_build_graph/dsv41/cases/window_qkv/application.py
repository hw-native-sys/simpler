# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program

from . import golden
from .fixtures import artifact_path, device_ids
from .reference.numerics import bf16_bytes

CASES = ("synthetic", "second", "zero", "fixed_batch")
LAYOUT = program.LAYOUT


def run(case_names=CASES, *, reject=False, run_id="normal"):
    results = []
    with program.session(device_ids(), artifact_path(__file__, "build"), reject=reject) as execute:
        allocations = []
        for rank in range(64):
            d, c = (rank % 4, rank // 4)
            allocations.append(
                {
                    "logical_owner": rank,
                    "device_id": device_ids()[d],
                    "worker_id": d,
                    "local_core": c,
                    "arena_bytes": LAYOUT["ArenaBytes"],
                    "kv": rank < 40,
                }
            )
        artifact_path(__file__, "allocations.json").write_text(json.dumps(allocations, indent=2))
        for generation, case in enumerate(case_names):
            fixture = artifact_path(__file__, "fixtures") / run_id / f"{generation}_{case}"
            fixture.mkdir(parents=True, exist_ok=True)
            inputs = golden.make_inputs("synthetic" if case in ("zero", "second") else case, fixture_dir=fixture)
            if case == "second":
                inputs["qr"] = -inputs["qr"] * 0.5
                inputs["hidden"] = -inputs["hidden"] * 2
                inputs["packet"] = golden.packet(inputs)
            if case == "zero":
                inputs["qr"].fill(0)
                inputs["hidden"].fill(0)
                inputs["packet"] = golden.packet(inputs)
            started = time.monotonic()
            expected = golden.reference(inputs)
            weights = {k: Path(inputs["options"][k]) for k in ("projection", "kv_projection", "rotation")}
            weight_hashes = {
                key: json.loads((path / "source.json").read_text())["sha256"] for key, path in weights.items()
            }
            for key, path in weights.items():
                for tensor, expected_hash in weight_hashes[key].items():
                    if hashlib.sha256((path / (tensor + ".bin")).read_bytes()).hexdigest() != expected_hash:
                        raise ValueError("original input checksum mismatch " + key + "/" + tensor)
            hashes = {
                "qr": hashlib.sha256(inputs["qr"].tobytes()).hexdigest(),
                "hidden": hashlib.sha256(inputs["hidden"].tobytes()).hexdigest(),
                "packet": hashlib.sha256(inputs["packet"]).hexdigest(),
            }
            hidden = bf16_bytes(inputs["hidden"].reshape(8, 80, 64).transpose(1, 0, 2))
            arenas = program.pack_arenas(inputs, weights, hidden)
            actual = execute(arenas, artifact_path(__file__, "runs") / run_id / f"{generation}_{case}")
            metrics = golden.compare(actual, expected)
            result = {
                "generation": generation,
                "case": case,
                "metrics": metrics,
                "hashes": hashes,
                "weight_hashes": weight_hashes,
                "input_options": {k: str(v) for k, v in weights.items()},
                "host_elapsed_seconds": time.monotonic() - started,
                "pass": all(x["pass"] for x in metrics.values()),
            }
            results.append(result)
            artifact_path(__file__, f"results.{run_id}.json").write_text(json.dumps(results, indent=2))
            np.savez(artifact_path(__file__, "fixtures") / run_id / f"{generation}_{case}_actual.npz", **actual)
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("independent golden comparison failed")
    return results
