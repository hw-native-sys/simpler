# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...operators.wo_projection import program
from ...operators.wo_projection.kernels.orchestration import layout as L
from . import application


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, size in views:
            raw = _read(deployment.worker, address, size)
            if name in ("codes", "scales"):
                value = np.frombuffer(raw, "u1").reshape(8, -1)
            elif name == "ffn_coeff":
                value = np.frombuffer(raw, "<f4").reshape(8, 24)
            else:
                value = (
                    (np.frombuffer(raw, "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(32 if name == "post_z" else 8, 64)
                )
            values.append(value)
        result[name] = np.stack(values)
    return result


def _routes(deployment):
    local = foreign = 0
    for rank in range(80):
        child, _ = deployment.placement[rank]
        binding = deployment.bindings[0]
        table = binding.payloads[child]
        count = len(table) // 32
        assert count == 64 and len(table) == count * 32
        records = np.frombuffer(
            _read(deployment.worker, deployment.addresses[rank] + L.OBS, 4 * count * 56),
            dtype=np.dtype(
                [
                    ("base", "<u8"),
                    ("extent", "<u8"),
                    ("relative", "<u8"),
                    ("address", "<u8"),
                    ("bytes", "<u8"),
                    ("device", "<u4"),
                    ("core", "<u4"),
                    ("consumer", "<u4"),
                    ("foreign", "<u4"),
                ]
            ),
        ).reshape(4, count)
        for pe, row in enumerate(records):
            if (pe >> 1) != (rank & 1):
                assert not any(np.any(row[field]) for field in row.dtype.names), (rank, pe)
                continue
            column = 32 * (2 * rank + (pe & 1))
            for source, record in enumerate(row):
                assert record["relative"] == column * 4, (rank, pe, source)
                assert record["bytes"] == (7 * 5120 + 32) * 4, (rank, pe, source)
                endpoint = np.frombuffer(
                    table[source * 32 : (source + 1) * 32],
                    dtype=np.dtype(
                        [("sram", "<u8"), ("published", "<u8"), ("extent", "<u8"), ("device", "<u4"), ("core", "<u4")]
                    ),
                )[0]
                remote = int(endpoint["device"]) != deployment.device_ids[child]
                assert (
                    record["base"],
                    record["extent"],
                    record["device"],
                    record["core"],
                    record["consumer"],
                    record["foreign"],
                ) == (
                    endpoint["sram"],
                    endpoint["extent"],
                    endpoint["device"],
                    endpoint["core"],
                    deployment.device_ids[child],
                    remote,
                )
                relative = int(record["relative"])
                size = int(record["bytes"])
                assert size and relative + size <= int(endpoint["extent"])
                assert record["address"] == int(endpoint["published"] if remote else endpoint["sram"]) + relative
                foreign += remote
                local += not remote
    assert local
    assert foreign
    return dict(local=local, foreign=foreign)


def run_case(case, work, *, platform="wsesim", capture=False, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        entry = compiled.register(worker)
        worker.init()
        evidence = []

        def run(inputs):
            deployment = program.prepare(
                worker,
                inputs,
                build_dir=work / "communication-build",
                pto_isa_root=None,
                device_ids=device_ids,
            )
            config = CallConfig()
            config.enable_chip_swimlane = 2 if capture else 0
            config.output_prefix = str(work / "capture")
            deployment.launch(entry, config=config).wait(timeout=600)
            if deployment.transfers:
                deployment.transfers.verify(worker)
            if deployment.gather:
                deployment.gather.verify(worker)

            evidence.append(_routes(deployment))
            return _outputs(deployment)

        def compare(actual, expected=None, *, final_check=None):
            if final_check is None:
                np.testing.assert_array_equal(actual, expected)
            else:
                views = {name: {rank: shard for rank, shard in enumerate(array)} for name, array in outputs.items()}
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)

        # The same SRAM/GM region is reused only after all consumers complete.
        for repetition in range(2):
            outputs = {}

            def collect(inputs):
                nonlocal outputs
                outputs = run(inputs)
                return outputs

            application.example(case, collect, compare)
        (work / "routes.json").write_text(json.dumps(evidence, indent=2))
        return dict(case=case, status="PASS", repetitions=2, routes=evidence)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
