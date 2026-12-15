# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator comparisons and executed mixed-route checks."""

import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import compressor_routes
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor.kernels.orchestration import layout as L

from . import application


def _read(worker, address, nbytes):
    buffer = worker.create_buffer(nbytes)
    try:
        worker.copy_from(buffer, address)
        return bytes(buffer.shm.buf)
    finally:
        worker.release_buffer(buffer)


def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    if exact or (atol == 0 and rtol == 0):
        np.testing.assert_array_equal(actual, expected)
        return
    # The pinned source final_outputs judges each declared owner separately.
    for value, ref in zip(actual, expected, strict=True):
        delta = value.astype("f8") - ref
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(ref)), float(np.max(np.abs(delta)))
        if max_nrms is not None:
            assert np.linalg.norm(delta) <= max_nrms * np.linalg.norm(ref.astype("f8"))


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, nbytes in views:
            payload = _read(deployment.worker, address, nbytes)
            if name == "q_gather":
                value = np.frombuffer(payload, "u1").reshape(8, 2176)
            elif name in ("latent_out", "latent_k64", "weights"):
                shape = {"latent_out": (8, 512), "latent_k64": (4, 64), "weights": (8, 32)}[name]
                value = (np.frombuffer(payload, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
            elif name == "c2_state":
                value = np.frombuffer(payload, "<f4").reshape(2, 64)
            else:
                value = np.frombuffer(payload, "<f4").reshape(1, 512)
            values.append(value)
        result[name] = np.stack(values)
    return result


def _routes(deployment):
    publication_batches = set()
    for address in deployment.addresses:
        statistics = np.frombuffer(_read(deployment.worker, address + L.PUBLISH_STATS, 64), "<u8").reshape(4, 2)
        assert np.all(statistics[:, 1] > 0)
        assert np.all(statistics[:, 0] == statistics[:, 1] * 6144), statistics
        publication_batches.update(map(int, statistics[:, 1]))
    assert len(publication_batches) == 1
    tables, counts = compressor_routes(deployment, L, [L.OBS, L.PROJECTION_OBS, L.LATENT_OBS])
    reduction, projection, latent = tables
    assert np.count_nonzero(reduction["bytes"]) == 4 * 64 * 80
    assert not np.any(projection["bytes"][8:]) and not np.any(latent["bytes"][8:])
    odd = deployment.options["start"] & 1
    for rank in range(8):
        # A row owner consumes a pair. The final state retains token 6 or 7.
        tokens = {6 + odd}
        if rank < 4:
            tokens.update(token for token in (2 * rank - odd, 2 * rank + 1 - odd) if token >= 0)
        sources = np.nonzero(projection["bytes"][rank])[1]
        assert {int(source % 32 // 4) for source in sources} == tokens
        for pe, source in zip(*np.nonzero(projection["bytes"][rank]), strict=True):
            record = projection[rank, pe, source]
            row, col = divmod(int(record["relative"]) - L.K, 2048)
            assert record["bytes"] == 128 and col % 128 == 0
            assert source == row * 4 + (col % 512) // 128
        assert np.count_nonzero(latent["bytes"][rank]) == 4
        for row in range(4):
            record = latent[rank, row, row]
            assert record["bytes"] == 128
            assert record["relative"] == L.NORMALIZED + rank * 128
    return counts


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

        def run(inputs):
            deployment = program.prepare(
                worker,
                inputs,
                build_dir=work / "transfer-build",
                pto_isa_root=None,
                device_ids=device_ids,
            )
            config = CallConfig()
            config.enable_chip_swimlane = 2 if capture else 0
            config.output_prefix = str(work / "capture")
            result = {}
            deployment.launch(entry, config=config).wait(timeout=600)
            for transfer in deployment.metadata["batch_transfers"]:
                if transfer is not None:
                    transfer.verify(worker)
            result = _outputs(deployment)
            (work / "routes.json").write_text(json.dumps(_routes(deployment), indent=2))
            return result

        application.example(case, run, compare)
        return {"case": case, "status": "PASS"}
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
