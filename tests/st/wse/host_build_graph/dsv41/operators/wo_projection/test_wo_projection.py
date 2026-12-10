# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415 -- Source-only binding checks must not load runtime binaries.
"""Original source cases and independent Host partition checks."""

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


def test_binding_placement():
    for count, per_device in ((64, 16), (80, 20)):
        endpoints = [program.owner_endpoint(rank, (4, 5, 6, 7)) for rank in range(count)]
        assert len(set(endpoints)) == count
        assert [sum(device == candidate for device, _ in endpoints) for candidate in (4, 5, 6, 7)] == [per_device] * 4
        assert max(core for _, core in endpoints) < 30


def test_binding_encoded_shards():
    wa = np.broadcast_to(np.arange(32, dtype="u1")[None, :, None, None], (8, 32, 4096, 32))
    sa = np.broadcast_to(np.arange(1024, dtype="u2")[None, None, :, None].astype("u1"), (8, 64, 1024, 2))
    wb = np.broadcast_to(np.arange(8192, dtype="u2")[None, :, None].astype("u1"), (160, 8192, 32))
    sb = np.broadcast_to(np.arange(128, dtype="u1")[:, None, None], (128, 5120, 2))
    codes = np.broadcast_to(np.arange(8, dtype="u1")[None, :, None], (8, 8, 4096))
    scales = np.broadcast_to(np.arange(8, dtype="u1")[None, :, None], (8, 8, 128))
    inputs = dict(wa=wa, sa=sa, wb=wb, sb=sb, codes=codes, scales=scales)
    layout = program.LAYOUT
    for rank in range(64):
        raw = program.arena(rank, inputs)
        assert len(raw) == program.BYTES
        group, column = divmod(rank, 8)
        assert np.all(raw[layout["Codes"] : layout["Codes"] + 32768] == group)
        assert np.all(raw[layout["Scales"] : layout["Scales"] + 1024] == group)
        local_wa = raw[layout["Wa"] : layout["Wa"] + 524288].reshape(4096, 128)
        assert local_wa[371, [0, 31, 32, 127]].tolist() == [4 * column, 4 * column, 4 * column + 1, 4 * column + 3]
        local_sa = raw[layout["Sa"] : layout["Sa"] + 16384].reshape(128, 128)
        assert local_sa[[0, 31, 127], 13].tolist() == [(128 * column + n) % 256 for n in (0, 31, 127)]
        local_wb = raw[layout["Wb"] : layout["Wb"] + 655360].reshape(128, 5120)
        assert local_wb[[0, 33, 127], 3157].tolist() == [(128 * rank + k) % 256 for k in (0, 33, 127)]
        local_sb = raw[layout["Sb"] : layout["Sb"] + 20480].reshape(5120, 4)
        assert local_sb[2311].tolist() == [2 * rank, 2 * rank, 2 * rank + 1, 2 * rank + 1]
        assert not np.any(raw[layout["Partial"] :])


@pytest.mark.parametrize("case", program.CASES)
def test_wo_projection(case, dsv41_workspace, st_platform):
    from simpler.task_interface import CallConfig

    from simpler_setup.pto_isa import ensure_pto_isa_root
    from tests.st.wse.host_build_graph.dsv41.reference.operators import wo_projection as golden

    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    programs = program.build(
        build_root=dsv41_workspace.root / "build", pto_isa_root=ensure_pto_isa_root(), platform=st_platform
    )
    worker = program.make_worker(dsv41_workspace.devices)
    try:
        handles = program.register(worker, programs)
        worker.init()
        binding = program.bind_inputs(worker, inputs, devices=dsv41_workspace.devices)
        config = CallConfig()
        config.output_prefix = str(dsv41_workspace.root / case)
        program.run(worker, handles, binding, config)
        actual = program.download(worker, binding)
        for name in expected:
            error = actual[name] - expected[name]
            np.testing.assert_allclose(actual[name], expected[name], atol=0.002, rtol=0.016)
            nrms = np.sqrt(np.mean(error.astype("f8") ** 2) / np.mean(expected[name].astype("f8") ** 2))
            assert nrms <= 0.008
        for handle in handles.values():
            worker.unregister(handle)
    finally:
        worker.close()
