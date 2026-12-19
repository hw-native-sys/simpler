# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original whole-chain case on the caller's serialized WSE resource."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import measure_owner
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.runner import run_with_worker, verify_resident
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program as l20
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex import program as l24
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def check_history(inputs, expected):
    for sample in inputs.values():
        assert sample.options["index_start"] == 1016
        assert sample.attention["pool"].shape == (1024, 320)
        split, combined, *_, keys, scales = sample.index["history"]
        assert (keys.shape, scales.shape) == ((1016, 64), (1016, 4))
        for pages in (sample.attention["table"], split, combined):
            np.testing.assert_array_equal(np.sort(pages), np.arange(8))
        slots = np.fromfile(Path(sample.options["cache_capture"]) / "slots.bin", "<u4")
        for token, row in enumerate(sample.attention["visible"]):
            np.testing.assert_array_equal(row, np.arange(889 + token, 1017 + token) % 256)
            np.testing.assert_array_equal(row[-(token + 1) :], slots[: token + 1])

    blocks = expected["l20_candidate_blocks"].view("<i4")[:, 0]
    assert np.all(blocks[:, 0] == 128)
    np.testing.assert_array_equal(blocks[:, 1:129], np.tile(np.arange(128), (8, 1)))
    assert np.all(blocks[:, 129:] == -1)
    selections = []
    for layer in (20, 24):
        rows = expected[f"l{layer}_selected_positions"].view("<i4")[:, 0]
        for token, row in enumerate(rows):
            assert row[0] == 512 and len(set(row[1:])) == 512
            assert np.all((row[1:] >= 0) & (row[1:] < 1017 + token))
        selections.append([set(row[1:]) for row in rows])
    assert selections[0] != selections[1]


def check_misbound_source(chain, inputs):
    # Token 0, stripe 1 (Core 6) has a private table of scan summary addresses.
    l20, l24 = chain.layers[20], chain.layers[24]
    memory = chain.worker.device_memory(worker_id=0)
    task = l24.stages["reindex"].task_args[0]
    arena = tensor_endpoint(task.tensor(5), memory, child=0, core=6, device_id=chain.device_ids[0])
    peer = arena.slice(16 * 8, 8)
    saved = read(chain.worker, peer, "<u8", (1,))
    # The kernel adds the same selected-minus-summary displacement to peer 0.
    delta = l20.outputs["selected_records"][0].address.base - l24.outputs["selected_records"][0].address.base
    wrong = np.array([int(saved[0]) + delta], "<u8")
    try:
        upload(chain.worker, peer.address, wrong.tobytes())
        with pytest.raises(AssertionError, match="token 0 owner 6: wrong L24 selection source"):
            verify_resident(chain, inputs)
    finally:
        upload(chain.worker, peer.address, saved.tobytes())


def test_l20_l24_l25(request, wse_layer_worker, st_device_ids):
    work = Path(os.environ["DSV41_MULTI_WORK"]) / "l20_l24_l25"
    chain, inputs, expected, *_ = run_with_worker(
        wse_layer_worker,
        "l20_l24_l25",
        work,
        chip_level=requested_chip_level(request),
        pto_isa_root=None,
        device_ids=st_device_ids,
    )
    check_history(inputs, expected)
    check_misbound_source(chain, inputs)
    producer, consumer = chain.layers[20], chain.layers[24]
    assert consumer.resident_inputs["index_cache_basis"] == producer.layer_contract["index_cache_basis"]
    options = dict(inputs[20].options)
    del options["index_history_basis"]
    with pytest.raises(ValueError, match="index K history"):
        l20.deploy(
            wse_layer_worker,
            dict(vars(inputs[20]), options=options),
            built=producer.built,
            build_dir=producer.build_dir,
            device_ids=st_device_ids,
        )
    changed = dict(inputs[24].options, li_hadamard_transpose=np.zeros((128, 128), "<u2"))
    with pytest.raises(ValueError, match="index K history"):
        l24.deploy(
            wse_layer_worker,
            dict(vars(inputs[24]), options=changed, incoming=consumer.resident_inputs),
            built=consumer.built,
            build_dir=consumer.build_dir,
            device_ids=st_device_ids,
        )

    zeros = np.zeros((1, 1), dtype=np.float32)
    for atol, rtol in ((0.002, 0.016), (1e-5, 1e-4)):
        assert measure_owner(zeros, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]
        for difference in (1e-16, np.inf, np.nan):
            changed = np.full_like(zeros, difference)
            assert not measure_owner(changed, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]


def test_remapped_multilayer_outputs(request, wse_layer_worker, st_device_ids):
    placements = {
        layer: {
            "wo_projection": tuple(tuple((layer + child + 7 * b) % 30 for b in range(20)) for child in range(4)),
            "ffn": tuple(tuple((layer + child - b) % 30 for b in range(30)) for child in range(4)),
        }
        for layer in (20, 24, 25)
    }
    chain, *_ = run_with_worker(
        wse_layer_worker,
        "l20_l24_l25",
        Path(os.environ["DSV41_MULTI_WORK"]) / "remapped",
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        stage_placements=placements,
    )
    for layer, rows in placements.items():
        stages = chain.layers[layer].stages
        for child in range(4):
            assert (
                tuple(core for c, core in stages["wo_projection"].placement if c == child)
                == rows["wo_projection"][child]
            )
            assert tuple(a.core for a in stages["ffn"].arenas if a.child == child) == rows["ffn"][child]
