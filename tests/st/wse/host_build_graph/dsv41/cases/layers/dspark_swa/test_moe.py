# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""EP128 routing and the Draft expert residual on WSEsim."""

import os
import uuid

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, RunPreparationRefused

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.gate import select_from_logits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.ffn.golden import measure
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.barriers import check_moe
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.moe import draft_moe
from tests.st.wse.host_build_graph.dsv41.common.host_binding import preparation, read_bytes
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS, interleaved_owner
from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa import moe

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_draft_ranking():
    logits = np.zeros((1, 128), "f4")
    logits[0, 127] = 1
    bias = np.zeros(128, "f4")
    bias[[9, 17]] = 7
    choices, weights = select_from_logits(logits, bias)
    np.testing.assert_array_equal(choices, [[9, 17, 127]])
    a, b = np.sqrt(np.logaddexp(0, [0, 1]))
    np.testing.assert_allclose(weights, 1.5 * np.array([[a, a, b]]) / (2 * a + b))


def _check_draft(actual, inputs, expected):
    np.testing.assert_array_equal(actual["choices"], expected["choices"])
    np.testing.assert_allclose(actual["weights"], expected["weights"], atol=1e-5)
    np.testing.assert_allclose(actual["weights"][:7].sum(axis=-1), 1.5, atol=1e-6)
    np.testing.assert_array_equal(actual["pre_mix"], expected["pre_mix"])
    for name in ("local", "shared"):
        assert actual[name].shape == expected[name].shape
        if not len(expected[name]):
            continue
        for i, kind in enumerate(("codes", "scales")):
            np.testing.assert_array_equal(actual[name + "_input"][i], expected[name + "_input"][i])
            check = measure(actual[name + "_hidden"][i], expected[name + "_hidden"][i], kind)
            assert check["passed"], check
        check = measure(actual[name], expected[name], "result")
        assert check["passed"], check
    np.testing.assert_array_equal(actual["x"][7], 0)
    for x, ref in zip(actual["x"][:7], expected["x"][:7], strict=True):
        assert np.linalg.norm(x - ref) <= 0.008 * np.linalg.norm(ref)
    expected_map = np.full(8, -1, "i4")
    expected_map[expected["local_tokens"]] = np.arange(len(expected["local_tokens"])) + len(inputs["external"][0])
    np.testing.assert_array_equal(actual["rows"], expected_map)

    # Stream zero has no residual and unit post weight. Its BF16 result exposes both rounding points.
    routed = np.zeros((7, 5120), "f4")
    for t in range(7):
        for expert, scale in zip(actual["choices"][t], actual["weights"][t], strict=True):
            if expert == inputs["local_expert"]:
                values = actual["local"][expected_map[t]]
            else:
                (index,) = np.flatnonzero(inputs["remote_ids"][t] == expert)
                values = inputs["remote"][t, index]
            routed[t] += scale * values
    combined = bf16(bf16(routed) + actual["shared"])
    assert np.any(combined != bf16(routed + actual["shared"]))
    np.testing.assert_array_equal(actual["x"][:7, 0], combined)


def _check_empty_replay(worker, program, post_z, xffn, coeff, inputs, previous):
    with preparation(worker) as batch:
        binding = moe.prepare(batch, post_z, xffn, coeff, moe.prepare_inputs(batch, inputs))
        args = moe.arguments(binding)
        handle = worker.register(program)
        batch.callback(worker.unregister, handle)

    def values(field, rank):
        ep = binding[field][rank]
        return read_bytes(worker, ep.address, ep.nbytes)

    try:
        # Truncation of the final FFN workspace or EP return must precede even Gate table initialization.
        for slot, size in ((5, 64), (11, 3 * 1024 + 95)):
            groups = list(binding["root"])
            groups[slot] = (*groups[slot][:-1], groups[slot][-1].slice(0, size))
            bad = moe.arguments(dict(binding, root=groups))
            with pytest.raises(RunPreparationRefused, match="dispatch_id=0"):
                worker.submit(handle, bad, CallConfig()).wait(timeout=300)
            assert not any(values("gate_workspace", 0))
        for _ in range(2):
            batch.wait(batch.launch(handle, args), timeout=300)
            recovered = moe.collect(worker, binding)
            for name in ("x", "pre_mix", "choices", "weights"):
                np.testing.assert_array_equal(recovered[name], previous[name])

        # The empty routed panel borders shared data. Check the complete zero spans,
        # the adjoining shared tail, and the pre_mix copy beside each X output.
        for rank in range(80):
            assert values("pre_mix", rank) == previous["pre_mix"].tobytes()
            packed = values("packed", rank)
            if 24 <= rank < 60:
                assert not any(packed[7 * 5120 : 8 * 5120]) and not any(packed[-160:])
            else:
                assert not any(packed)
            hidden = values("hidden", rank)
            size = 8 * (2304 + 72)
            assert not any(hidden[:size]) and not any(hidden[size + 7 * 2304 : size + 8 * 2304])
            assert not any(hidden[-72:]) and not any(values("down", rank)[:1024])
    finally:
        batch.close()


def test_draft_moe(st_platform, st_device_ids, tmp_path, dsv41_compilation_cache, monkeypatch):
    rng = np.random.default_rng(414)
    post_z = bf16(rng.normal(size=(8, 4, 5120)))
    xffn = bf16(rng.normal(size=(8, 5120)))
    coeff = rng.normal(size=(8, 24)).astype("f4")
    coeff[:, 4] = 1
    coeff[:, 8::4] = 0
    xffn[:, 0] = [-1, 1, -1, 1, -1, 1, -1, 10]
    weights = np.zeros((128, 5120), "f4")
    weights[75, 0] = 1
    bias = np.zeros(128, "f4")
    bias[[127, 9]] = 5
    mixed = dict(local_expert=75, gate_params=(weights, bias))
    # Without a ranking bias the 21 selected IDs span all four score partitions.
    unbiased = (bf16(rng.normal(0, 0.003, (128, 5120))), np.zeros(128, "f4"))
    empty = dict(request=False, local_expert=89, gate_params=unbiased)
    swapped = list(DEFAULT_CORE_IDS)
    swapped[0], swapped[30] = swapped[30], swapped[0]
    spare = list(DEFAULT_CORE_IDS)
    spare[0], spare[-2] = spare[-2], spare[0]
    spare[30], spare[-1] = spare[-1], spare[30]
    cases = [({}, 8, None), (mixed, 4, None), (mixed, 4, swapped), (mixed, 4, spare), (empty, 0, None)]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        program = moe.build(build_dir=tmp_path)
        shared = baseline = None
        for index, (options, count, placement) in enumerate(cases):
            inputs, expected = draft_moe(post_z, xffn, coeff, seed=415, **options)
            assert len(expected["local"]) == count
            folder = tmp_path / f"dispatch-{index}-{count}"
            with monkeypatch.context() as capture:
                capture.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
                if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
                    capture.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
                    capture.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
                config = CallConfig()
                config.enable_dep_gen = True
                config.output_prefix = str(folder)
                actual = moe.run(
                    worker,
                    program,
                    post_z,
                    xffn,
                    coeff,
                    inputs=inputs,
                    observe=True,
                    config=config,
                    placement=placement,
                )
                mapping = DEFAULT_CORE_IDS if placement is None else placement
                cores = tuple(mapping[interleaved_owner(r)] for r in range(80))
                check_moe(folder, st_device_ids[0], cores=cores)
                assert not worker._fixed_allocations
            _check_draft(actual, inputs, expected)
            if shared is None:
                shared = actual["shared"]
            np.testing.assert_array_equal(actual["shared"], shared)
            if options is empty:
                np.testing.assert_array_equal(np.unique(actual["choices"][:7] // 32), np.arange(4))
            if options is mixed:
                np.testing.assert_array_equal(actual["choices"][:7, :2], np.tile([9, 127], (7, 1)))
                np.testing.assert_array_equal(actual["choices"][:7, 2], [0, 75, 0, 75, 0, 75, 0])
                if placement is not None:
                    assert baseline is not None
                    for name in ("x", "pre_mix", "choices", "weights"):
                        np.testing.assert_array_equal(actual[name], baseline[name])
                    continue
                baseline = actual
                pad = xffn.copy()
                pad[7] = -100
                changed = moe.run(worker, program, post_z, pad, coeff, inputs=inputs)
                for name in ("x", "pre_mix", "choices", "weights"):
                    np.testing.assert_array_equal(changed[name], actual[name])

        missing = dict(inputs, remote_ids=inputs["remote_ids"].copy())
        missing["remote_ids"][0, 0] = -1
        with pytest.raises(ValueError, match="Gate selection"):
            moe.run(worker, program, post_z, xffn, coeff, inputs=missing)
        assert not worker._fixed_allocations
        invalid = dict(inputs, external=(np.zeros((2, 5120), "u1"), np.zeros((2, 160), "u1")))
        with pytest.raises(ValueError, match="capacity"):
            moe.run(worker, program, post_z, xffn, coeff, inputs=invalid)
        assert not worker._fixed_allocations
        _check_empty_replay(worker, program, post_z, xffn, coeff, inputs, actual)
        assert not worker._fixed_allocations
