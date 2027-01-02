# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generation and Target capture probes for the resident graph."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import fixture, with_index_history
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.test_l0_l39 import (  # noqa: F401
    _backbone_worker,
    audit_receivers,
    audit_sram,
    chain_fixtures,
    check_capture,
    wse_backbone_profile,
)
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.program import deploy, schedule

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _long_history(step, root):
    inp = make_inputs(step, root)
    if step.layer >= 20:
        # Keep the private sliding window. Extend only the compressed history past TopK.
        inp.options["index_start"] = 640
        table = np.array([4, 0, 3, 2, 5, 1], dtype="<u4")
        pool = np.tile(inp.attention["pool"], (3, 1))
        pool[:, :256] = np.random.default_rng(step.layer).integers(0, 256, (768, 256), dtype="u1")
        inp.attention.update(pool=pool, table=table if step.layer == 20 else table[::-1].copy())
        if inp.index is not None:
            history = fixture(inp.options["index_seed"], 1, 640)
            inp.index.update(history=history, main_page_table=table.tolist(), external_pool_slots=len(pool))
            inp = with_index_history(inp)
    return inp


def test_selection_generations(wse_backbone_worker, st_device_ids, tmp_path):
    """Use real rescans and inspect the KV records fetched by L37 on both halves of every head."""
    # Include SWA and C2 Full to supply the other branches of the compiled root.
    steps = tuple(schedule()[i] for i in (0, 2, 20, 24, 36, 37))
    remote = np.zeros((8, 3, 5120), np.float32)
    samples = ((_long_history(s, tmp_path / f"l{s.layer}"), remote) for s in steps)
    worker = wse_backbone_worker
    with (
        patch.object(program, "schedule", return_value=steps),
        deploy(
            worker, samples, device_ids=st_device_ids, build_dir=tmp_path / "build", dispatch_dir=tmp_path / "dispatch"
        ) as model,
    ):
        audit_sram(model, tmp_path / "dispatch")
        audit_receivers(tmp_path / "dispatch", model)
        assert model.args.tensor_count() == 3096
        values = read(worker, model.caches[20], "u1", (768, 320))
        table = np.array([4, 0, 3, 2, 5, 1], dtype="<u4")

        split = read(worker, model.rows[20, "Cache.split_pages", 0], "<u4", (6,))
        for layer in (24, 36):
            pages = [ep for (n, name, _), ep in model.rows.items() if n == layer and name == "Scan.pages.C1"]
            assert pages
            for ep in pages:
                np.testing.assert_array_equal(read(worker, ep, "<u4", (6,)), split)

        def records(layer, owner):
            # Lane one reads compressed pages. The token root holds the same published header.
            core = physical_core_id(owner)
            header = read(worker, model.rows[layer, "C1.fa", core + 6], "<i4", (513,))
            np.testing.assert_array_equal(header, read(worker, model.rows[layer, "C1.fa", core], "<i4", (513,)))
            ids = header[1:]
            assert header[0] == len(np.unique(ids)) == 512
            assert np.all((0 <= ids) & (ids < len(values)))
            return values[table[ids // 128] * 128 + ids % 128]

        for token, group in enumerate(LI_GROUPS):
            latest = records(36, group[0])
            assert not np.array_equal(latest, records(24, group[0]))
            for half in range(2):
                for lane, expected in enumerate(np.split(latest, 4), start=1):
                    ep = model.rows[37, "fa_records", 30 * (token // 2) + 3 * (token % 2) + half + 6 * lane]
                    np.testing.assert_array_equal(read(worker, ep, "u1", expected.shape), expected)


def test_backbone_with_hidden(wse_backbone_worker, st_device_ids, tmp_path):
    """Exercise the rescan branch and check every captured residual before release."""
    steps = tuple(schedule()[i] for i in (0, 2, 20, 36, 37, 38, 39))
    worker = wse_backbone_worker
    remote = np.zeros((8, 3, 5120), np.float32)
    samples = ((make_inputs(s, tmp_path / f"l{s.layer}"), remote) for s in steps)
    x = bf16(np.random.default_rng(73).standard_normal((8, 4, 5120), dtype=np.float32))
    mix = np.zeros((8, 4), np.float32)
    mix[:, 0] = 1
    with (
        patch.object(program, "schedule", return_value=steps),
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        deploy(
            worker,
            samples,
            device_ids=st_device_ids,
            build_dir=tmp_path / "build",
            boundary=(x, mix),
            capture_hidden=True,
            dispatch_dir=tmp_path / "dispatch",
        ) as model,
    ):
        submit.assert_called_once()
        audit_sram(model, tmp_path / "dispatch")
        audit_receivers(tmp_path / "dispatch", model)
        actual, pre, f = model.target_outputs()
        assert model.args.tensor_count() == 2601
        for step in steps[-4:]:
            current = np.concatenate(
                [read(worker, e, "bf16", (8, 4, 64)) for e in model.endpoints(step.layer, "Combine.x")], axis=2
            )
            if step.layer == 39:
                np.testing.assert_array_equal(actual, current)
                np.testing.assert_array_equal(
                    pre, read(worker, model.endpoints(step.layer, "Combine.pre_mix")[0], "<f4", (8, 4))
                )
            else:
                start = (step.layer - 36) * 5120
                np.testing.assert_array_equal(f[:, start : start + 5120], bf16(current.mean(axis=1)))
    assert model.closed


def test_capture_dependencies():
    """Each capture and the next HC are independent readers of one Combine."""

    steps = tuple(schedule()[n] for n in (0, 2, 20, 36, 37, 38, 39))
    kernels = [201, 136] * 3 + [201, 136, 230] * 3 + [201, 136]
    tasks = [dict(task_id=i, kernel_ids=[k]) for i, k in enumerate(kernels)]
    edges = [dict(pred=i, succ=i + 1) for i in (7, 10, 13)]
    edges += [dict(pred=i, succ=i + 2) for i in (7, 10, 13)]
    check_capture(dict(tasks=tasks, edges=edges), steps, True)
    with pytest.raises(AssertionError):
        check_capture(dict(tasks=tasks, edges=[*edges, dict(pred=8, succ=9)]), steps, True)
    with pytest.raises(AssertionError):
        check_capture(dict(tasks=tasks, edges=[dict(pred=10, succ=8), *edges[1:]]), steps, True)
    with pytest.raises(AssertionError):
        check_capture(dict(tasks=tasks, edges=edges), steps, False)


def test_graph_target_order(tmp_path):
    """Use the production result reader with different values for each layer and each rank."""
    worker = SimpleNamespace(level=2, _config={})
    model = program.Backbone(worker, None, tmp_path, True)
    cores = tuple(30 * (r % 4) + r // 4 for r in range(80))
    for rank, c in enumerate(cores):
        model.rows[39, "Combine.x", c] = program._bf16(np.full((8, 4, 64), rank, dtype="<f4"))
        model.rows[39, "Combine.pre_mix", c] = np.ones((8, 4), dtype="<f4").tobytes()
        for n in (36, 37, 38):
            model.rows[n, "Capture.F", c] = program._bf16(np.full((8, 64), 80 * (n - 36) + rank, dtype="<f4"))
    with patch.object(program, "_read", side_effect=lambda worker, ep: ep):
        with pytest.raises(ValueError):
            model.target_outputs()
        model.run = SimpleNamespace(finalized=True)
        x, pre, f = model.target_outputs()
        np.testing.assert_array_equal(x[0, 0, ::64], np.arange(80))
        np.testing.assert_array_equal(pre, np.ones((8, 4)))
        expected = np.broadcast_to(np.repeat(np.arange(240), 64), (8, 15360))
        np.testing.assert_array_equal(f, expected)
        with patch.object(program.hidden, "FEATURE_LAYERS", (37, 36, 38)), pytest.raises(ValueError):
            model.target_outputs()
        model.closed = True
        with pytest.raises(ValueError):
            model.target_outputs()


@pytest.mark.parametrize("fail", [False, True])
def test_graph_wait_retirement(tmp_path, fail):
    """A timeout retries the same Run. A subsequent failure publishes no layer or feature."""
    worker = Mock(level=2, _config={})
    worker._dsv41_pending = None
    worker._dsv41_lost_registration = []
    run = SimpleNamespace(finalized=False)
    batch = MagicMock()
    batch.__enter__.return_value = batch
    batch.launch.return_value = run

    def wait(actual, timeout):
        assert actual is run and timeout == 1200
        if batch.wait.call_count == 1:
            raise TimeoutError
        run.finalized = True
        if fail:
            raise RuntimeError("terminal error")

    batch.wait.side_effect = wait
    batch.close.side_effect = lambda: batch.callback.call_args.args[0]()
    with (
        patch.object(program, "SramBinding", return_value=batch),
        patch.object(program, "_prepare"),
        patch.object(program, "build"),
    ):
        context = deploy(worker, (), device_ids=(0,), build_dir=tmp_path, capture_hidden=True)
        if fail:
            with pytest.raises(RuntimeError, match="terminal error"), context:
                pytest.fail("published a failed Run")
        else:
            with context as result:
                assert result.run is run and run.finalized
                worker.unregister.assert_not_called()
            assert result.closed
    batch.launch.assert_called_once()
    assert batch.wait.call_count == 2
    worker.unregister.assert_called_once_with(worker.register.return_value)


def test_graph_rejects_overlapping_pools_before_upload(tmp_path):
    worker = Mock(level=2, _config={})
    model = program.Backbone(worker, None, tmp_path, False)
    model.caches = {
        n: SimpleNamespace(address=SimpleNamespace(base=base, nbytes=81920), nbytes=81920)
        for n, base in ((2, 0), (8, 81920), (14, 163840), (20, 245760))
    }
    model.pool_generation = program.key.CacheGeneration(worker, program._pool_regions(model))
    model.caches[20].address.base = 163840 + 128
    with pytest.raises(ValueError, match="overlap"):
        program.key.CacheGeneration(worker, program._pool_regions(model))
    with pytest.raises(ValueError, match="changed compressed pool"):
        program._publish_pools(model)
    worker.copy_to.assert_not_called()


def test_graph_rejects_unresolved_registration(tmp_path):
    worker = Mock(level=2, _config={})
    model = program.Backbone(worker, None, tmp_path, False)
    worker._dsv41_pending = None
    worker._dsv41_lost_registration = []
    handle = model.handle = object()
    worker.unregister.side_effect = RuntimeError("unknown registration state")
    model.retire()
    model.retire()
    assert model.retirement_error is worker.unregister.side_effect
    assert worker._dsv41_lost_registration == [(handle, "RuntimeError", "unknown registration state")]
    with pytest.raises(RuntimeError, match="Worker teardown"), deploy(worker, (), device_ids=None, build_dir=tmp_path):
        pytest.fail("an unresolved handle allowed another deployment")
    worker.unregister.assert_called_once_with(handle)


def test_graph_unconfirmed_wait_preserves_first_error(tmp_path):
    worker = SimpleNamespace(level=2, _config={}, register=Mock(return_value=object()), unregister=Mock())
    batch = MagicMock()
    batch.__enter__.return_value = batch
    batch.wait.side_effect = RuntimeError("failed writer")
    batch.close.side_effect = RuntimeError("unconfirmed retirement")
    with (
        patch.object(program, "SramBinding", return_value=batch),
        patch.object(program, "_prepare"),
        patch.object(program, "build"),
    ):
        with (
            pytest.raises(RuntimeError, match="failed writer"),
            deploy(worker, (), device_ids=None, build_dir=tmp_path),
        ):
            pytest.fail("failed writer published a graph")
        assert worker._dsv41_pending == (batch, worker.register.return_value)
        with (
            pytest.raises(RuntimeError, match="Worker teardown"),
            deploy(worker, (), device_ids=None, build_dir=tmp_path),
        ):
            pytest.fail("reused an unresolved writer")
    worker.unregister.assert_not_called()


@pytest.mark.parametrize("n", [20, 24])
def test_backbone_rejects_unregistered_transform(n):
    layer = schedule()[n]
    model = SimpleNamespace(worker=Mock(), steps=(layer,), long_history=False)
    sample = SimpleNamespace(options=dict(index_ratio=1, index_transform="hadamard"))
    with pytest.raises(ValueError, match="requires direct C1"):
        program._prepare(SimpleNamespace(worker=model.worker), model, [(sample, None)], None)
    model.worker.copy_to.assert_not_called()
