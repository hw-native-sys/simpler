# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Control tests independent of simulator timing or classifier weights."""

from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.multilayers.decode_dspark import program
from tests.st.wse.host_build_graph.dsv41.multilayers.decode_dspark.program import accept

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


@pytest.mark.parametrize("m", range(8))
def test_prefix(m):
    ids = np.array([76, 17, 42, 8, 51, 6, 33, 90], np.int32)
    p = np.array([17, 42, 8, 51, 6, 33, 90, 60], np.int32)
    if m < 7:
        p[m] = 29
    result = accept(ids, p)
    assert (result.matched, result.n, result.position) == (m, m + 1, 9 + m)
    np.testing.assert_array_equal(result.emitted, p[: m + 1])
    assert result.anchor == p[m] and not result.finished
    f = np.ones((8, 15360), dtype=np.float32)
    f[result.n :] = np.nan
    query, selected, n, rows = program.drafter.prepare(result.anchor, f, result.n)
    assert query[0] == p[m] and rows.query[0] == result.position
    np.testing.assert_array_equal(selected[:n], 1)
    np.testing.assert_array_equal(selected[n:], 0)
    if m == 3:
        np.testing.assert_array_equal(result.emitted, [17, 42, 8, 29])


@pytest.mark.parametrize(
    ("kwargs", "length", "reason"),
    [
        (dict(eos=3, budget=4), 3, "eos"),
        (dict(budget=1), 1, "budget"),
        (dict(position_limit=12, eos=6), 4, "position"),
        (dict(budget=8), 8, "budget"),
        (dict(eos=4, budget=4, position_limit=12), 4, "eos"),
        (dict(budget=4, position_limit=12), 4, "budget"),
    ],
)
def test_terminal(kwargs, length, reason, tmp_path):
    # Terminal requests stop before Draft preparation and deployment.
    worker = Mock(_dsv41_pending=None, _dsv41_lost_registration=[])
    ids = np.arange(8, dtype=np.int32)
    model = Mock(peak_bytes={0: 1})
    model.target_outputs.return_value = (None, None, None)
    with (
        patch.object(program, "build_embedding"),
        patch.object(program, "build_head"),
        patch.object(program, "embed"),
        patch.object(program, "deploy", return_value=nullcontext(model)),
        patch.object(program, "run_head", return_value=(ids + 1, None, None)),
        patch.object(program.drafter, "prepare") as prepare,
        patch.object(program.drafter, "deploy") as deploy,
    ):
        result = program.run(worker, ids, [], dict(embedding=None, head=()), build_dir=tmp_path, **kwargs)
        prepare.assert_not_called()
        deploy.assert_not_called()
        worker._submit_locked.assert_not_called()
    assert result["draft"] is None
    choice = result["decision"]
    assert choice.n == length and choice.stop_reason == reason


def test_invalid_predictions():
    ids = np.arange(8, dtype=np.int32)
    for p in (ids[:-1], ids.astype(np.int64), ids - 1, ids + 129273):
        with pytest.raises(ValueError):
            accept(ids, p)
    with pytest.raises(ValueError, match="active request"):
        accept(ids, ids + 1, budget=0)


def test_failed_sampling(tmp_path):
    model = Mock(peak_bytes={0: 1})
    model.target_outputs.return_value = (None, None, None)
    with (
        patch.object(program, "build_embedding"),
        patch.object(program, "build_head"),
        patch.object(program, "embed"),
        patch.object(program, "deploy", return_value=nullcontext(model)),
        patch.object(program, "run_head", side_effect=RuntimeError("Sampling failed")),
        patch.object(program, "accept") as accept_result,
        pytest.raises(RuntimeError, match="Sampling failed"),
    ):
        program.run(None, np.arange(8, dtype=np.int32), [], dict(embedding=None, head=()), build_dir=tmp_path)
    accept_result.assert_not_called()


@pytest.mark.parametrize("failure", [None, "prepare", "run", "retire"])
def test_first_mismatch(tmp_path, failure):
    ids = np.arange(8, dtype=np.int32)
    predictions = ids + 1
    predictions[0] = 129279
    features = np.ones((8, 15360), np.float32)
    features[1:] = np.nan
    model = Mock(peak_bytes={0: 1})
    model.target_outputs.return_value = (None, None, features)
    with (
        patch.object(program, "build_embedding"),
        patch.object(program, "build_head"),
        patch.object(program, "embed") as embed,
        patch.object(program, "deploy", return_value=nullcontext(model)) as target,
        patch.object(program, "run_head", return_value=(predictions, None, None)) as head,
        patch.object(program.drafter, "prepare", wraps=program.drafter.prepare) as prepare,
        patch.object(program.drafter, "deploy") as deploy,
        patch.object(program.drafter, "run") as run,
    ):
        if failure == "prepare":
            features[0, 0] = np.nan
        elif failure == "run":
            run.side_effect = ValueError("run")
        elif failure == "retire":
            deploy.return_value.__exit__.side_effect = ValueError("retire")
        weights = dict(embedding=None, head=(), draft=object())
        message = "Target features" if failure == "prepare" else failure
        with pytest.raises(ValueError, match=message) if failure else nullcontext():
            result = program.run(None, ids, [], weights, build_dir=tmp_path, eos=2)
        embed.assert_called_once()
        target.assert_called_once_with(
            None, [], device_ids=None, build_dir=tmp_path / "target", boundary=embed.return_value, capture_hidden=True
        )
        model.target_outputs.assert_called_once()
        head.assert_called_once()
        prepare.assert_called_once_with(129279, features, 1)
        if failure == "prepare":
            deploy.assert_not_called()
            run.assert_not_called()
            return
        deploy.assert_called_once_with(None, build_dir=tmp_path / "draft")
        run.assert_called_once()
        request, (query, selected, n, rows), draft_weights = run.call_args.args
        assert request is deploy.return_value.__enter__.return_value and draft_weights is weights["draft"]
        assert (query[0], n, rows.query[0]) == (129279, 1, 9)
        np.testing.assert_array_equal(selected[1:], 0)
        if failure is None:
            assert result["draft"] is run.return_value
            assert result["decision"].matched == 0 and not result["decision"].finished


def test_target_wait_failure(tmp_path):
    ids = np.arange(8, dtype=np.int32)
    with (
        patch.object(program, "build_embedding"),
        patch.object(program, "build_head"),
        patch.object(program, "embed") as embed,
        patch.object(program, "deploy") as target,
        patch.object(program, "run_head") as head,
        patch.object(program, "accept") as accept_result,
        patch.object(program.drafter, "prepare") as prepare,
    ):
        target.return_value.__enter__.side_effect = TimeoutError("Target wait")
        with pytest.raises(TimeoutError, match="Target wait"):
            program.run(None, ids, [], dict(embedding=None, head=()), build_dir=tmp_path)
        embed.assert_called_once()
        target.assert_called_once()
        head.assert_not_called()
        accept_result.assert_not_called()
        prepare.assert_not_called()


@pytest.mark.parametrize("pending,lost", [(True, False), (False, True), (True, True)])
def test_decode_rejects_unsettled_worker(tmp_path, pending, lost):
    handle = object()
    retained = (object(), handle) if pending else None
    reason = "reclamation" if pending else "registration"
    registrations = [(handle, "RuntimeError", "retirement failed")] if lost else []
    worker = Mock(_dsv41_pending=retained, _dsv41_lost_registration=registrations.copy())
    with (
        patch.object(program, "build_embedding") as build,
        patch.object(program, "build_head") as head,
        patch.object(program, "embed") as embed,
        pytest.raises(RuntimeError, match=f"{reason} requires Worker teardown"),
    ):
        program.run(worker, np.arange(8, dtype=np.int32), [], {}, build_dir=tmp_path)
    build.assert_not_called()
    head.assert_not_called()
    embed.assert_not_called()
    assert worker._dsv41_pending is retained
    assert worker._dsv41_lost_registration == registrations
    assert not worker.mock_calls
