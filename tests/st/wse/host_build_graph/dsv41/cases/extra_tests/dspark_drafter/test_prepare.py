# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa import program as swa
from tests.st.wse.host_build_graph.dsv41.multilayers.dspark_drafter import program as draft
from tests.st.wse.host_build_graph.dsv41.multilayers.dspark_drafter.program import prepare

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


@pytest.mark.parametrize("n", [1, 4, 8])
def test_draft_block(n):
    f = np.arange(8 * 15360, dtype=np.float32).reshape(8, 15360)
    f[n:] = np.nan
    ids, features, valid, rows = prepare(129279, f, n)
    np.testing.assert_array_equal(ids, [129279, *([128799] * 6), -1])
    np.testing.assert_array_equal(features[:n], f[:n])
    np.testing.assert_array_equal(features[n:], 0)
    assert not np.shares_memory(f, features)
    assert valid == n
    assert rows.query[0] == 8 + n
    assert np.all(rows.visible[:7, 14 + n] == 14 + n)
    for array in rows:
        assert not array.flags.writeable
    for anchor in (-1, 129280, True, 1.5):
        with pytest.raises(ValueError, match="Anchor"):
            prepare(anchor, f, n)
    f[n - 1, 0] = np.nan
    with pytest.raises(ValueError, match="Target features"):
        prepare(29, f, n)


@pytest.mark.parametrize("failure", ["close", "unregister"])
def test_draft_failure_isolation(monkeypatch, tmp_path, failure):
    """One failed wait owns its original error even when cleanup also fails."""
    handle = object()
    worker = SimpleNamespace(register=Mock(return_value=handle), unregister=Mock())
    batch = SimpleNamespace(worker=worker, close=Mock(), launch=Mock(), wait=Mock(side_effect=TimeoutError("fence")))
    context = Mock()
    context.__enter__ = Mock(return_value=batch)
    context.__exit__ = Mock(return_value=False)
    columns = SimpleNamespace(layout=[], signature=[], args=object(), used={})
    monkeypatch.setattr(draft, "SramBinding", lambda w: context)
    monkeypatch.setattr(draft, "_bind", lambda *_, **__: (columns, (), (), {}))
    monkeypatch.setattr(draft, "build", Mock(return_value=[]))
    monkeypatch.setattr(draft, "_compile", Mock(return_value=object()))
    if failure == "close":
        batch.close.side_effect = RuntimeError("reclamation")
    else:
        worker.unregister.side_effect = RuntimeError("registration")

    with pytest.raises(TimeoutError, match="fence"), draft.deploy(worker, build_dir=tmp_path) as request:
        draft.run(request, None, None)
    batch.wait.assert_called_once()
    batch.close.assert_called_once()
    if failure == "close":
        assert worker._dsv41_pending == (batch, handle)
        worker.unregister.assert_not_called()
        assert not hasattr(worker, "_dsv41_lost_registration")
    else:
        worker.unregister.assert_called_once_with(handle)
        assert worker._dsv41_lost_registration == [(handle, "RuntimeError", "registration")]
        assert not hasattr(worker, "_dsv41_pending")
    with pytest.raises(RuntimeError, match="teardown"), draft.deploy(worker, build_dir=tmp_path):
        pytest.fail("poisoned Draft worker reused")
    with pytest.raises(RuntimeError, match="teardown"):
        swa.run_moe(worker, None, None, None, None, inputs=None)
    assert worker.unregister.call_count == int(failure == "unregister")
    draft.build.assert_called_once()


@pytest.mark.parametrize("failure", ["close", "unregister"])
def test_moe_failure_blocks_drafter(monkeypatch, tmp_path, failure):
    handle = object()
    worker = SimpleNamespace(register=Mock(return_value=handle), unregister=Mock())
    run = SimpleNamespace(finalized=False)
    batch = SimpleNamespace(
        worker=worker, close=Mock(), launch=Mock(return_value=run), wait=Mock(side_effect=TimeoutError("timeout"))
    )
    context = Mock()
    context.__enter__ = Mock(return_value=batch)
    context.__exit__ = Mock(return_value=False)
    batch.callback = Mock()
    batch.close.side_effect = lambda: batch.callback.call_args.args[0]()
    monkeypatch.setattr(swa, "SramBinding", lambda w: context)
    monkeypatch.setattr(swa.ffn, "prepare_draft_inputs", Mock(return_value={}))
    monkeypatch.setattr(swa, "prepare_moe", Mock(return_value={}))
    monkeypatch.setattr(swa, "moe_arguments", Mock(return_value=object()))
    monkeypatch.setattr(draft, "build", Mock(return_value=[]))
    if failure == "close":
        batch.close.side_effect = RuntimeError("reclamation")
    else:
        worker.unregister.side_effect = RuntimeError("registration")

    with draft.deploy(worker, build_dir=tmp_path) as request:
        with pytest.raises(TimeoutError, match="timeout"):
            swa.run_moe(worker, None, None, None, None, inputs=None)
        with pytest.raises(RuntimeError, match="teardown"), request(None, None):
            pytest.fail("a Draft deployment cannot reuse an isolated worker")
    assert batch.wait.call_count == 2
    assert all(args == (run,) and kwargs == {"timeout": 1200} for args, kwargs in batch.wait.call_args_list)
    batch.close.assert_called_once()
    if failure == "close":
        assert worker._dsv41_pending == (batch, handle)
        worker.unregister.assert_not_called()
    else:
        assert worker._dsv41_lost_registration == [(handle, "RuntimeError", "registration")]
        worker.unregister.assert_called_once_with(handle)
