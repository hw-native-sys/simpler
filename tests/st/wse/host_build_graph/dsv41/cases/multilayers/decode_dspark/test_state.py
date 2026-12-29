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
    ],
)
def test_terminal(kwargs, length, reason, tmp_path):
    # Stub only Target computation. Leave the actual decision and Draft path installed.
    worker = Mock()
    ids = np.arange(8, dtype=np.int32)
    model = Mock(peak_bytes={0: 1})
    model.target_outputs.return_value = (None, None, None)
    with (
        patch.object(program, "build_embedding"),
        patch.object(program, "build_head"),
        patch.object(program, "embed"),
        patch.object(program, "deploy", return_value=nullcontext(model)),
        patch.object(program, "run_head", return_value=(ids + 1, None, None)),
        patch.object(program.drafter, "build", wraps=program.drafter.build) as build,
    ):
        result = program.run(worker, ids, [], dict(embedding=None, head=()), build_dir=tmp_path, **kwargs)
        build.assert_not_called()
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
