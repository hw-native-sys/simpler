# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate scoring and distribution independently at the K238 boundary."""

from ...common.deployment import EXPERT_UP
from ..common.native_validation import read
from ..common.role_frames import Audit


def _scoring(binding, sources):
    scoring = [binding["plans"][r] for r in binding["scores"]]
    assert len(set(binding["scores"])) == len(scoring) == 80
    if sources:
        places = {(source.child, source.core) for source in sources}
        assert sum("x" not in p.sizes for p in scoring) == len(places), "Gate skipped a local Xffn owner"
    return scoring


def audit(binding, calls, records=None):
    check = Audit(binding)
    plans = binding["plans"]
    cap = binding["capacity"]
    sources = binding["sources"]
    scoring = _scoring(binding, sources)
    xs = [p.endpoint("x") if "x" in p.sizes else sources[i] for i, p in enumerate(scoring)]
    scores = [p.endpoint("scores") for p in scoring]
    selected = [p.endpoint("selection") for p in scoring[:8]]
    for rank, word in check.blocks(calls, records):
        required = dict(header=76)
        score = (word >> 8) & 127
        if score < 80:
            assert binding["scores"][score] == rank
            required.update(weight=49152, scores=12288, score_peers=3200)
            check.table("score_peers", scores)
            if sources:
                source = sources[score]
                assert tuple(source.tensor.shapes) == (8, 64) and source.nbytes == 1024
                required.update(source=40)
                check.table("source", [source])
                if check.input("xffn", source, "x"):
                    required.update(x=1024)
            else:
                required.update(x=1024)
            if score < 8:
                required.update(bias=1536, scratch=6464, selection=48)
        slot = ((word >> 16) & 7) - 1
        lane = (word >> 19) & 127
        if slot >= 0:
            assert EXPERT_UP[slot][lane] == rank
            required.update(dispatch=8 + cap * 5288)
            if slot == 3 or not lane:
                required.update(full=81920)
            if lane:
                root = plans[EXPERT_UP[slot][0]]
                if slot == 3:
                    required.update(shared=40)
                    check.table("shared", [root.endpoint("full")])
                else:
                    required.update(root=40)
                    check.table("root", [root.endpoint("dispatch")])
            else:
                required.update(x_peers=3200)
                check.table("x_peers", xs)
            if slot != 3 and not lane:
                required.update(selection_peers=320, selected=384, pair=cap * 8)
                check.table("selection_peers", selected)
                count = word >> 26
                if count:
                    required.update(requests=8 * count)
                    rows = read(binding["worker"], plans[rank].endpoint("requests"), "<u4", (count, 2))
                    remote = int((rows[:, 0] != 0).sum())
                    if remote:
                        required.update(external_q=remote * 5120, external_s=remote * 160)
        check.check(required, {"scores", "scratch", "selection", "full", "selected", "pair", "dispatch"})
    result = check.result()
    assert result["physical_counts"]["weight"] == (80, 0, 0)
    assert result["physical_counts"]["dispatch"] == (108, 0, 0)
    return result
