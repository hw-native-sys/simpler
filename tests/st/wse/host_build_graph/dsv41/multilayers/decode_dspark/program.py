# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One M=8 Target verification followed by three Draft layers and BF16 base scores."""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from ...layers.lm_head.program import build_head, run_head
from ...operators.embedding.program import ROWS, embed, require_ids
from ...operators.embedding.program import build as build_embedding
from ..dspark_drafter import program as drafter
from ..l0_l39.program import deploy

# ── Execution ─────────────────────────


def run(worker, ids, samples, weights, *, build_dir, draft_config=None, eos=None, budget=None, position_limit=None):
    """Publish results only after the Target and every required Draft batch retires."""
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed Decode reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed Decode registration requires Worker teardown")
    ids = require_ids(ids)
    root = Path(build_dir)
    embedding = build_embedding(root / "embedding")
    head = build_head(target=True, build_dir=root / "head")

    boundary = embed(worker, ids, weights["embedding"], valid_rows=ROWS, chip=embedding)
    with deploy(
        worker, samples, device_ids=None, build_dir=root / "target", boundary=boundary, capture_hidden=True
    ) as model:
        x, pre_mix, f = model.target_outputs()
        peak = max(model.peak_bytes.values())

    p, h, z = run_head(worker, x, pre_mix, *weights["head"], target=True, chip=head, debug=True)
    decision = accept(ids, p, eos=eos, budget=budget, position_limit=position_limit)

    draft = None
    if not decision.finished:
        block = drafter.prepare(decision.anchor, f, decision.n)
        with drafter.deploy(worker, build_dir=root / "draft") as request:
            draft = drafter.run(request, block, weights["draft"], config=draft_config)

    return dict(
        predictions=p,
        decision=decision,
        features=f,
        x=x,
        pre_mix=pre_mix,
        h=h,
        z=z,
        draft=draft,
        peak_bytes=peak,
    )


# ── Results ───────────────────────────


class Decision(NamedTuple):
    matched: int
    emitted: np.ndarray
    stop_reason: str | None

    @property
    def anchor(self):
        return int(self.emitted[-1])

    @property
    def position(self):
        return ROWS + self.n

    @property
    def finished(self):
        return self.stop_reason is not None

    @property
    def n(self):
        return len(self.emitted)


def accept(ids, predictions, *, eos=None, budget=None, position_limit=None):
    """Count consecutive hits, then truncate at the first terminal output.

    The position limit is exclusive and uses the Draft history origin.
    The caller must have room to emit at least one Token.
    """
    ids = require_ids(ids)
    predictions = require_ids(predictions)
    matched = 0
    while matched < ROWS - 1 and predictions[matched] == ids[matched + 1]:
        matched += 1
    length = matched + 1
    ends = []
    if eos is not None:
        end = np.flatnonzero(predictions[:length] == eos)
        if end.size:
            ends.append((int(end[0]) + 1, "eos"))
    if budget is not None:
        ends.append((budget, "budget"))
    if position_limit is not None:
        ends.append((position_limit - ROWS, "position"))
    reason = None
    for count, kind in ends:
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("an active request must allow at least one emitted Token")
        if count < length or (count == length and reason is None):
            length, reason = int(count), kind
    emitted = predictions[:length].copy()
    return Decision(matched, emitted, reason)
