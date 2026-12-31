# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The device sampling decision belongs to one execution."""

import pytest

from tests.support.chip_frequency import check_frequency_window, frequency_decisions


def test_frequency_eager_cannot_cover_a_missing_replay(tmp_path):
    logs = tmp_path / "debug/device-0"
    logs.mkdir(parents=True)
    (logs / "run.log").write_text(
        "AI Core frequency seq=1 cpu=4 queries=1 points=1 max_hal_ticks=20\n"
        "AI Core frequency seq=2 cpu=5 queries=1 points=1 max_hal_ticks=21\n"
        "AI Core frequency seq=3 skipped=no_verified_idle_core\n"
        "AI Core frequency seq=4 cpu=5 queries=0 points=0 max_hal_ticks=0\n"
        "AI Core frequency seq=5 cpu=4 queries=1 points=0 max_hal_ticks=20\n"
    )
    decisions = frequency_decisions(tmp_path)

    def check(sequence, samples):
        end = {"sequence": sequence, "start_cycle": 100, "end_cycle": 200}
        raw = {
            "metadata": {"collection": {"execution_end": end}},
            "soc_frequency": {"period_ns": 1_000_000, "aicore_mhz": samples},
        }
        check_frequency_window(raw, decisions)

    check(1, [[101, 1650]])
    with pytest.raises(AssertionError):
        check(2, [])
    check(3, [])
    check(4, [])
    with pytest.raises(AssertionError, match="No valid AI Core frequency"):
        check(5, [])
    with pytest.raises(AssertionError, match="Missing frequency decision"):
        check(6, [])
