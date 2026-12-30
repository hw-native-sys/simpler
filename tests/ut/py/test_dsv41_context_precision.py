# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the resident precision boundaries independently of the model calculation."""

from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import inputs as context_1k


def test_resident_precision_boundaries(monkeypatch, tmp_path):
    layers = (20, 24, 25)
    np.array([1], "<u4").tofile(tmp_path / "slots.bin")
    inputs = {layer: SimpleNamespace(options={"cache_capture": tmp_path}) for layer in layers}
    reference = {}
    for layer in layers:
        for field in ("x", "pre_mix"):
            reference[f"l{layer}_{field}"] = np.ones((2, 2, 4), "<f4")
        if layer != 20:
            reference[f"l{layer}_slot0_result"] = np.ones((2, 2, 4), "<f4")
            reference[f"l{layer}_weights"] = np.ones((2, 1, 6), "<f4")
            window = np.full((2, 2, 544), 0x38, "u1")
            window[:, :, 512:].view("<u2")[:] = 0x3F80
            reference[f"l{layer}_window"] = window

    monkeypatch.setattr(golden, "make_short_inputs", lambda case: inputs)
    monkeypatch.setattr(golden, "reference", lambda sample: reference)
    monkeypatch.setattr(context_1k, "make_inputs", lambda case: inputs)
    monkeypatch.setattr(golden, "evaluate_1k", lambda sample: (reference, {}))

    def compare(name, value):
        shards = {name: dict(enumerate(value))}
        short = golden.check_precision("l20_l24_l25", shards)
        long_inputs = context_1k.make_inputs("l20_l24_l25")
        assert golden.compare_precision(shards, long_inputs, golden.evaluate_1k(long_inputs)[0]) == short
        assert short[1] == value.size
        return short[0]

    limits = {
        "l20_x": 0.008,
        "l24_x": 0.01,
        "l25_x": 0.03,
        "l24_slot0_result": 0.025,
        "l25_slot0_result": 0.065,
        "l24_weights": 0.00082,
        "l25_weights": 0.0061,
    }
    for name, expected in reference.items():
        assert not compare(name, expected)
        if name.endswith("_window"):
            # Each changed FP8 code adds 1/8 to a unit value in a 512-element row.
            for slot, width in ((0, 1), (1, 1), (1, 3), (1, 4), (1, 99), (1, 100), (1, 512)):
                value = expected.copy()
                value[:, slot, :width] += 1
                max_width = 3 if name == "l24_window" else 99
                assert bool(compare(name, value)) == (slot == 0 or width > max_width)
        else:
            limit = 0.008 if name.endswith("_pre_mix") else limits[name]
            for factor in (0.99, 1.01):
                value = expected.copy()
                if name.endswith("_result"):
                    value[:, 0] += limit * factor
                else:
                    value += limit * factor
                assert bool(compare(name, value)) == (factor > 1)
            assert compare(name, expected * 2)

    for name in ("l24_window", "l25_pre_mix"):
        differing = reference[name].copy()
        differing[1, 1, 0] += 1
        assert compare(name, differing)
