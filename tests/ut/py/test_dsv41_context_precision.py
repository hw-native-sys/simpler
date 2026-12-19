# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check parity of the resident precision rules independently of the model calculation."""

from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import context_1k, golden


def test_resident_precision_matches_original(monkeypatch, tmp_path):
    # Feed the two checkers identical small CPU fixtures to isolate their verdicts.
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

    monkeypatch.setattr(golden, "make_inputs", lambda case: inputs)
    monkeypatch.setattr(golden, "reference", lambda sample: reference)
    monkeypatch.setattr(context_1k, "make_inputs", lambda case: inputs)
    monkeypatch.setattr(context_1k, "evaluate_chain", lambda sample: (reference, {}))

    def compare(name, value):
        shards = {name: dict(enumerate(value))}
        original = golden.check_precision("l20_l24_l25", shards)
        assert context_1k.check_precision("l20_l24_l25", shards) == original
        return original[0]

    for name, expected in reference.items():
        assert not compare(name, expected)
        if name.endswith("_window"):
            for slot, width in ((0, 1), (1, 1), (1, 8), (1, 128), (1, 512)):
                value = expected.copy()
                value[:, slot, :width] += 1
                errors = compare(name, value)
                if slot == 0 or width == 512:
                    assert errors
        else:
            for delta in (
                0.0008,
                0.0009,
                0.006,
                0.0062,
                0.008,
                0.0081,
                0.01,
                0.011,
                0.025,
                0.026,
                0.03,
                0.031,
                0.065,
                0.066,
            ):
                compare(name, expected + delta)
            assert compare(name, expected * 2)
    for name in ("l24_window", "l25_pre_mix"):
        differing = reference[name].copy()
        differing[1, 1, 0] += 1
        assert compare(name, differing)
