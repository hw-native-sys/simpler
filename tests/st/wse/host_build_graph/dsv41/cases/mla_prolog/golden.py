# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Component-chain oracle from original operator references; no full-layer claim."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import update_window, window_qkv
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import qr_fixture
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc
from tests.st.wse.host_build_graph.dsv41.cases.qa_norm import golden as qa
from tests.st.wse.host_build_graph.dsv41.cases.window_cache import golden as cache
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import golden as qkv
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS


def make_inputs(case):
    operands = hc.make_inputs("sharded")[0]
    gamma, _ = qr_fixture(41080)
    options = qkv.make_inputs("fixed_batch")["options"] | cache.make_inputs("fixed_batch")["paths"]
    return dict(front=(operands, gamma), options=options, compensated_wq_b=case == "compensated_component_chain")


def reference(inputs):
    front = hc.compute(*inputs["front"][0])
    normalized = qa.compute(front["qa"], inputs["front"][1])
    qr_codes, qr_scales = qa.mx(normalized)
    # Only this independent oracle constructs logical intermediates on the Host.
    q_inputs = dict(qr=normalized, hidden=front["norm"], options=inputs["options"])
    projected = window_qkv(**qkv.logical_inputs(q_inputs))
    cache_input = cache.make_inputs("fixed_batch")
    logical = cache.logical_inputs(cache_input)
    logical["kv"] = projected["kv_sum"]
    # The production source's rotation comes from projection capture, shared by Q and KV.
    projected_inputs = qkv.logical_inputs(q_inputs)
    window = update_window(
        logical["kv"],
        logical["gamma"],
        projected_inputs["cos"],
        projected_inputs["sin"],
        logical["initial"],
        logical["slots"],
    )
    return dict(
        front=front,
        qr_codes=qr_codes.reshape(80, 128),
        qr_scales=qr_scales.reshape(80, 4),
        projected=projected,
        window=window,
    )


def check(actual, expected):
    results = {}
    for name, tolerance in (("y", hc.HC_BF16), ("norm", hc.RMS_BF16)):
        value = np.stack([actual[name][rank] for rank in range(80)]).transpose(1, 0, 2).reshape(8, 5120)
        results[name] = hc.measure(value, expected["front"][name], tolerance)
    for name in ("qa", "coefficients"):
        replicas = actual[name]
        first = replicas[min(replicas)]
        for rank, value in replicas.items():
            if name == "qa":
                results[f"qa_{rank}"] = hc.measure(value, expected["front"][name], hc.QKV_BF16)
            else:
                for key, (observed, reference, tolerance) in hc.coefficients(value, expected["front"][name]).items():
                    results[f"{key}_{rank}"] = hc.measure(observed, reference, tolerance)
            results[f"{name}_replica_{rank}"] = hc.measure(value, first)
    for name in ("qr_codes", "qr_scales"):
        value = np.stack([actual[name][rank] for rank in range(80)]).reshape(expected[name].shape)
        results[name] = qa.measure(value, expected[name])
    projected = expected["projected"]
    for rank, value in actual["projected_query"].items():
        results[f"projected_query_{rank}"] = qkv.measure(value, projected["query"][:, rank], qkv.QKV_BF16)
    for rank, value in actual["kv_sum"].items():
        results[f"kv_sum_{rank}"] = qkv.measure(value, projected["kv_sum"], qkv.KV_ACCUMULATOR)
    for group, members in enumerate(FA_GROUPS):
        token, half = divmod(group, 2)
        for owner in members:
            results[f"query_{owner}"] = qkv.measure(
                actual["query"][owner], projected["query"][token, half * 32 : (half + 1) * 32], qkv.QKV_BF16
            )
    for owner, value in actual["window"].items():
        results[f"window_{owner}"] = cache.measure(value, expected["window"])
    return results
