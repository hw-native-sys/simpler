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
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import qa_projection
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
    weight, weight_scale = inputs["front"][0][-2:]
    # The QR byte reference follows the ordered K64 partial sums feeding the native QA normalization.
    qa_input = qa_projection(front["q"], front["qscale"], weight, weight_scale)
    normalized = qa.compute(qa_input, inputs["front"][1])
    qr_codes, qr_scales = qa.mx(normalized)
    options = inputs["options"]
    projection = qkv.logical_inputs(dict(qr=normalized, hidden=front["norm"], options=options))
    projected = window_qkv(**projection)
    capture_dir = options.get("rotated_cache_by_layer", {}).get(str(options.get("layer")), options["cache_capture"])
    cache_inputs = cache.logical_inputs(
        dict(
            paths=dict(options, cache_capture=capture_dir),
            kv=projected["kv_sum"],
            rotation=np.stack((projection["cos"], projection["sin"]), axis=2),
        )
    )
    window = update_window(**cache_inputs)
    return dict(
        front=front,
        qr_codes=qr_codes.reshape(80, 128),
        qr_scales=qr_scales.reshape(80, 4),
        projected=projected,
        window=window,
        window_slots=cache_inputs["slots"],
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
    query = qkv.gather(actual["projected_query"]).transpose(1, 0, 2)
    results["projected_query"] = qkv.measure(query, projected["query"], qkv.QKV_BF16)
    for name in ("kv_codes", "kv_scales"):
        values = qkv.gather(actual[name]).transpose(1, 0, 2).reshape(projected[name].shape)
        results[name] = qkv.measure(values, projected[name])
    kv_replicas = actual["kv_sum"]
    first_kv = kv_replicas[min(kv_replicas)]
    for rank, value in kv_replicas.items():
        results[f"kv_sum_{rank}"] = qkv.measure(value, projected["kv_sum"], qkv.KV_ACCUMULATOR)
        results[f"kv_sum_replica_{rank}"] = qkv.measure(value, first_kv)
    for group, members in enumerate(FA_GROUPS):
        token, half = divmod(group, 2)
        for owner in members:
            results[f"query_{owner}"] = qkv.measure(
                actual["query"][owner], projected["query"][token, half * 32 : (half + 1) * 32], qkv.QKV_BF16
            )
    slots = expected["window_slots"]
    expected_fields = cache.fields(expected["window"], slots)
    for owner in actual["query"]:
        value = actual["window"][owner]
        results[f"window_{owner}"] = cache.measure(value, expected["window"])
        for name, field in cache.fields(value, slots).items():
            results[f"{name}_{owner}"] = cache.measure(field, expected_fields[name], cache.RULES[name])
    return results
