# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference from the eight residual inputs through the FA query and window replicas."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import window_qkv, window_records
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import fixture, qr_fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc
from tests.st.wse.host_build_graph.dsv41.cases.qa_norm import golden as qa
from tests.st.wse.host_build_graph.dsv41.cases.window_cache import golden as cache
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import golden as qkv
from tests.st.wse.host_build_graph.dsv41.common.topology import FA_GROUPS

CASES = ("component_chain", "compensated_component_chain", "duplicate_window_slots", "swapped_cores")
FA_OWNERS = tuple(owner for members in FA_GROUPS for owner in members)
# Each view is indexed by logical rank except the two FA outputs, which use physical die owners.
OUTPUTS = dict(
    y=(range(80), (8, 64), "bf16"),
    norm=(range(80), (8, 64), "bf16"),
    q=(range(80), (8, 64), "u1"),
    qscale=(range(80), (8, 2), "u1"),
    qa=(range(80), (8, 1280), "bf16"),
    coefficients=(range(80), (8, 24), "f4"),
    qr_codes=(range(80), (128,), "u1"),
    qr_scale_shards=(range(80), (4,), "u1"),
    qr_input=(range(64), (8, 1280), "u1"),
    qr_scales=(range(64), (8, 40), "u1"),
    projected_query=(range(64), (8, 512), "bf16"),
    kv_codes=(range(40), (8, 128), "u1"),
    kv_scales=(range(40), (8, 4), "u1"),
    kv_sum=(range(40), (8, 512), "f4"),
    kv_shards=(range(32), (136,), "u1"),
    query=(FA_OWNERS, (32, 512), "bf16"),
    window=(FA_OWNERS, (256, 544), "u1"),
)


def make_inputs(case):
    if case not in CASES:
        raise ValueError(f"unknown mla_prolog case: {case}")
    operands = fixture(41080)
    gamma, _ = qr_fixture(41080)
    options = {name: str(generated(name)) for name in ("projection", "kv_projection", "rotation", "kv_norm")}
    options["cache_capture"] = str(generated("window-20"))
    if case == "duplicate_window_slots":
        options.update(layer=0, rotated_cache_by_layer={"0": str(generated("window-20-duplicate"))})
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
    window = cache_inputs.pop("initial").copy()
    slots = cache_inputs.pop("slots")
    records = window_records(**cache_inputs)
    # Four ranks supply one token. Each rank stores its 128 codes followed by four BF16 scales.
    shards = np.concatenate((records[:, :512].reshape(32, 128), records[:, 512:].reshape(32, 8)), axis=1)
    for slot, record in zip(slots, records, strict=True):
        window[slot] = record
    return dict(
        front=front,
        qr_codes=qr_codes,
        qr_scales=qr_scales,
        projected=projected,
        kv_shards=shards,
        window=window,
        window_slots=slots,
    )


def _check_layout(actual):
    results = {}
    for name, (owners, shape, dtype) in OUTPUTS.items():
        views = actual.get(name, {})
        if set(views) != set(owners):
            results[name] = dict(passed=False, elements=0, unexpected_or_missing=sorted(set(views) ^ set(owners)))
        for rank, value in views.items():
            if value.shape != shape or value.dtype != np.dtype("f4" if dtype == "bf16" else dtype):
                results[f"{name}_{rank}"] = dict(passed=False, elements=0, shape=value.shape, dtype=value.dtype.str)
    return results


def check(actual, expected):
    results = _check_layout(actual)
    if results:
        return results
    for name, tolerance in (("y", hc.HC_BF16), ("norm", hc.RMS_BF16), ("q", None), ("qscale", None)):
        value = hc.gather(actual[name]).transpose(1, 0, 2).reshape(8, -1)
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
    for source, target, name in (("qr_codes", "qr_input", "qr_codes"), ("qr_scale_shards", "qr_scales", "qr_scales")):
        value = hc.gather(actual[source]).reshape(expected[name].shape)
        results[source] = qa.measure(value, expected[name])
        for rank, replica in actual[target].items():
            results[f"{target}_{rank}"] = qa.measure(replica, expected[name])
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
    results["kv_shards"] = cache.measure(cache.gather(actual["kv_shards"]), expected["kv_shards"])
    slots = expected["window_slots"]
    expected_fields = cache.fields(expected["window"], slots)
    for owner in actual["query"]:
        value = actual["window"][owner]
        results[f"window_{owner}"] = cache.measure(value, expected["window"])
        for name, field in cache.fields(value, slots).items():
            results[f"{name}_{owner}"] = cache.measure(field, expected_fields[name], cache.RULES[name])
    return results


def check_precision(case, views, *, observations=None):
    results = check(views, reference(make_inputs(case)))
    if observations is not None:
        observations.update(results)
    errors = [f"{case} {name}: {value}" for name, value in results.items() if not value["passed"]]
    return errors, sum(value["elements"] for value in results.values())
