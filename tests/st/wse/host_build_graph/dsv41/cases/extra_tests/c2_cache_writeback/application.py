# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source C2 cache writeback deployment over native public producer interfaces."""

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import verify_full_scan
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program
from tests.st.wse.host_build_graph.dsv41.operators.k import program as c1_cache

from . import golden

INTERFACE_VERSION = 2
cases = ("single_page", "cross_page_two_batches", "key_midpoints", "scan_top512", "delayed_index_writer")
final_checks = {"selection": golden.check_selection}

CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_BLOCK = 114


def deploy(worker, inputs, *, built, config, device_ids, scope_owners, k_members=None):
    """Keep every real K operand, observed cache row and optional score until the final read."""
    copies = tuple(range(8)) if "query" in inputs else CACHE_OWNERS
    members = tuple(scope_owners[:8] if k_members is None else k_members)
    plan = program.prepare(
        worker,
        inputs,
        built,
        device_ids=device_ids,
        rows=4,
        scope=scope_owners,
        replicas=copies,
        probe=PROBE_BLOCK,
        k_members=members,
        k_owner=members[0],
    )
    program.launch(plan, config=config)
    outputs = c1_cache.cache_outputs(plan.cache.main, plan.cache.index, page_tables=False)
    outputs["compressed_pool"] = dict(outputs["compressed_pool"], owners=(0,))
    for batch, (key, probe) in enumerate(zip(plan.keys, plan.probes, strict=True)):
        outputs[f"records_{batch}"] = dict(endpoints=(key.outputs["records"],), dtype="u1", shape=(4, 68))
        outputs[f"k_input_{batch}"] = dict(endpoints=key.outputs["input_k64"], dtype="bf16", shape=(128, 64))
        if "latent" in inputs:
            outputs[f"key_rope_{batch}"] = dict(endpoints=(key.outputs["rope"],), dtype="bf16", shape=(4, 128))
        outputs[f"latest_{batch}"] = dict(
            owners=(scope_owners[PROBE_BLOCK],), endpoints=(probe.result,), dtype="u1", shape=(16, 68)
        )
    scan_report = None
    if plan.scan is not None:
        ordered = sorted((owner, (t, s)) for t, group in enumerate(LI_GROUPS) for s, owner in enumerate(group))
        for name, dtype, shape in (("scan_q", "u1", (1, 2176)), ("scan_weights", "bf16", (1, 32))):
            fields = plan.projection.scan_inputs[name]
            outputs[name] = dict(endpoints=tuple(fields[k] for _, k in ordered), dtype=dtype, shape=shape)
        outputs.update({name: plan.scan.output_addresses[name] for name in ("scan_scores", "selected_positions")})
        scan_report = dict(
            delivery_members=len(outputs["scan_q"]["endpoints"]), retrieval=verify_full_scan(worker, plan.scan)
        )
    return outputs, plan, scan_report


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected, exact=True)
    if "query" in inputs:
        errors, count = final_checks["selection"](
            case, {name: actual[name] for name in ("selected_positions", "scan_scores")}
        )
        if errors or not count:
            raise AssertionError(errors or "missing selection observations")
