# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise both C1 writers and immediately read each published index replica."""

from pathlib import Path

from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import interleaved_owner
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program
from tests.st.wse.host_build_graph.dsv41.operators.k import program as c1_cache

from . import golden

INTERFACE_VERSION = 2
cases = ("single_page", "cross_page", "cross_page_two_batches", "key_midpoints")
CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_OWNER = 114


def deploy_cache_chain(worker, inputs, *, work, pto_isa_root=None, chip_level=0, device_ids=(0,)):
    work = Path(work)
    built = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root)
    scope = tuple(interleaved_owner(i) for i in range(120))
    plan = program.prepare(
        worker,
        inputs,
        built,
        device_ids=device_ids,
        rows=8,
        scope=scope,
        replicas=CACHE_OWNERS,
        probe=PROBE_OWNER,
        k_members=golden.K_MEMBERS,
        k_owner=3,
    )
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(work / "capture")
    program.launch(plan, config=config)
    outputs = c1_cache.cache_outputs(plan.cache.main, plan.cache.index, page_tables=False)
    for batch, (key, probe) in enumerate(zip(plan.keys, plan.probes, strict=True)):
        outputs[f"latest_{batch}"] = dict(endpoint=probe.result, shape=(1, 16, 68))
        outputs[f"normalized_{batch}"] = dict(
            endpoints=tuple(plan.compressor.fields[r, f"row{batch}"] for r in range(8)), shape=(8, 1, 1024)
        )
        outputs[f"k_input_{batch}"] = dict(
            endpoints=tuple(key.outputs["input_k64"][key.members.index(owner)] for owner in sorted(key.members)),
            dtype="bf16",
            shape=(8, 128, 64),
        )
        outputs[f"records_{batch}"] = dict(endpoint=key.outputs["records"], shape=(1, 8, 68))
    return outputs, plan


def example(case, run, compare):
    inputs = golden.make_inputs("cross_page_two_batches" if case == "cross_page" else case)
    if case == "cross_page":
        inputs["batches"] = inputs["batches"][:1]
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected, exact=True)
