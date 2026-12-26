# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full native L0 execution and original complete output observation."""

import json
from unittest.mock import patch

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

from ....common.topology import FA_GROUPS, physical_core_id
from ...common.graph_dependencies import assert_front_branch_independence
from ...common.layer_outputs import audit_layer_arguments, check, collect
from .. import context


def audit_launch(binding, arguments):
    """Match the submitted root and reconstructed fields to the prepared SRAM operands."""
    stages = binding.stages
    memory = binding.worker.device_memory()
    cores = tuple(
        dict.fromkeys(
            (*stages["front"]["physical_cores"], *(core for row in binding.stage_placements.values() for core in row))
        )
    )
    assert arguments.tensor_count() == len(cores) and arguments.scalar_count() == 0
    for index, core in enumerate(cores):
        window = memory.get_base_addr(coreid=core)
        assert arguments.tensor(index).buffer.identity == window.identity, core
    audit_layer_arguments(binding, arguments)
    front, attention = stages["front"], stages["swa"]
    for rank, group in enumerate(FA_GROUPS):
        for lane, owner in enumerate(group):
            shard = owner // 30
            q, w = attention["plans"][rank // 2, rank % 2, lane][:2]
            query, window = (front["outputs"][name] for name in ("query", "window"))
            assert q is query["operands"][shard][physical_core_id(owner, query.get("physical_cores"))]
            assert w is window["operands"][shard][physical_core_id(owner, window.get("physical_cores"))]


def _save_intermediates(worker, binding, work):
    """Observe actual shared-path outputs to locate the first numerical divergence."""
    arrays = {}
    for name, endpoints in binding.stages["front"].outputs.items():
        if name not in ("query", "projected_query", "qr_input", "norm", "coefficients"):
            continue
        owners = sorted(endpoints)
        arrays[f"front_{name}_owners"] = np.array(owners)
        arrays[f"front_{name}"] = np.stack(
            [read(worker, endpoints[owner], "bf16" if name != "coefficients" else "<f4", (-1,)) for owner in owners]
        )
    for module, stage, shapes in (
        (wo_input, "wo_input", {"codes": ("u1", (8, 4096)), "scales": ("u1", (8, 128))}),
        (wo_projection, "wo_projection", {"attention_out": ("bf16", (8, 64))}),
        (hc_ffn, "hc_ffn", {"post_z": ("bf16", (32, 64)), "xffn": ("bf16", (8, 64)), "ffn_coeff": ("<f4", (8, 24))}),
    ):
        for name, endpoints in module.output_bindings(worker, binding.stages[stage]).items():
            dtype, shape = shapes[name]
            arrays[f"{stage}_{name}"] = np.stack([read(worker, endpoint, dtype, shape) for endpoint in endpoints])
    endpoints = binding.stages["swa"].output_endpoints
    arrays["swa"] = np.stack([read(worker, endpoint, "bf16", (32, 512)) for endpoint in endpoints]).reshape(8, 64, 512)
    np.savez_compressed(work / "intermediates.npz", **arrays)


def check_graphs(work, *, engram=False):
    graph_checks = {
        str(path.relative_to(work)): assert_front_branch_independence(path)
        for path in sorted((work / "capture").rglob("deps.json"))
    }
    assert len(graph_checks) == 1, "one dependency graph is required for L0"
    for name in graph_checks:
        doc = json.loads((work / name).read_bytes())
        indexes = {kid: str(t["task_id"]) for t in doc["tasks"] for kid in t["kernel_ids"] if kid > 0}
        assert (104 in indexes) == engram
        if engram:
            edges = [(str(edge["pred"]), str(edge["succ"])) for edge in doc["edges"] if edge["source"] == "explicit"]
            assert edges.count((indexes[104], indexes[201])) == 1
    (work / "graph-checks.json").write_text(json.dumps(graph_checks, indent=2) + "\n")


def run_case(case, work, *, platform, device_id, chip_level=0):
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(0, case)
    expected = context.reference(inputs)
    built = program.build(build_dir=work / "build")
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(work / "capture")
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, inputs, built=built, config=config)
        try:
            submit.assert_called_once()
            audit_launch(binding, submit.call_args.args[1])
            assert binding.completion.finalized and len(binding.runs) == 1
            for name in ("gate", "ffn"):
                assert set(binding.stages[name]["owners"]) == {physical_core_id(owner) for owner in range(120)}
            specs = {
                name: dict(
                    owners=list(range(len(binding.outputs[name]))),
                    endpoints=binding.outputs[name],
                    storage_dtype="bf16" if name == "engram_y" or name.endswith("_result") else value.dtype.str,
                )
                for name, value in expected.items()
            }
            actual = collect(worker, binding, expected, specs=specs)
            checks = check(actual, expected)
            check_graphs(work, engram="engram_y" in expected)
            evidence = dict(
                layer=inputs.options["layer"],
                case=case,
                checks=checks,
                functional=dict(attention_sources=True, gate_ffn_devices=True),
                output_names=sorted(actual),
                runs=len(binding.runs),
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            failures = {name: result for name, result in checks.items() if not result["passed"]}
            assert not failures, failures
            return evidence
        finally:
            binding.batch.close()
