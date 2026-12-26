# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer K on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.k import application, golden, pipeline_case
from tests.st.wse.host_build_graph.dsv41.cases.k.runner import _binding_mode, _check_cache, _check_reductions
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.k import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case",
    [
        *application.cases,
        "four_pe_tree",
        "remapped_pipeline",
        "local",
        "external",
        "external_143",
        "latent",
        "cache",
        "prefix",
    ],
)
def test_k(case, tmp_path, st_platform, st_device_ids):
    resident = case in ("local", "external", "external_143", "latent", "cache", "prefix")
    pipeline = resident or "pipeline" in case
    ref = pipeline_case if pipeline else golden
    source_case = {"four_pe_tree": "tree_sensitive", "remapped_pipeline": "pipeline"}.get(case, case)
    inputs = ref.make_inputs("pipeline" if resident else source_case)
    expected = ref.reference(inputs)
    placement = None
    if case == "remapped_pipeline":
        # Move the eight ordered members to Core 143's region.
        placement = list(physical_core_id(owner) for owner in range(CORES))
        placement[:8], placement[-8:] = [143, *placement[-7:]], placement[:8]
    elif case == "external_143":
        placement = tuple(physical_core_id(owner) for owner in range(CORES))
    postprocess = "four_pe" if case == "four_pe_tree" else "single_pe_sram"
    compiled = program.build(build_dir=tmp_path / "build", k_postprocess=postprocess)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        fixture, cache = (), None
        if resident:
            inputs, producer, cache = _binding_mode(
                worker, inputs, case, (worker.device_memory(),), device_ids=st_device_ids
            )
            fixture = producer or ()
        binding = program.prepare(worker, inputs, placement=placement, producer=fixture)
        if case == "local":
            assert binding.cores == tuple(range(10, 18))
            assert binding.delivery is None
            assert all(
                binding.fields[rank, "x"] is inputs["input_bindings"][member]
                for rank, member in enumerate(binding.members)
            )
        entry = compiled.register(binding)
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        run = binding.launch(entry, config)
        binding.finish(run, timeout=120)
        if pipeline:
            rank = binding.members.index(binding.owner)
            rows = inputs["x"].shape[0]
            outputs = {
                "k_pipeline_partial": read(worker, binding.fields[rank, "partial"], "<f4", (128, 128))[:rows][None],
                "k_pipeline_rope": read(worker, binding.outputs["rope"], "bf16", (rows, 128))[None],
                "k_pipeline_output": read(worker, binding.outputs["output"], "bf16", (rows, 128))[None],
                "k_pipeline_records": read(worker, binding.outputs["records"], "u1", (rows, 68))[None],
            }
        else:
            spec = {
                "reduced": ((3, 128), "<f4"),
                "gamma": ((1, 128), "bf16"),
                "sine": ((3, 64), "<f4"),
                "cosine": ((3, 64), "<f4"),
                "ht": ((128, 128), "bf16"),
                "rope": ((3, 128), "bf16"),
                "output": ((3, 128), "bf16"),
                "records": ((3, 68), "u1"),
                "payload": ((3, 64), "u1"),
                "scales": ((3, 4), "u1"),
            }
            outputs = {
                name: read(worker, binding.outputs[name], dtype, shape)[None] for name, (shape, dtype) in spec.items()
            }
        for name, values in expected.items():
            np.testing.assert_array_equal(outputs[name], values)
        if resident:
            _check_reductions(worker, binding)
            if cache is not None:
                _check_cache(worker, cache, inputs)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        graph = json.loads((tmp_path / "capture/deps.json").read_text())
        (task,) = (item for item in graph["tasks"] if (4 if pipeline else 0) in item["kernel_ids"])
        task_id = str(task["task_id"])
        active = [core for core, row in enumerate(calendar["cores"]) if any(str(job["task"]) == task_id for job in row)]
        assert tuple(active) == tuple(sorted(binding.cores))
        assert len(active) == (8 if pipeline else 1)
        if case == "remapped_pipeline":
            assert 143 in binding.cores
        if case == "external_143":
            assert calendar["cores"][143] and 143 not in binding.cores
        entry.retire(run)
        binding.batch.close()
