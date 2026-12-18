# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint, check_launches
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.operators.lm_head import program as operator_program

from . import application


def _profile(profile):
    profile = Path(profile or os.environ["DSV41_PROFILE"])
    manifest = json.loads(profile.read_text())
    RuntimeBuilder._LIB_DIR = Path(manifest["lib_dir"])
    return manifest


def compare(actual, expected, *, atol=0, rtol=0, max_nrms=None):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    for value, reference in zip(actual, expected, strict=True):
        delta = value.astype(np.float64) - reference
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(reference))
        if max_nrms is not None:
            distance = np.linalg.norm(delta)
            norm = np.linalg.norm(reference.astype(np.float64))
            assert distance <= max_nrms * norm, (distance, norm)


def run_case(
    case,
    work,
    *,
    placement=None,
    chip_level=0,
    profile=None,
    repetitions=2,
    pto_isa_root=None,
    program=None,
    device_ids=(0, 1, 2, 3),
):
    program = operator_program if program is None else program
    _profile(profile)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    compiled = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root)
    publisher = exchange.build(build_dir=work / "exchange-build", pto_isa_root=pto_isa_root)
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            memory.get_base_addr(coreid=29)
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        handles = compiled.register(worker, [30])
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        binding = publication_handles = None

        def run(inputs):
            nonlocal binding, publication_handles
            # Each submission reuses the same operands with fresh publication dependencies.
            if binding is None:
                binding = program.prepare(worker, inputs, placement=placement, device_ids=device_ids)
                if placement is not None:
                    weights = {r: binding.fields[r, "w"] for r in range(120)}
                    resident = dict(inputs, w=weights)
                    with pytest.raises(ValueError, match="LM weight binding"):
                        program.prepare(worker, resident, device_ids=device_ids)
                    binding = program.prepare(worker, resident, placement=placement, device_ids=device_ids)
                    assert all(binding.fields[r, "w"] is weights[r] for r in weights)
                publication_handles = publisher.register(worker, binding.publication.counts)
            worker.submit(lambda orch, _args, _config: binding.launch(orch, handles, publication_handles, config)).wait(
                timeout=3600
            )
            values = {1072: [], 1088: []}
            for rank, width in enumerate(binding.widths):
                child, core, device = binding.placement[rank]
                expected = rank // 4 if placement is None else placement[rank % 4][rank // 4]
                assert (child, core) == (rank % 4, expected)
                for name in ("source", "partial", "w"):
                    check_endpoint(worker, binding.fields[rank, name], device_ids, child, core)
                assert device == device_ids[child]
                values[width].append(read(worker, binding.fields[rank, "partial"], "bf16", (8, width)))
            return {f"partial_{width}": np.stack(rows) for width, rows in values.items()}

        application.example(case, run, compare, repetitions=repetitions)
        if placement is not None:
            check_launches(config, handles[30], placement, [30] * repetitions)
        return dict(case=case, repetitions=repetitions, owners=120, participants_per_device=[30] * 4)
