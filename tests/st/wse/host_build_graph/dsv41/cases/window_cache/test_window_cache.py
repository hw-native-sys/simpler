# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole original cases; all operator math runs through native public entries."""

import json

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]
SHAPES = {"window": ((256, 544), "u1")}


@pytest.mark.parametrize("case", application.cases)
def test_window_cache(request, case, tmp_path, native_profile, st_platform, st_device_ids):
    built = {
        mode: program.build(
            st_platform,
            distributed_kv=mode == "resident",
            distributed_rotation=mode == "resident",
            build_dir=str(tmp_path / mode),
        )
        for mode in ("host", "resident")
    }
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handles = {mode: worker.register(value) for mode, value in built.items()}
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path / "trace")
        all_values = {}
        checks = set()

        def observe(mode, binding):
            count = 32 if mode == "resident" else 1
            for child in range(4):
                args = program.arguments(binding, child)
                assert args.tensor_count() == 120 + 2 * count + 3
                assert args.tensor_count() + args.scalar_count() == built[mode].sig_count
                if mode == "resident":
                    for operand, start in (("kv_sum", 120), ("rotation", 152)):
                        for rank, source in enumerate(binding["inputs"][child][operand]):
                            tensor = args.tensor(start + rank)
                            assert tensor.buffer.body == source.buffer.body
                            assert tensor.byte_offset == source.byte_offset
            for iteration in range(2):
                config.output_prefix = str(tmp_path / "trace" / mode / str(iteration))
                program.launch(worker, handles[mode], binding, config).wait(timeout=1800)

                values = {
                    name: {
                        rank: read(worker, endpoint, dtype, shape)
                        for rank, endpoint in binding.output_endpoints[name].items()
                    }
                    for name, (shape, dtype) in SHAPES.items()
                }
                if all_values:
                    for name, owners in values.items():
                        for rank, value in owners.items():
                            assert np.array_equal(value, all_values[name][rank])
                all_values.update(values)
            return values

        def run(inputs):
            with pytest.raises(ValueError, match=r"cache kv_sum shape must be \(8, 512\)"):
                program.prepare(worker, dict(inputs, kv=None), device_ids=st_device_ids)
            host = program.prepare(worker, inputs, device_ids=st_device_ids)
            observe("host", host)
            sources = host.input_endpoints
            resident = program.prepare(
                worker,
                inputs,
                device_ids=st_device_ids,
                global_offset=host.next_global_offset,
                resident={name: dict(endpoints=sources[name]) for name in ("kv_sum", "rotation")},
            )
            for name in ("kv_sum", "rotation"):
                assert resident.input_endpoints[name] == sources[name]
            return observe("resident", resident)

        def compare(actual, expected=None, *, final_check=None, atol=0, rtol=0, max_nrms=None):
            if final_check is not None:
                checks.add(final_check)
                return
            values = np.stack([actual[rank] for rank in sorted(actual)])
            assert values.shape == expected.shape
            assert values.dtype == expected.dtype
            if max_nrms is None and atol == 0 and rtol == 0:
                assert np.array_equal(values, expected)
                return
            for value, reference in zip(values, expected, strict=True):
                delta = value.astype("f8") - reference
                assert np.isfinite(delta).all()
                assert np.all(np.abs(delta) <= atol + rtol * np.abs(reference))
                if max_nrms is not None:
                    distance = np.linalg.norm(delta)
                    reference_norm = np.linalg.norm(reference.astype("f8"))
                    assert distance <= max_nrms * reference_norm

        application.example(case, run, compare)
        for check in checks:
            errors, count = application.final_checks[check](case, all_values)
            assert count > 0 and not errors, "\n".join(errors)
        (tmp_path / "validation.json").write_text(
            json.dumps(dict(case=case, repetitions=2, modes=list(built), checks=sorted(checks)), indent=2)
        )
    finally:
        worker.close()
