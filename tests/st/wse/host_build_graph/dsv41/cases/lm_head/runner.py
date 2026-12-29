# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import json
from collections import defaultdict

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, TensorArgType, TensorTransfer

from ..common.native_validation import read
from . import application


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


def check_operands(binding):
    args = binding.root_args
    roles = [TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.INPUT, TensorArgType.INPUT] * 120
    assert (args.tensor_count(), args.scalar_count()) == (len(roles), 15)
    for index, expected in enumerate(roles):
        assert args.tag(index) == expected and args.transfer(index) == TensorTransfer.NONE
        assert not args.no_dep(index)
    for rank in range(120):
        first, end = (16 * (8080 * i // 120) for i in (rank, rank + 1))
        assert binding.widths[rank] == end - first
        source, output, directory = (binding.fields[rank, name] for name in ("source", "partial", "directory"))
        assert output.nbytes == 16 * (end - first)
        assert output.address.base == source.address.base + source.nbytes
        assert directory.address.base == output.address.base + output.nbytes
        assert output.core == source.core == directory.core == binding.placement[rank][1]


def run_case(case, tmp_path, st_platform, st_device_ids, *, program, placement=None):
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        work = tmp_path / "build"

        def run(inputs):
            binding = program.prepare(worker, inputs, placement=placement)
            check_operands(binding)
            entry = program.build(build_dir=work).register_device(binding, work)
            config = CallConfig()
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / "capture")
            binding.batch.wait(binding.launch(entry, config), timeout=1200)
            calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
            assert {job["task"] for row in calendar["cores"] for job in row} == {0}
            assert [i for i, row in enumerate(calendar["cores"]) if row] == sorted(
                core for _, core, _ in binding.placement
            )
            result = defaultdict(list)
            for rank, width in enumerate(binding.widths):
                result[width].append(read(worker, binding.fields[rank, "partial"], "bf16", (8, width)))
            binding.batch.close()
            worker.unregister(entry)
            return {f"partial_{width}": np.stack(parts) for width, parts in result.items()}

        application.example(case, run, compare)
