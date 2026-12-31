# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Whole LM head on one Device."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, TensorArgType, TensorTransfer

from tests.st.wse.host_build_graph.dsv41.cases.operators.lm_head import golden, inputs
from tests.st.wse.host_build_graph.dsv41.operators.lm_head import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", inputs.cases)
def test_lm_head(case, tmp_path, st_platform, st_device_ids):
    run_case(case, tmp_path, st_platform, st_device_ids)


def test_lm_head_placement_remapped(tmp_path, st_platform, st_device_ids):
    cores = tuple(30 * (owner // 30) + owner % 30 for owner in range(120))
    run_case("full_vocabulary", tmp_path, st_platform, st_device_ids, placement=(119, *cores[1:-1], 0))


def run_case(case, tmp_path, st_platform, st_device_ids, *, placement=None, repetitions=1):
    sample = inputs.make_inputs(case)
    expected = golden.reference(sample)
    chip = program.build(st_platform, build_dir=tmp_path / "build")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for _ in range(repetitions):
            with program.prepare(worker, sample, placement=placement) as binding:
                check_operands(binding, placement)
                sentinel = 0xA5 if placement is None else 0x5A
                for rank in range(120):
                    output = binding.fields[rank, "partial"]
                    worker.copy_to(output.address, bytearray([sentinel]) * output.nbytes)
                binding.root_args.set_tag(1, TensorArgType.INOUT)
                with pytest.raises(ValueError, match="LM operands changed"):
                    program.run(binding, chip, CallConfig())
                binding.root_args.set_tag(1, TensorArgType.OUTPUT_EXISTING)
                config = CallConfig()
                config.enable_dep_gen = True
                config.output_prefix = str(tmp_path / "capture")
                result = program.run(binding, chip, config)
                encoded = program.encode_bf16(sample["x"])
                for rank in range(120):
                    source = binding.fields[rank, "source"]
                    assert program.read_bytes(worker, source.address, source.nbytes) == encoded
                calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
                assert {job["task"] for row in calendar["cores"] for job in row} == {0}
                assert [i for i, row in enumerate(calendar["cores"]) if row] == sorted(
                    core for _, core, _ in binding.placement
                )
                for name, value in expected.items():
                    golden.compare(result[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)


def check_operands(binding, placement):
    args = binding.root_args
    roles = [TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INPUT] * 120
    assert (args.tensor_count(), args.scalar_count()) == (len(roles), 15)
    for index, expected in enumerate(roles):
        assert args.tag(index) == expected and args.transfer(index) == TensorTransfer.NONE
        assert not args.no_dep(index)
    for rank in range(120):
        first, end = (16 * (8080 * i // 120) for i in (rank, rank + 1))
        assert binding.widths[rank] == end - first
        source, output = (binding.fields[rank, name] for name in ("source", "partial"))
        assert output.nbytes == 16 * (end - first)
        assert output.address.base == source.address.base + source.nbytes
        assert output.core == source.core == binding.placement[rank][1]
        core = 30 * (rank % 4) + rank // 4 if placement is None else placement[30 * (rank % 4) + rank // 4]
        weight = binding.fields[rank, "w"]
        assert source.nbytes == 81920 and weight.nbytes == 10240 * (end - first)
        assert weight.address.identity != source.address.identity
        assert source.core == weight.core == core
        assert (args.scalar(rank // 8) >> (8 * (rank % 8))) & 255 == core
        for index, endpoint in enumerate((source, output, weight), start=3 * rank):
            assert args.tensor(index) == endpoint.tensor()
