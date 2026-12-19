# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The original full-size l2_c2_full layer case."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.application import (
    cases,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.runner import run_case
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as reuse
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import runner as successor
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_layer(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_resident_l2_to_l3(request, tmp_path, st_device_ids, monkeypatch):
    root = tmp_path / "resident"
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(root / "layers/l2_c2_full/run"))

    def consume(native):
        inputs = reuse.make_inputs("l3_c2_reuse")
        expected = reuse.reference(inputs)
        # The successor receives only the live storage and page table.
        inputs.incoming = dict(resident=native, table=inputs.incoming["table"])
        program = successor.application.program
        build = tmp_path / "consumer"
        worker = native["worker"]
        binding = program.deploy(
            worker,
            inputs,
            built=program.build(build_dir=build),
            build_dir=build,
            device_ids=st_device_ids,
            global_offset=native["storage"].next_global_offset,
        )
        assert binding.predecessor is native and len(binding.runs) == 1
        actual = successor.collect(worker, binding, expected, specs=successor.fields(binding, expected))
        checks = reuse.check(actual, expected)
        assert all(result["passed"] for result in checks.values()), checks

    run_case(
        "l2_c2_full",
        tmp_path / "producer",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        on_accepted=consume,
    )
