# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the Light Indexer chain on one Device."""

from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case,replay,remap",
    [
        ("li_chain", False, False),
        ("li_chain_bound", False, False),
        ("li_chain", True, False),
        ("li_chain_bound", False, True),
    ],
    ids=["standalone", "resident", "registration-replay", "remapped"],
)
def test_li_chain(case, replay, remap, tmp_path, st_platform, st_device_ids):
    from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain import (  # noqa: PLC0415
        application,
        program,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain.deploy import deploy  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain.runner import (  # noqa: PLC0415
        _read_outputs,
        compare,
    )

    built = program.build(build_dir=tmp_path, with_qa=case == "li_chain_bound")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            cores = tuple(physical_core_id(owner) for owner in range(CORES))
            placement = dict(q_placement=(119, *cores[1:-1], cores[0]), k_placement=cores[::-1]) if remap else {}
            binding = deploy(worker, inputs, device_ids=st_device_ids, **placement)
            entry = None
            try:
                entry = built.register(binding)
                with patch.object(worker, "copy_to", side_effect=AssertionError("LI launch reinitialized SRAM")):
                    first = entry.launch(binding)
                    entry.wait(first, timeout=300)
                    actual = _read_outputs(worker, binding, binding.producer)
                    run = first
                    if replay:
                        original = entry.handle
                        duplicate = worker.register(entry.binary)
                        try:
                            assert duplicate is not original and duplicate.digest == original.digest
                            with (
                                patch.object(entry, "handle", duplicate),
                                patch.object(
                                    worker, "_submit_locked", side_effect=AssertionError("wrong token reached submit")
                                ),
                                pytest.raises(ValueError, match="original registration"),
                            ):
                                entry.launch(binding)
                        finally:
                            program.unregister(worker, duplicate)
                        run = entry.launch(binding)
                        entry.wait(run, timeout=300)
                        assert run is not first
                        replayed = _read_outputs(worker, binding, binding.producer)
                        assert replayed.keys() == actual.keys()
                        for name, value in actual.items():
                            compare(replayed[name], value, exact=True)
                        with pytest.raises(ValueError, match="latest issued RunHandle"):
                            entry.retire(first)
                entry.retire(run)
                if replay:
                    with pytest.raises(RuntimeError, match="already retired"):
                        entry.retire(run)
            except BaseException:
                if entry is not None:
                    entry.abort()
                if getattr(worker, "_dsv41_pending", None) is None:
                    try:
                        binding.batch.close()
                    except BaseException:
                        worker._dsv41_pending = binding
                raise
            binding.batch.close()
            return actual

        application.example(case, run, compare)
