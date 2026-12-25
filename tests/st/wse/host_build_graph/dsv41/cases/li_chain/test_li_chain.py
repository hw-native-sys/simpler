# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Both original LI cases preserve all exact outputs and two-round reuse."""

import os
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application, program, runner
from .application import cases
from .deploy import deploy
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.runtime("host_build_graph"),
]


@pytest.mark.parametrize("case", cases)
def test_li_chain(request, case, tmp_path, st_device_ids):
    run_case(
        case,
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        pto_isa_root=None,
        device_ids=st_device_ids,
    )


def test_reuse_registration(request, tmp_path, st_device_ids, st_platform):
    """A second submission must not retain TaskHandles from the previous run."""
    built = program.build(st_platform, build_dir=tmp_path / "build")
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
        transport="mailbox",
    ) as worker:
        worker.init()
        inputs = application.make_inputs("li_chain")
        binding = deploy(worker, inputs, device_ids=st_device_ids)
        registration = built.register(binding)
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.enable_dep_gen = True
        for generation in range(2):
            path = tmp_path / f"run_{generation}"
            path.mkdir()
            config.output_prefix = str(path / "capture")
            with patch.object(worker, "copy_to", side_effect=AssertionError("LI launch reinitialized SRAM")):
                completion = registration.launch(binding, config)
                registration.wait(completion, timeout=1800)
            check_projection(path / "capture", st_device_ids, binding=binding, entry=registration.handle)
            application.example("li_chain", lambda _: runner._read_outputs(worker, binding, None), runner.compare)
            if generation == 0:
                first = completion
                runner.reject_registration_changes(binding, registration)
                handle = registration.handle
                duplicate = worker.register(registration.binary)
                try:
                    assert duplicate is not handle and duplicate.digest == handle.digest
                    with (
                        patch.object(registration, "handle", duplicate),
                        patch.object(
                            binding.root.batch, "launch", side_effect=AssertionError("wrong token reached submit")
                        ),
                        pytest.raises(ValueError, match="original registration"),
                    ):
                        registration.launch(binding, config)
                finally:
                    worker.unregister(duplicate)
        assert completion is not first
        with patch.object(worker, "unregister", wraps=worker.unregister) as release:
            with pytest.raises(ValueError, match="latest issued RunHandle"):
                registration.retire(first)
            release.assert_not_called()
            registration.check(binding)
            registration.retire(completion)
            assert [c.args[0] for c in release.call_args_list] == [handle]
            with pytest.raises(RuntimeError, match="already retired"):
                registration.retire(completion)
            assert release.call_count == 1
        binding.root.batch.close()


def test_li_chain_remapped(request, tmp_path, st_device_ids):
    run_case(
        "li_chain_bound",
        tmp_path,
        profile=os.environ["DSV41_PROFILE"],
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        remap=True,
    )
