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
from types import SimpleNamespace

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.common import indexer_build
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application, runner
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


@pytest.mark.parametrize("weights_id", [2, 150])
def test_reuse_registration(request, tmp_path, st_device_ids, st_platform, weights_id):
    """A second submission must not retain TaskHandles from the previous run."""
    built = indexer_build.add_qw(st_platform, with_k=True, build_dir=tmp_path / "build")
    with Worker(
        level=3,
        platform=st_platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=st_device_ids,
        num_sub_workers=0,
    ) as worker:
        worker.init()
        inputs = application.make_inputs("li_chain")
        inputs["kernel_ids"] = dict(weights=weights_id)
        binding = deploy(
            worker, inputs, built=built, resident_cores=80, build_dir=tmp_path / "input", device_ids=st_device_ids
        )
        registration = binding.register(built, build_dir=tmp_path / "transfer")

        def launch(orch, _args, _config):
            return binding.launch_into(orch, registration, config)

        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        for generation in range(2):
            path = tmp_path / f"run_{generation}"
            path.mkdir()
            config.output_prefix = str(path / "capture")
            completion = worker.submit(launch)
            completion.wait(timeout=1800)
            check_projection(path / "capture", st_device_ids, with_k=True, li=True)
            application.example("li_chain", lambda _: runner._read_outputs(worker, binding, None), runner.compare)
        registration.retire(completion)
        with pytest.raises(ValueError, match="live registration"):
            binding.launch_into(SimpleNamespace(_worker=worker), registration, config)


def test_binding_ownership(request, tmp_path, st_device_ids, st_platform):
    """Changing the contents of a bound tensor is legal. Changing its owner is not."""
    built = indexer_build.add_qw(st_platform, with_k=True, build_dir=tmp_path / "build")
    with Worker(
        level=3,
        platform=st_platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=st_device_ids,
        num_sub_workers=0,
    ) as worker:
        worker.init()
        inputs = application.make_inputs("li_chain")
        opts = dict(built=built, resident_cores=80, device_ids=st_device_ids)
        binding = deploy(worker, inputs, build_dir=tmp_path / "first", **opts)
        other = deploy(
            worker,
            application.make_inputs("li_chain"),
            build_dir=tmp_path / "second",
            offsets=dict(q=0x1600000, weights=0x1C00000, k=0x2000000, scan=0x2200000),
            global_offset=0x60000000,
            **opts,
        )
        registration = binding.register(built, build_dir=tmp_path / "transfer")
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        first = None
        before = runner._read_outputs(worker, other, None)
        with pytest.raises(ValueError, match="Binding and Worker"):
            binding.launch_into(SimpleNamespace(_worker=object()), registration, config)
        with pytest.raises(ValueError, match="same Binding"):
            other.launch_into(SimpleNamespace(_worker=worker), registration, config)
        with pytest.raises(ValueError, match="same Binding"):
            other.q_binding.launch(SimpleNamespace(_worker=worker), registration.q, config)
        for generation in range(2):
            if generation:
                x = inputs["k_inputs"]["x"]
                x[:, :64] = 0
                upload(
                    worker,
                    binding.k_binding.fields[0, "x"].address,
                    np.pad(x[:, :64], ((0, 128 - len(x)), (0, 0))).tobytes(),
                )
            config.output_prefix = str(tmp_path / f"generation_{generation}")
            run = worker.submit(lambda orch, _args, _config: binding.launch_into(orch, registration, config))
            run.wait(timeout=1800)
            result = runner._read_outputs(worker, binding, None)["k_pipeline_partial"][0]
            runner.compare(result, application.reference(inputs)["k_reduced"], exact=True)
            if generation:
                assert not np.array_equal(first, result)
            else:
                first = result.copy()
        for name, value in runner._read_outputs(worker, other, None).items():
            runner.compare(value, before[name], exact=True)
        registration.retire(run)


def test_li_chain_remapped(request, tmp_path, st_device_ids):
    run_case(
        "li_chain_bound",
        tmp_path,
        profile=os.environ["DSV41_PROFILE"],
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        remap=True,
    )
