# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay one DS4.1 low-latency rank with local packet and signal slots."""

from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType, TensorTransfer

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.scene_test import build_output_prefix
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import test_ds4_1_lowlat_2card as lowlat

CASE = Path(__file__).resolve().parent.name
# Rank zero's unused Mesh counter padding, reset by lowlat.window each round.
LOCAL_TIMEOUTS = 1
DROP_FIRST_MESH_NOTIFY = 2
SECOND_MESH_ORDER = 3


def run_round(worker, handle, table, window, storage, config):
    def tensor(array):
        return worker.make_tensor_arg(array, (array.size,), DataType.INT32.value)

    args = TaskArgs()
    args.add_tensor(tensor(table), TensorArgType.INPUT, transfer=TensorTransfer.NONE)
    args.add_tensor(tensor(window), TensorArgType.INOUT)
    state = lowlat.model.initial_state()
    args.add_tensor(storage, TensorArgType.INOUT, transfer=TensorTransfer.NONE)
    args.add_tensor(tensor(state.view(np.int32)), TensorArgType.INOUT)
    args.add_scalar(len(table))
    args.add_scalar(0)  # Local GM window without a communication domain.
    args.add_scalar(0)
    worker.run(handle, args, config)
    return state


@scene_test(level=2, runtime=lowlat.RUNTIME)
class TestDS41LowlatSingleCard(SceneTestCase):
    CALLABLE = lowlat.TestDS41Lowlat.CALLABLE["callables"][0].copy()
    CASES = [{"name": CASE, "platforms": ["a5"], "manual": True}]

    @classmethod
    def compile_chip_callable(cls, platform):
        return lowlat.TestDS41Lowlat._compile_l3_chip_callable(platform, cls.CALLABLE)

    @pytest.mark.device_count(1)
    def test_run(self, st_worker, st_platform, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("No matching low-latency replay")
        options = lowlat.replay_options(request)
        rounds = options["rounds"]
        assert rounds > 0
        config = CallConfig()
        config.outer_calendar_hash = 0
        config.enable_chip_swimlane = options["enable_chip_swimlane"]
        config.enable_dep_gen = options["enable_dep_gen"]
        output = None
        if config.enable_chip_swimlane or config.enable_dep_gen:
            output = build_output_prefix(CASE)
            config.output_prefix = str(output)
            print(f"Artifacts at {output}")

        handle = st_worker.register(lowlat.TestDS41Lowlat.load_callable(), disable_pgo=True)
        table, _, _ = lowlat.schedule()

        with lowlat.model.stage_model(st_worker, 1) as (storage,):
            for iteration in range(rounds):
                tag = (iteration % 1000 + 1) * 1000000
                initial = lowlat.window(0, tag)
                window = initial.copy()
                state = run_round(st_worker, handle, table, window, storage, config)
                assert window[LOCAL_TIMEOUTS] == 0, f"{window[LOCAL_TIMEOUTS]} local wait timeouts"
                lowlat.model.check_state(state, rank=0, ranks=1)
                lowlat.check_window(window, [initial], 0)
                publications = lowlat.EXCHANGES * 7 + lowlat.HEAD
                print(f"Round {iteration} OK, {publications} local packets")

        if output is not None:
            lowlat.audit_directories([output], chip_swimlane=config.enable_chip_swimlane, dep_gen=config.enable_dep_gen)

    @pytest.mark.device_count(1)
    def test_missing_mesh_notification(self, st_worker, st_platform, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("No matching low-latency replay")
        handle = st_worker.register(lowlat.TestDS41Lowlat.load_callable(), disable_pgo=True)
        table, records, _ = lowlat.schedule()
        # A synchronized start gives the two participants in the fault handshake distinct workers.
        mesh = [i for i, row in enumerate(records) if row["name"].startswith("mesh_reduce")]
        assert records[mesh[1]]["name"] == "mesh_reduce_hc_post"
        table[mesh[1], 2] = 1  # sync_start in the fault test only
        initial = lowlat.window(0, 1000000)
        initial[DROP_FIRST_MESH_NOTIFY] = 1
        window = initial.copy()
        with lowlat.model.stage_model(st_worker, 1) as (storage,):
            cfg = CallConfig()
            cfg.outer_calendar_hash = 0
            run_round(st_worker, handle, table, window, storage, cfg)

        # Only blocks in the first Mesh can race to report a timeout.
        assert 1 <= window[LOCAL_TIMEOUTS] <= int(records[mesh[0]]["blocks"])
        assert window[SECOND_MESH_ORDER] == 2, "second Mesh sender did not observe the consumer skip"
        # All packets arrive, but source 1 only publishes 87 of its 88 notifications.
        expected = lowlat.expected_control([initial], 0)
        expected[LOCAL_TIMEOUTS] = window[LOCAL_TIMEOUTS]
        expected[SECOND_MESH_ORDER] = 2
        expected[lowlat.SNAPSHOT + 1] -= 1
        np.testing.assert_array_equal(window[: lowlat.CONTROL_WORDS], expected)
