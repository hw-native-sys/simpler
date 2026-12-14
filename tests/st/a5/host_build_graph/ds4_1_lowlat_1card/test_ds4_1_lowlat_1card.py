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


def run_round(worker, handle, table, window, tag, config):
    def tensor(array):
        return worker.make_tensor_arg(array, (array.size,), DataType.INT32.value)

    stamps = np.zeros(lowlat.EXECUTIONS, dtype=np.int32)
    args = TaskArgs()
    args.add_tensor(tensor(table), TensorArgType.INPUT, transfer=TensorTransfer.NONE)
    args.add_tensor(tensor(stamps), TensorArgType.INOUT)
    args.add_tensor(tensor(window), TensorArgType.INOUT)
    args.add_scalar(len(table))
    args.add_scalar(0)  # Local GM window without a communication domain.
    args.add_scalar(tag)
    worker.run(handle, args, config)
    if window[LOCAL_TIMEOUTS]:
        missing = np.flatnonzero(stamps == 0)
        print(f"{window[LOCAL_TIMEOUTS]} timeouts, {missing.size} missing execution stamps, first slots {missing[:8]}")
    return stamps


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
        config.enable_chip_swimlane = options["enable_chip_swimlane"]
        config.enable_dep_gen = options["enable_dep_gen"]
        output = None
        if config.enable_chip_swimlane or config.enable_dep_gen:
            output = build_output_prefix(CASE)
            config.output_prefix = str(output)
            print(f"Artifacts at {output}")

        handle = st_worker.register(lowlat.TestDS41Lowlat.load_callable(), disable_pgo=True)
        table, _, _ = lowlat.schedule()
        slots = np.arange(lowlat.EXECUTIONS, dtype=np.int32)

        for iteration in range(rounds):
            tag = (iteration % 1000 + 1) * 1000000
            initial = lowlat.window(0, tag)
            window = initial.copy()
            stamps = run_round(st_worker, handle, table, window, tag, config)
            np.testing.assert_array_equal(stamps, slots + tag)
            lowlat.check_window(window, [initial], 0)
            publications = lowlat.EXCHANGES * 7 + lowlat.HEAD
            print(f"Round {iteration} OK, {slots.size} executions and {publications} local packets")

        if output is not None:
            lowlat.audit_directories([output], chip_swimlane=config.enable_chip_swimlane, dep_gen=config.enable_dep_gen)

    @pytest.mark.device_count(1)
    def test_missing_mesh_notification(self, st_worker, st_platform, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("No matching low-latency replay")
        handle = st_worker.register(lowlat.TestDS41Lowlat.load_callable(), disable_pgo=True)
        table, _, _ = lowlat.schedule()
        tag = 1000000
        window = lowlat.window(0, tag)
        window[DROP_FIRST_MESH_NOTIFY] = 1
        stamps = run_round(st_worker, handle, table, window, tag, CallConfig())

        # Source 1 copied its packet and published all but the first notification.
        sent, received = lowlat.packets(window)[0, 1]
        np.testing.assert_array_equal(received, sent)
        assert window[lowlat.SNAPSHOT + 1] == lowlat.MESH - 1
        # Only blocks in the first Mesh can race to report a timeout.
        mesh = table[table[:, 9] == lowlat.OPERATIONS["mesh_reduce"]]
        assert 1 <= window[LOCAL_TIMEOUTS] <= mesh[0, 1]
        for row in mesh:
            blocks, start = row[1], row[7]
            assert not stamps[start : start + blocks].any()
        assert stamps[-1] == tag + lowlat.EXECUTIONS - 1
