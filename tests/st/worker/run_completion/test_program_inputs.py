# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program inputs can be refilled between submissions while writeback keeps its destination."""

from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestCase, scene_test

_ROOT = Path(__file__).resolve().parents[4]
_SIZE = 128 * 128


def _accumulate():
    return {
        "orchestration": {
            "source": "kernels/orchestration/accumulate.cpp",
            "function_name": "accumulate",
            "config_name": "accumulate_config",
            "signature": [D.INOUT, D.IN, D.OUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(_ROOT / "examples/workers/l2/vector_add/kernels/aiv/vector_add_kernel.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            }
        ],
    }


class _ProgramInputs(SceneTestCase):
    CASES = [{"name": "refill_input", "platforms": ["a2a3sim", "a5sim", "a2a3", "a5"]}]

    def _run_and_validate_l2(self, worker, callable_obj, case, **kwargs):
        handle = worker.register(callable_obj)
        delta = torch.full((_SIZE,), 7.0)
        states = [torch.full_like(delta, 2), torch.full_like(delta, 11)]
        outputs = [torch.full_like(delta, -1) for _ in states]
        runs = []

        def view(tensor):
            return worker.make_tensor_arg(tensor, shapes=(_SIZE,), dtype=DataType.FLOAT32)

        def arguments(state, output, state_tag):
            args = TaskArgs()
            args.add_tensor(view(state), state_tag)
            args.add_tensor(view(delta), TensorArgType.INPUT)
            args.add_tensor(view(output), TensorArgType.OUTPUT_EXISTING)
            return args

        with pytest.raises(ValueError, match="direction.*conflicts"):
            worker.submit(handle, arguments(states[0], outputs[0], TensorArgType.INPUT))
        torch.testing.assert_close(states[0], torch.full_like(delta, 2))
        torch.testing.assert_close(outputs[0], torch.full_like(delta, -1))

        for state, output, next_delta in zip(states, outputs, (9, 13)):
            runs.append(worker.submit(handle, arguments(state, output, TensorArgType.INOUT)))
            delta.fill_(next_delta)
        for run in reversed(runs):
            run.result(30)
        worker.unregister(handle)

        # The first task emits state + delta, then the second adds delta once more to state.
        for output, expected in zip(outputs, (9, 20)):
            torch.testing.assert_close(output, torch.full_like(output, expected))
        for state, expected in zip(states, (16, 29)):
            torch.testing.assert_close(state, torch.full_like(state, expected))
        torch.testing.assert_close(delta, torch.full_like(delta, 13))


@scene_test(level=2, runtime="host_build_graph")
class TestProgramInputsHbg(_ProgramInputs):
    CALLABLE = _accumulate()


@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestProgramInputsTmr(_ProgramInputs):
    CALLABLE = _accumulate()


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
