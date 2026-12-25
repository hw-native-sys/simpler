# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check direct L2 and resident L3 results across slot reuse."""

import copy
import json
import os
import select
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, GroupTaskArgs, TaskArgs, TaskCompletion, TensorArgType

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import _build_l2_ref_args, compile_chip_callable_spec

_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED = (3, 16, 25, 40, 47, 64)
_WAIT_ORDER = (5, 0, 4, 1, 3, 2)
_SIZE = 128 * 128


def _callable_spec(name):
    return {
        "orchestration": {
            "source": str(_ROOT / "examples/workers/l2/framework_kernel/kernels/lifecycle_orchestration.cpp"),
            "function_name": "framework_owner_" + name,
            "signature": [D.IN, D.IN, D.OUT],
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


class _RunCompletion(SceneTestCase):
    CALLABLE = _callable_spec("x")
    CASES = [
        {"name": "completed_unobserved_outputs", "manual": ["a2a3"], "platforms": ["a2a3sim", "a5sim", "a2a3", "a5"]}
    ]

    def generate_args(self, params):
        index = params.get("index", 0)
        return TaskArgsBuilder(
            TensorArg("a", torch.full((_SIZE,), float(10 * index + 2), dtype=torch.float32)),
            TensorArg("b", torch.full((_SIZE,), float(index + 1), dtype=torch.float32)),
            TensorArg("out", torch.full((_SIZE,), -999.0, dtype=torch.float32)),
        )

    def test_run(self, st_platform, st_worker, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("No matching completed-unobserved output case")
        x = self.build_callable(st_platform)
        y = compile_chip_callable_spec(
            _callable_spec("y"), st_platform, self._st_runtime, (type(self).__name__, st_platform, "y")
        )
        handles = {"x": st_worker.register(x), "y": st_worker.register(y)}
        frames = []
        for index in range(len(_EXPECTED)):
            tensors = self.generate_args({"index": index})
            args, _ = _build_l2_ref_args(tensors, self.CALLABLE["orchestration"]["signature"], st_worker)
            run = st_worker.submit(handles["x" if index % 2 == 0 else "y"], args)
            frames.append((run, tensors, args))
            deadline = time.monotonic() + 30
            while not run.done:
                assert time.monotonic() < deadline, f"Run {index} did not complete before the deadline"
            assert st_worker.unobserved_completed_run_count == len(frames)
            assert all(previous.done for previous, _, _ in frames)
        assert len(frames) == 6
        for index in _WAIT_ORDER:
            run, tensors, _ = frames[index]
            run.wait()
            torch.testing.assert_close(tensors.out, torch.full_like(tensors.out, _EXPECTED[index]))
            run.result()
            assert run.done
        for index, (_, tensors, _) in enumerate(frames):
            torch.testing.assert_close(tensors.out, torch.full_like(tensors.out, _EXPECTED[index]))
        for handle in handles.values():
            st_worker.unregister(handle)
        print(
            "PROGRAM_COMPLETION_PASS "
            + json.dumps(
                {
                    "runtime": self._st_runtime,
                    "platform": st_platform,
                    "completed_before_wait": len(frames),
                    "wait_order": _WAIT_ORDER,
                    "observed": [float(tensors.out[0]) for _, tensors, _ in frames],
                },
                sort_keys=True,
            ),
            flush=True,
        )


@scene_test(level=2, runtime="host_build_graph")
class TestRunCompletionHbg(_RunCompletion):
    CALLABLE = copy.deepcopy(_RunCompletion.CALLABLE)


@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestRunCompletionTmr(_RunCompletion):
    CALLABLE = copy.deepcopy(_RunCompletion.CALLABLE)


class _GroupHostInput(SceneTestCase):
    CALLABLE = {"callables": [{"name": "add", **_callable_spec("x")}]}
    CASES = [
        {
            "name": form,
            "platforms": ["a2a3sim", "a5sim", "a2a3", "a5"],
            "manual": ["a2a3"],
            "config": {"device_count": 2, "num_sub_workers": 1},
            "params": {"form": form},
        }
        for form in ("broadcast", "sliced", "group", "single", "manual")
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        form = case["params"]["form"]
        count = 1 if form == "single" else 2
        sliced = form == "sliced"
        manual = form == "manual"

        def wait(fd):
            if not select.select([fd], [], [], 30)[0]:
                raise TimeoutError("Program input gate did not open")
            assert os.read(fd, 1) == b"1"

        def produce(args):
            with entered.open("wb", buffering=0) as ready, release.open("rb", buffering=0) as gate:
                ready.write(b"1")
                wait(gate.fileno())
            torch.frombuffer(args[0].buffer, dtype=torch.float32, count=_SIZE).fill_(3 if manual else 0)
            if manual:
                torch.frombuffer(args[1].buffer, dtype=torch.float32, count=_SIZE).fill_(2)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            # The SUB worker can run in another process. Each byte releases one round.
            entered, release = Path(directory) / "entered", Path(directory) / "release"
            os.mkfifo(entered)
            os.mkfifo(release)
            ready = os.open(entered, os.O_RDWR | os.O_NONBLOCK)
            cleanup.callback(os.close, ready)
            gate = os.open(release, os.O_RDWR | os.O_NONBLOCK)
            cleanup.callback(os.close, gate)
            producer = worker.register(produce, kind="sub")
            cleanup.callback(worker.unregister, producer)

            def buffer(rows=1):
                handle = worker.create_buffer(rows * _SIZE * 4)
                cleanup.callback(handle.close)
                return handle

            def view(handle, row=0):
                return torch.frombuffer(handle.shm.buf, dtype=torch.float32, count=_SIZE, offset=row * _SIZE * 4)

            source, bias = buffer(), buffer(2 if sliced else 1)
            outputs = [buffer() for _ in range(count)]
            x, y = (h.tensor((_SIZE,), DataType.FLOAT32) for h in (source, bias))
            destinations = [h.tensor((_SIZE,), DataType.FLOAT32) for h in outputs]
            add = compiled_callables["add"]

            def add_args(left, right, out, *, no_dep=False):
                args = TaskArgs()
                args.add_tensor(left)
                args.add_tensor(right)
                args.add_tensor(out, TensorArgType.OUTPUT_EXISTING, no_dep=no_dep)
                return args

            def graph(orch, _args, cfg):
                pending = TaskArgs()
                pending.add_tensor(y, TensorArgType.OUTPUT_EXISTING)
                if manual:
                    pending.add_tensor(x, TensorArgType.OUTPUT_EXISTING, no_dep=True)
                orch.submit_sub(producer, pending)
                if manual:
                    # Only y orders the read of x. Only add_dep orders the read of partial.
                    partial, result = destinations
                    first = orch.submit_next_level(add, add_args(x, y, partial, no_dep=True), cfg, worker=0)
                    second = add_args(partial, partial, result)
                    second.add_dep(first)
                    orch.submit_next_level(add, second, cfg, worker=1)
                    return
                if form in ("broadcast", "sliced"):
                    plan = GroupTaskArgs()
                    plan.add_tensor(x)
                    # Only the first slice depends on the blocked producer.
                    plan.add_tensor(y, rank_stride_bytes=_SIZE * 4 if sliced else 0)
                    plan.add_tensor(destinations, TensorArgType.OUTPUT_EXISTING)
                    orch.submit_next_level_group(add, plan, cfg, workers=[1, 0])
                    return
                members = [add_args(x, y, out) for out in destinations]
                if count == 1:
                    orch.submit_next_level(add, members[0], cfg, worker=0)
                else:
                    orch.submit_next_level_group(add, members, cfg, workers=[1, 0])

            entry = worker.register(graph, kind="orch")
            cleanup.callback(worker.unregister, entry)

            def run_round(replacement=None):
                view(bias).fill_(-100)
                if sliced:
                    view(bias, 1).fill_(3)
                try:
                    run = worker.submit(entry)
                    wait(ready)
                    if replacement is not None:
                        view(source).fill_(replacement)
                    if sliced:
                        view(bias, 1).fill_(11)
                finally:
                    os.write(gate, b"1")
                run.result()

            view(source).fill_(7)
            if manual:
                view(outputs[0]).fill_(-1)
                run_round()
                for out, expected in zip(outputs, (5.0, 10.0)):
                    torch.testing.assert_close(view(out).clone(), torch.full((_SIZE,), expected))
                return
            for submitted, replacement in ((7, 9), (9, 11)):
                run_round(replacement)
                for rank, out in enumerate(outputs):
                    expected = float(submitted) + (3 if sliced and rank == 1 else 0)
                    torch.testing.assert_close(view(out).clone(), torch.full((_SIZE,), expected))


@scene_test(level=3, runtime="host_build_graph")
class TestGroupHostInputHbg(_GroupHostInput):
    CALLABLE = copy.deepcopy(_GroupHostInput.CALLABLE)


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestGroupHostInputTmr(_GroupHostInput):
    CALLABLE = copy.deepcopy(_GroupHostInput.CALLABLE)


if sys.platform == "linux":

    @scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
    class TestGroupHostInputMpi(_GroupHostInput):
        CALLABLE = copy.deepcopy(_GroupHostInput.CALLABLE)
        CASES = [dict(_GroupHostInput.CASES[0], platforms=["a2a3sim", "a2a3"])]


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestResidentGroupCompletion(SceneTestCase):
    """A single L3 callback must see both ranks' outputs before reusing a frame."""

    CALLABLE = {
        "callables": [
            {"name": "add", **_callable_spec("x")},
            {
                "name": "accumulate",
                "orchestration": {
                    "source": "kernels/orchestration/accumulate.cpp",
                    "function_name": "accumulate",
                    "signature": [D.INOUT, D.IN, D.OUT],
                },
                "incores": _callable_spec("x")["incores"],
            },
        ]
    }
    CASES = [
        {
            "name": name,
            "platforms": ["a5sim", "a5"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {"recurrent": recurrent, "use_template": use_template},
        }
        for name, recurrent, use_template in (
            ("two_slot_feedback", False, False),
            ("two_slot_device_inout", True, False),
            ("two_slot_template_device_inout", True, True),
        )
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        config = self._build_config(case["config"])
        recurrent = case["params"]["recurrent"]
        chip = compiled_callables["accumulate" if recurrent else "add"]
        tags = (
            TensorArgType.INOUT if recurrent else TensorArgType.INPUT,
            TensorArgType.INPUT,
            TensorArgType.OUTPUT_EXISTING,
        )
        steps = 19
        states = []
        results = [None, None]
        completed = []

        def view(buffer):
            return torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=_SIZE)

        def consume(step):
            slot = step % 2
            assert results[slot].wait(30.0)
            for rank in range(2):
                value = view(frames[slot][rank][2])
                # The snapshot includes two increments from every prior step and one from this step.
                expected = (rank + 1) * (step + 1) ** 2 if recurrent else 10 * step + rank + 1
                torch.testing.assert_close(value, torch.full_like(value, expected))
            completed.append(step)

        def build_args(frame):
            if case["params"]["use_template"]:
                template = GroupTaskArgs()
                for column, tag in enumerate(tags):
                    template.add_tensor([row[column].tensor((_SIZE,), DataType.FLOAT32) for row in frame], tag)
                return template
            members = []
            for row in frame:
                args = TaskArgs()
                for buffer, tag in zip(row, tags):
                    args.add_tensor(buffer.tensor((_SIZE,), DataType.FLOAT32), tag)
                members.append(args)
            return members

        def loop(orch, _args, cfg):
            for step in range(steps):
                if step >= 2:
                    consume(step - 2)
                slot = step % 2
                for rank, (a, b, _) in enumerate(frames[slot]):
                    if recurrent:
                        view(b).fill_((step + 1) * (rank + 1))
                    else:
                        view(a).fill_(10 * step + rank)
                        view(b).fill_(1)
                with orch.scope():
                    results[slot] = TaskCompletion()
                    orch.submit_next_level_group(
                        chip, build_args(frames[slot]), cfg, workers=[0, 1], completion=results[slot]
                    )
            consume(steps - 2)
            consume(steps - 1)

        with ExitStack() as cleanup:

            def host_buffer():
                buffer = worker.create_buffer(4 * _SIZE)
                cleanup.callback(buffer.close)
                return buffer

            if recurrent:
                staging = host_buffer()
                view(staging).zero_()
                for rank in range(2):
                    memory = worker.device_memory(worker_id=rank)
                    state = memory.malloc(4 * _SIZE)
                    cleanup.callback(memory.free, state)
                    states.append(state)
                    worker.copy_to(state, staging)
            frames = [
                [(states[rank] if recurrent else host_buffer(), host_buffer(), host_buffer()) for rank in range(2)]
                for _ in range(2)
            ]
            entry = worker.register(loop, kind="orch")
            cleanup.callback(worker.unregister, entry)
            worker.run(entry, config=config)
            assert completed == list(range(steps))
            for rank, state in enumerate(states):
                worker.copy_from(staging, state)
                expected = (rank + 1) * steps * (steps + 1)
                torch.testing.assert_close(view(staging), torch.full_like(view(staging), expected))


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
