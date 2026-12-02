#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Onboard validation for the generation-safe two-frame local endpoint."""

import atexit
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    DataType,
    TaskArgs,
    TensorArgType,
)

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.tools.mpi_chip_evidence import ChipEvidence, TaskPhase

_VECTOR_KERNELS = "../vector_example/kernels/aiv"
_SIZE = 128 * 128
_CHAIN_LENGTH = 64

_DIR_TAGS = {
    D.IN: TensorArgType.INPUT,
    D.OUT: TensorArgType.OUTPUT_EXISTING,
    D.INOUT: TensorArgType.INOUT,
}


def _chip_args(handles, orch_signature):
    """A ``TaskArgs`` naming each ``Buffer`` as a whole-buffer float32 view, tagged by the signature."""
    args = TaskArgs()
    for handle, direction in zip(handles, orch_signature):
        args.add_tensor(handle.tensor((_SIZE,), DataType.FLOAT32), _DIR_TAGS[direction])
    return args


class _FileSignal:
    """Pickle-safe parent/child signal for the standalone scene runner."""

    def __init__(self, label: str):
        token = uuid.uuid4().hex
        self._path = Path(tempfile.gettempdir()) / f"simpler-worker-async-endpoint-{label}-{token}"

    def clear(self) -> None:
        with suppress(FileNotFoundError):
            self._path.unlink()

    def set(self) -> None:
        self._path.touch(exist_ok=True)

    def wait(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._path.exists():
                return True
            time.sleep(0.001)
        return self._path.exists()


_SUB_ENTERED = _FileSignal("entered")
_SUB_RELEASE = _FileSignal("release")


def _clear_signals() -> None:
    _SUB_ENTERED.clear()
    _SUB_RELEASE.clear()


atexit.register(_clear_signals)


def _wait_for_release(_args) -> None:
    _SUB_ENTERED.set()
    if not _SUB_RELEASE.wait(30.0):
        raise RuntimeError("two-frame endpoint test timed out waiting for the release fence")


@scene_test(level=3, runtime="host_build_graph")
class TestWorkerAsyncEndpoint(SceneTestCase):
    CALLABLE = {
        "callables": [
            {
                "name": "long_vector",
                "orchestration": {
                    "source": "kernels/orchestration/long_vector_orch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.IN, D.OUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": f"{_VECTOR_KERNELS}/kernel_add.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.IN, D.OUT],
                    },
                    {
                        "func_id": 1,
                        "source": f"{_VECTOR_KERNELS}/kernel_add_scalar.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    },
                ],
            },
            {"name": "wait_for_release", "callable": _wait_for_release},
        ],
    }

    CASES = [
        {
            "name": "two_frame_sequential_execution",
            "manual": ["a2a3"],
            "platforms": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 1},
            "params": {},
        },
    ]

    @staticmethod
    def _tensor_from_host_buffer(worker, value):
        buffer = worker.create_buffer(_SIZE * torch.float32.itemsize)
        tensor = torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=_SIZE)
        tensor.fill_(value)
        return buffer, tensor

    def _run_and_validate_l3(  # noqa: PLR0913 -- mirror the scene-test runner hook
        self,
        worker,
        compiled_callables,
        sub_handles,
        case,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
    ):
        """Run the custom protocol assertions from the standalone scene runner."""
        del (
            rounds,
            skip_golden,
            enable_chip_swimlane,
            enable_dump_args,
            enable_pmu,
            enable_dep_gen,
            enable_scope_stats,
            output_prefix,
        )
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        platform = str(worker._config["platform"])  # noqa: SLF001 -- scene-test white-box validation
        assert platform in case["platforms"], f"worker platform {platform!r} is not enabled for this case"
        self._run_protocol_assertions(platform, worker)

    def _run_protocol_assertions(self, st_platform, st_worker):
        if st_platform != "a2a3":
            pytest.skip("the two-frame local endpoint is enabled on a2a3 onboard workers")

        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        buffers = []
        tensors = []
        first = None
        second = None
        try:
            for value in (2.0, 3.0, 0.0, 5.0, 7.0, 0.0):
                buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                buffers.append(buffer)
                tensors.append(tensor)
            first_a, first_b, first_out, second_a, second_b, second_out = tensors
            first_bufs, second_bufs = buffers[:3], buffers[3:]
            handle = type(self)._st_chip_handles["long_vector"]
            signature = type(self)._st_chip_handles["long_vector_sig"]
            sub_handle = type(self)._st_sub_handles["wait_for_release"]
            cfg = self._build_config(self.CASES[0]["config"])

            def submit_vector(orch, arg_buffers, *, hold_open=False):
                orch.submit_next_level(handle, _chip_args(arg_buffers, signature), cfg, worker=0)
                if hold_open:
                    orch.submit_sub(sub_handle)

            def first_graph(orch, _args, _cfg):
                submit_vector(orch, first_bufs, hold_open=True)

            first = st_worker.submit(first_graph)
            assert _SUB_ENTERED.wait(30.0), "the predecessor never reached its SubTask fence"

            def second_graph(orch, _args, _cfg):
                submit_vector(orch, second_bufs)

            second = st_worker.submit(second_graph)

            evidence = ChipEvidence(st_worker)
            saw_staged = False
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                _, receipts = evidence.read()
                own = [receipt for receipt in receipts if receipt.parent_run == second._run_id]
                if any(row.accepted for row in own):
                    raise AssertionError("successor crossed the launch fence before FIFO activation")
                if any(row.phase == TaskPhase.PENDING and row.preparation and not row.activation_sent for row in own):
                    saw_staged = True
                    break
                time.sleep(0.001)

            assert saw_staged, "the successor did not reach FRAME_STAGED while its predecessor run remained open"
            assert not first.done, "the predecessor escaped its SubTask fence"

            _SUB_RELEASE.set()
            first.wait(30.0)
            second.wait(30.0)
            first_expected = first_a + first_b + _CHAIN_LENGTH
            second_expected = second_a + second_b + _CHAIN_LENGTH
            assert torch.allclose(first_out, first_expected), (
                f"first output mismatch: got={first_out[0].item()} expected={first_expected[0].item()}"
            )
            assert torch.allclose(second_out, second_expected), (
                f"second output mismatch: got={second_out[0].item()} expected={second_expected[0].item()}"
            )
        finally:
            _SUB_RELEASE.set()
            handles = [first, second]
            for run in handles:
                if run is not None:
                    with suppress(Exception):
                        run.wait(30.0)
            tensors.clear()
            tensor = None
            first_a = first_b = first_out = second_a = second_b = second_out = None
            submit_vector = first_graph = second_graph = None
            if all(run is None or run.done for run in handles):
                for buffer in buffers:
                    buffer.close()
                _clear_signals()


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
