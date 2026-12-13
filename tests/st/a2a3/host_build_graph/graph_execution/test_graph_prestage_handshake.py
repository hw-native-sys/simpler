#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe A3 physical slots while a predecessor is held at a device gate."""

import ctypes
import json
import shlex
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import _build_l2_ref_args
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment

_ROOT = Path(__file__).resolve().parents[5]
_OBSERVER = _ROOT / "build/prestage_snapshot/observer.so"


@pytest.fixture(scope="class", autouse=True)
def _gate_budgets():
    with device_gate_environment():
        yield


@pytest.fixture
def gates(_isolated_l2_worker):
    with ExitStack() as cleanup:
        producer = DeviceGate(_isolated_l2_worker)
        cleanup.callback(producer.close)
        witness = DeviceGate(_isolated_l2_worker)
        cleanup.callback(witness.close)
        yield producer, witness


class TaskImage:
    """Read typed offsets from the live run; the gate keeps its storage alive."""

    def __init__(self, native, address, observer):
        self.native = native
        self.layout = [observer.prestage_layout(i) for i in range(12)]
        sm = observer.prestage_sm(address)
        assert sm, "held run has no shared task image"
        self.table = self.read(sm + self.layout[0])

    def read(self, address, kind=ctypes.c_uint64):
        assert address, "task image is not published"
        value = kind()
        self.native.copy_from(ctypes.addressof(value), address, ctypes.sizeof(value))
        return value.value

    def execution(self, index):
        return self.read(self.table + index * self.layout[1] + self.layout[2])

    def body(self, index):
        return self.read(self.execution(index) + self.layout[3])

    def placed(self, index):
        return self.read(self.body(index) + self.layout[4], ctypes.c_int16)

    def staged_mask(self, index):
        address = self.body(index) + self.layout[5]
        return self.read(address) | self.read(address + ctypes.sizeof(ctypes.c_uint64))

    def admitted(self, index):
        execution = self.execution(index)
        return execution and self.read(execution + self.layout[6], ctypes.c_int32)

    def output(self, index, tensor=0):
        pool = self.read(self.execution(index) + self.layout[8])
        address = self.read(pool + tensor * self.layout[9] + self.layout[11])
        return self.read(address)

    def notified(self, index):
        return self.read(self.execution(index) + self.layout[7], ctypes.c_bool)

    def shell_state(self, index):
        return self.read(self.table + index * self.layout[1] + self.layout[10], ctypes.c_uint8)


@pytest.fixture(scope="class")
def snapshot(st_platform):
    if st_platform != "a2a3":
        pytest.skip("requires A3 physical scheduler slots")
    assert _OBSERVER.is_file(), "compile scene-test kernels and observer before allocation"
    lib = ctypes.CDLL(str(_OBSERVER))
    lib.prestage_sm.argtypes = [ctypes.c_uint64]
    lib.prestage_sm.restype = ctypes.c_uint64
    lib.prestage_layout.argtypes = [ctypes.c_int]
    lib.prestage_layout.restype = ctypes.c_uint64
    return lib


@scene_test(level=2, runtime="host_build_graph")
class TestGraphPrestageHandshake(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_prestage_handshake.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT] * 7 + [D.IN] * 4,
        },
        "incores": [
            {
                "func_id": func_id,
                "source": "kernels/aiv/kernel_prestage_handshake.cpp",
                "core_type": core_type,
                "signature": [D.OUT, D.IN],
            }
            for func_id, core_type in enumerate(("aiv", "aic"))
        ],
    }
    # 97 exceeds the combined running and pending slots of either A3 core type.
    CASES = [
        {"name": "staged_then_released", "platforms": ["a2a3"], "params": {"blocks": 1, "wide_on_aic": False}},
        {"name": "earlier_unplaced_block", "platforms": ["a2a3"], "params": {"blocks": 97, "wide_on_aic": False}},
        {"name": "unplaced_aic_before_aiv", "platforms": ["a2a3"], "params": {"blocks": 97, "wide_on_aic": True}},
    ]

    # Only the dedicated handshake entries execute this class's cases.
    def test_run(self):
        raise AssertionError("physical gate assertions use the dedicated handshake entry")

    test_run.__test__ = False

    @classmethod
    def compile_chip_callable(cls, platform):
        # The scene compile stage runs before the device allocation.
        cls.prepare_observer()
        return super().compile_chip_callable(platform)

    @staticmethod
    def prepare_observer():
        source = Path(__file__).with_name("native") / "prestage_snapshot.cpp"
        dependencies = _OBSERVER.with_suffix(".d")
        if _OBSERVER.is_file() and dependencies.is_file():
            paths = shlex.split(dependencies.read_text().replace("\\\n", "").split(":", 1)[1])
            if all(Path(p).is_file() and Path(p).stat().st_mtime_ns <= _OBSERVER.stat().st_mtime_ns for p in paths):
                return
        _OBSERVER.parent.mkdir(parents=True, exist_ok=True)
        database = _ROOT / "build/cache/a2a3/onboard/host_build_graph/host/compile_commands.json"
        command = shlex.split(json.loads(database.read_text())[0]["command"])
        flags = [value for value in command[1:] if value.startswith(("-I", "-D", "-std="))]
        subprocess.run(
            [
                command[0],
                *flags,
                "-I" + str(_ROOT / "src/common/worker"),
                "-shared",
                "-fPIC",
                "-MMD",
                "-MF",
                str(dependencies),
                str(source),
                "-o",
                str(_OBSERVER),
            ],
            check=True,
            capture_output=True,
        )

    @pytest.mark.platforms(["a2a3"])
    @pytest.mark.parametrize("params", [pytest.param(case["params"], id=case["name"]) for case in CASES])
    def test_physical_slot_handshake(self, st_platform, _isolated_l2_worker, snapshot, params, gates):
        if st_platform != "a2a3":
            pytest.skip("requires A3 physical scheduler slots")
        worker = _isolated_l2_worker
        gate, witness_gate = gates
        blocks = params["blocks"]
        handle = None
        try:
            data = {f"out{i}": torch.zeros(2048, dtype=torch.int64) for i in range(7)}
            args = TaskArgsBuilder(
                *(TensorArg(k, v) for k, v in data.items()),
                Scalar("gate", gate.address),
                Scalar("blocks", blocks),
                Scalar("wide_on_aic", int(params["wide_on_aic"])),
                Scalar("witness_gate", witness_gate.address),
            )
            task_args, _ = _build_l2_ref_args(args, self.CALLABLE["orchestration"]["signature"], worker)
            registered = worker.register(type(self).compile_chip_callable(st_platform))
            # One M, one P and one S make the later witness a deterministic S-loop oracle.
            handle = worker.submit(registered, task_args, config=self._build_config({"aicpu_thread_num": 3}))
            gate.wait_entered()
            witness_gate.wait_entered()
            run = worker._chip_run_for(handle._run_id)
            assert run is not None
            deadline = time.monotonic() + 8
            while not (address := run._runtime_buffer_addr):
                assert time.monotonic() < deadline, "held run has no native storage"
            image = TaskImage(worker._chip_worker, address, snapshot)
            while not image.admitted(1) or not image.notified(1) or image.output(0, 3) != 1:
                assert time.monotonic() < deadline, "independent producer branch never reached its publication frontier"
            # C uses the free core type. Its dependent tail requires a fresh S dispatch
            # after B was notified and A's independent branch wrote its output.
            witness_gate.release()
            while image.output(2, 1) != 1:
                assert time.monotonic() < deadline, "witness tail never dispatched"
            if blocks == 1:
                while image.staged_mask(1) == 0:
                    assert time.monotonic() < deadline, "root never acquired a physical slot"
                assert image.placed(0) == 1, "predecessor was not physically placed"
            else:
                assert 0 < image.placed(0) < blocks, "fixture did not retain an earlier unplaced block"
                assert image.shell_state(1) == 0, "successor was claimed before predecessor placement finished"
                assert image.staged_mask(1) == 0, (
                    "successor acquired a physical core before predecessor placement finished"
                )
            assert image.output(0) == 0, "predecessor escaped the host-controlled gate"
            assert image.output(1) == 0, "successor executed before external release"
            gate.release()
            handle.wait(25)
            handle = None
            assert torch.equal(args.out0[::16][:blocks], torch.ones(blocks, dtype=torch.int64))
            for index in range(1, 7):
                assert int(getattr(args, f"out{index}")[0]) == 1, "task must execute exactly once after release"
        finally:
            witness_gate.release()
            gate.release()
            if handle is not None:
                handle.wait(25)
