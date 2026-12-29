#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-build-graph dump args example: f = (a + b) + 1.

Demonstrates the two dump-args metadata registration APIs:
  Task 0 (add):                add_task() + set_tensor_info_to_task()
  Task 1 (add_scalar_inplace): add_task_with_tensor_info()
"""

import json
import struct
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import dump_args_level
from simpler_setup.tools.hbg.task_id import TaskId


@scene_test(level=2, runtime="host_build_graph")
class TestDumpArgsExample(SceneTestCase):
    """f = (a + b) + 1, where a=2.0, b=3.0 -> f=6.0."""

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/dump_args_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "kernels/aiv/kernel_add.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "kernels/aiv/kernel_add_scalar_inplace.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
        ],
    }

    CASES = [
        {
            "name": "default",
            "platforms": ["a2a3sim", "a2a3"],
            "manual": ["a2a3"],
            "params": {},
        },
    ]

    def generate_args(self, params):
        SIZE = 128 * 128
        return TaskArgsBuilder(
            TensorArg("a", torch.full((SIZE,), 2.0, dtype=torch.float32)),
            TensorArg("b", torch.full((SIZE,), 3.0, dtype=torch.float32)),
            TensorArg("f", torch.zeros(SIZE, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        args.f[:] = (args.a + args.b) + 1


@scene_test(level=2, runtime="host_build_graph")
class TestGraphPartialDump(SceneTestCase):
    """Two Graph invocations share a signature and capture different INOUT values."""

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_dump_args_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.IN, D.OUT, D.OUT],
        },
        "incores": TestDumpArgsExample.CALLABLE["incores"],
    }
    CASES = [{"name": "replay", "platforms": ["a2a3sim", "a2a3"], "manual": ["a2a3"]}]
    SIZE = 128 * 128

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("a", torch.full((self.SIZE,), 2.0, dtype=torch.float32)),
            TensorArg("b", torch.full((self.SIZE,), 3.0, dtype=torch.float32)),
            TensorArg("c", torch.full((self.SIZE,), 7.0, dtype=torch.float32)),
            TensorArg("first", torch.zeros(self.SIZE, dtype=torch.float32)),
            TensorArg("second", torch.zeros(self.SIZE, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        args.first[:] = args.a + args.b + 1
        args.second[:] = args.a + args.c + 1

    def _run_and_validate_l2(self, worker, callable_obj, case, **kwargs):
        # The default single run exercises PARTIAL. Respect requested diagnostics and multi-round timing.
        capture = not kwargs.get("output_prefix") and kwargs.get("rounds", 1) == 1
        partial = dump_args_level("partial")
        with TemporaryDirectory() if capture else nullcontext() as temp:
            if temp:
                kwargs.update(enable_dump_args=partial, output_prefix=temp)
            super()._run_and_validate_l2(worker, callable_obj, case, **kwargs)
            if kwargs.get("enable_dump_args") == partial:
                self._check_partial(Path(kwargs["output_prefix"]))

    def _check_partial(self, prefix):
        manifests = list(prefix.rglob("args_dump/args_dump.json"))
        assert len(manifests) == 1, manifests
        path = manifests[0]
        manifest = json.loads(path.read_text())
        assert manifest["execution_status"] == 0 and manifest["execution_sequence"] > 0
        assert manifest["dump_args_level"] == dump_args_level("partial")
        assert manifest["dropped_records_complete"] and manifest["dropped_records"] == 0
        payload = (path.parent / manifest["bin_file"]).read_bytes()
        records = {(int(row["task_id"], 16), row["arg_index"], row["stage"]): row for row in manifest["args"]}
        # Only child 1 emits records. Each parent has two tensor stages and one scalar.
        assert len(records) == len(manifest["args"]) == manifest["total_args"] == 6
        for parent, before in enumerate((5.0, 9.0)):
            task = TaskId.make_sub_task(parent, 1).raw
            for stage, expected in (("before_dispatch", before), ("after_completion", before + 1)):
                tensor = records[task, 0, stage]
                assert tensor["func_id"] == [1] and tensor["kind"] == "tensor" and tensor["role"] == "inout"
                assert tensor["dtype"] == "FLOAT32" and tensor["shape"] == [self.SIZE]
                start, size = tensor["bin_offset"], tensor["bin_size"]
                assert size == self.SIZE * 4 and 0 <= start <= len(payload) - size
                assert payload[start : start + size] == struct.pack("<f", expected) * self.SIZE
            scalar = records[task, 1, "before_dispatch"]
            assert scalar["func_id"] == [1] and scalar["kind"] == "scalar" and scalar["role"] == "input"
            assert scalar["dtype"] == "FLOAT32" and scalar["value"] == 1.0 and scalar["bin_size"] == 0
        assert len(payload) == 4 * self.SIZE * 4


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
