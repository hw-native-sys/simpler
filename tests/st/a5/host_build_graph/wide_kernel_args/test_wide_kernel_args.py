#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Each row records the actual scalar bits and the value read through each Tensor descriptor."""

import json
import struct
from collections import Counter
from pathlib import Path

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

_BLOCKS = 4
_PITCH = 128
_WIDTHS = ((33, 5), (1, 17), (41, 5), (48, 17), (65, 5), (2, 5))


@scene_test(level=2, runtime="host_build_graph")
class TestWideKernelArgs(SceneTestCase):
    """Run each shape directly and twice through one recorded Graph."""

    RTOL = ATOL = 0
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/submit.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.INOUT, D.INOUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "kernels/aiv/wide.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT, *([D.IN] * 63), D.INOUT],
            }
        ],
    }
    CASES = [{"name": "ordinary_graph_replay", "platforms": ["a5sim", "a5"], "params": {}}]

    def generate_args(self, params):
        rows = 1 + 3 * _BLOCKS
        data = torch.arange(rows * _PITCH, dtype=torch.int64).reshape(rows, _PITCH)
        output = torch.full((1 + 3 * len(_WIDTHS) * _BLOCKS, _PITCH), -1, dtype=torch.int64)
        return TaskArgsBuilder(
            TensorArg("source", data),
            TensorArg("result", output),
            TensorArg("tail", data + 10000),
        )

    def compute_golden(self, args, params):
        for invocation in range(3):
            seed = (1 << 40) + invocation
            for index, (tensors, scalars) in enumerate(_WIDTHS):
                row = 1 + (invocation * len(_WIDTHS) + index) * _BLOCKS
                for block in range(_BLOCKS):
                    source_row = 1 + invocation * _BLOCKS + block
                    dst = args.result[row + block]
                    dst[0] = (_BLOCKS << 32) + block
                    if tensors == 2:
                        # This task reads only the previous task's last INOUT.
                        dst[1] = args.tail[source_row, 0]
                    else:
                        stop = min(tensors, 64)
                        dst[1:stop] = args.source[source_row, 1:stop]
                        if tensors == 65:
                            dst[64] = args.tail[source_row, 0]
                            args.tail[source_row, 0] += seed
                    dst[tensors] = seed
                    dst[tensors + 1 : tensors + scalars] = tensors * 100 + torch.arange(1, scalars)

    def _run_and_validate_l2(self, worker, callable_obj, case, **options):
        if not options.get("enable_dump_args"):
            return super()._run_and_validate_l2(worker, callable_obj, case, **options)
        prefix = Path(options["output_prefix"])
        before = {p: p.stat().st_mtime_ns for p in prefix.rglob("args_dump.json")}
        super()._run_and_validate_l2(worker, callable_obj, case, **options)
        manifests = [p for p in prefix.rglob("args_dump.json") if before.get(p) != p.stat().st_mtime_ns]
        assert len(manifests) == 1, manifests
        manifest = json.loads(manifests[0].read_text())
        assert manifest["execution_status"] == 0 and manifest["dropped_records"] == 0
        assert manifest["dropped_records_complete"]
        payload = (manifests[0].parent / manifest["bin_file"]).read_bytes()
        records = manifest["args"]
        selected = Counter((t + s - 1, t * 100 + s - 1) for t, s in _WIDTHS)
        scalars = Counter(
            (r["arg_index"], r["value"]) for r in records if r["kind"] == "scalar" and r["dtype"] == "INT64"
        )
        for key, count in selected.items():
            assert scalars[key] == 3 * count, (key, scalars)
        tail = [r for r in records if r["kind"] == "tensor" and r["arg_index"] == 64]
        assert len(tail) == 6
        observed = set()
        for r in tail:
            assert r["role"] == "inout" and r["dtype"] == "INT64"
            assert r["shape"] == [_BLOCKS, 1] and r["strides"] == [_PITCH, 1]
            assert r["bin_size"] == 8 * _BLOCKS
            invocation, remainder = divmod(r["start_offset"] - _PITCH, _PITCH * _BLOCKS)
            assert remainder == 0 and 0 <= invocation < 3
            observed.add((invocation, r["stage"]))
            update = (1 << 40) + invocation if r["stage"] == "after_completion" else 0
            expected = tuple(10000 + r["start_offset"] + block * _PITCH + update for block in range(_BLOCKS))
            assert struct.unpack_from(f"<{_BLOCKS}q", payload, r["bin_offset"]) == expected
        assert observed == {(i, stage) for i in range(3) for stage in ("before_dispatch", "after_completion")}
