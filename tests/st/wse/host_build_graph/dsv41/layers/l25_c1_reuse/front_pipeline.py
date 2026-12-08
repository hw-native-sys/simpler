# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fused front and cache publication with real upstream device Tensor bindings."""

from pathlib import Path

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common.layout import read_layout
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse.build_front import FRONT_PHASES
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc

SOURCE_DIR = Path(__file__).resolve().parent

CAMPAIGN = SOURCE_DIR.parent

M = 1024 * 1024

QL = read_layout(Path(hc.__file__).parents[1] / "window_qkv/kernels/incore/layout.h")

CL = read_layout(Path(hc.__file__).parents[1] / "window_cache/kernels/incore/layout.h")

FA = sorted(r for r in range(120) if r % 6 in [0, 1, 3, 4])


def initialize(s):
    opts = s.inputs.options
    wq = np.fromfile(Path(opts["projection"]) / "w_nz.bin", "u1").reshape(1024, 1280, 32)
    sq = np.fromfile(Path(opts["projection"]) / "w_scale.bin", "u1").reshape(20, 32768, 2)
    wkv = np.fromfile(Path(opts["kv_projection"]) / "w_nz.bin", "u1").reshape(16, 5120, 32)
    skv = (
        np.fromfile(Path(opts["kv_projection"]) / "w_scale.bin", "u1")
        .reshape(80, 512, 2)
        .transpose(1, 0, 2)
        .reshape(512, 160)
    )
    rotation = np.stack(
        [
            np.fromfile(Path(opts["rotation"]) / (name + ".bin"), "<f4").reshape(8, 64)[:, ::2]
            for name in ["cos", "sin"]
        ],
        axis=2,
    )
    gamma = np.fromfile(Path(opts["kv_norm"]) / "gamma.bin", "<u2")
    prefix = np.array([0] + [6036 * i + 768 for i in range(1, 81)], "<u4")
    cache_dir = Path(opts.get("rotated_cache_by_layer", {}).get(str(opts["layer"]), opts["cache_capture"]))
    initial = (cache_dir / "initial.bin").read_bytes()
    slots = (cache_dir / "slots.bin").read_bytes()
    for r in range(120):
        if r < 80:
            s.upload(s.dense(r), hc.arena(s.inputs.front[0], r))
            s.upload(s.dense(r, 3 * M + 20480), hc.bf16_bytes(s.inputs.front[1][128 * (r % 10) : 128 * (r % 10 + 1)]))

        def put(field, value):
            s.upload(s.dense(r, M + QL[field]), np.ascontiguousarray(value).tobytes())

        put("Prefix", prefix)
        put("Rotation", rotation)
        if r < 64:
            put("Wq", wq[r * 16 : (r + 1) * 16].transpose(1, 0, 2))
            put("Sq", sq[:, r * 512 : (r + 1) * 512].transpose(1, 0, 2))
        if r >= 80:
            k = r - 80
            put("Wkv", wkv[:, 128 * k : 128 * (k + 1)].transpose(1, 0, 2))
            put("Skv", skv[:, 4 * k : 4 * (k + 1)])
        if 80 <= r < 112:
            shard = (r - 80) % 4
            s.upload(s.dense(r, 4 * M + CL["Gamma"]), gamma[shard * 128 : (shard + 1) * 128].tobytes())
            s.upload(s.dense(r, 4 * M + CL["Rotation"]), rotation.tobytes())
        if r in FA:
            s.upload(s.dense(r, 4 * M + CL["Window"]), initial)
            s.upload(s.dense(r, 4 * M + CL["Slots"]), slots)
            s.upload(s.dense(r, 4 * M + CL["Active"]), (1).to_bytes(8, "little"))


def execute(s):
    for name in ["hc_qa", "window_kv", "window_q"]:
        phases = next(row[3] for row in FRONT_PHASES if row[0] == name)
        for part, semantic_name in enumerate(phases):
            tasks = []
            for d in range(4):
                a = TaskArgs()
                for base in s.bases[d]:
                    a.add_tensor(base.tensor(shapes=(16 * M,), dtype=DataType.UINT8), TensorArgType.INOUT)
                if name == "hc_qa":
                    a.add_tensor(
                        (s.gm[d] + 4 * M).tensor(shapes=(2 * 80 * 8 * 1280 * 4,), dtype=DataType.UINT8),
                        TensorArgType.INOUT,
                    )
                    a.add_tensor(
                        (s.gm[d] + 12 * M).tensor(shapes=(80 * 1024,), dtype=DataType.UINT8), TensorArgType.INOUT
                    )
                elif name == "window_kv":
                    a.add_tensor(
                        (s.gm[d] + 14 * M).tensor(shapes=(40, 8, 512), dtype=DataType.FLOAT32), TensorArgType.INOUT
                    )
                else:
                    a.add_tensor((s.gm[d] + 16 * M).tensor(shapes=(483648,), dtype=DataType.UINT8), TensorArgType.INOUT)
                a.add_scalar(part)
                tasks.append(a)
            s.execute(f"{name}.{semantic_name}", name, tasks)
    for name in ["gather_segments", "publish_cache_slots"]:
        for part in range(2 if name == "gather_segments" else 1):
            tasks = []
            for d in range(4):
                a = TaskArgs()
                for c in range(30):
                    a.add_tensor(
                        s.local(d, c, 4 * M).tensor(shapes=(CL["ArenaBytes"],), dtype=DataType.UINT8),
                        TensorArgType.INOUT,
                    )
                a.add_tensor(
                    (s.gm[d] + 18 * M).tensor(shapes=(CL["GmBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT
                )
                if name == "gather_segments":
                    for c in range(30):
                        a.add_tensor(
                            s.local(d, c, M + QL["Query"]).tensor(shapes=(8, 512), dtype=DataType.BFLOAT16),
                            TensorArgType.INPUT,
                        )
                if name == "gather_segments":
                    a.add_scalar(part)
                tasks.append(a)
            s.execute(f"window_cache_{name}.phase{part}", "cache/" + name, tasks)
