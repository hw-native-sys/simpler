# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The original compressed-cache/selection inputs, followed by real native FA."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path

from .build_front import ExactCompiler
from .front_pipeline import CL, FA

SOURCE_DIR = Path(__file__).resolve().parent

SOURCE = Path(__file__).parents[2] / "operators/c1_reuse_fa/kernels"

M = 1024 * 1024

ARENA = 1441792

MAIL = 10512416


def build():
    compiler = ExactCompiler("wsesim")
    inc = compiler.get_orchestration_include_dirs("host_build_graph")
    children = []
    for i, name in enumerate(["gather", "fetch", "attention"]):
        binary = compiler.compile_incore(
            str(SOURCE / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 4, binary=binary)))
    orch = compiler.compile_orchestration(
        "host_build_graph", str(SOURCE / "orchestration/entry.cpp"), build_dir=str(artifact_path(__file__, "build"))
    )
    return ChipCallable.build(
        signature=[D.IN, D.INOUT] + [D.INOUT] * 30 + [D.SCALAR] * 3,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=orch,
        children=children,
    )


def initialize(s):
    incoming = s.inputs.incoming
    att = s.inputs.attention
    if not incoming.get("provenance"):
        raise ValueError("l25 requires authentic recorded L20/L24 provenance")
    s.upload(s.gm[0] + 88 * M, incoming["pool"].tobytes())
    for d in range(4):
        for local in range(4):
            group = 4 * d + local
            token, half = divmod(group, 2)
            column = local if local < 2 else local + 1
            header = np.full(513, -1, "<i4")
            ids = incoming["ids"][token]
            header[0] = len(ids)
            header[1 : 1 + len(ids)] = ids
            for lane in range(5):
                core = 6 * lane + column
                base = s.local(d, core, 5 * M)
                s.upload(base + 172032, np.ascontiguousarray(att["visible"][token], dtype="<i4").tobytes())
                s.upload(base + 174720, np.ascontiguousarray(incoming["table"], dtype="<u4").tobytes())
                s.upload(
                    base + 553088, np.ascontiguousarray(att["sink"][half * 32 : (half + 1) * 32], dtype="<f4").tobytes()
                )
                if lane == 0 and local % 2 == 0:
                    s.upload(base + 1405312, header.tobytes())


def execute(s):
    rows = []
    for r in FA:
        for source, dest, n, name in [(CL["Query"], 0, 32768, "Query"), (CL["Window"], 32768, 139264, "Window")]:
            rows.append(
                {
                    "src_device": r % 4,
                    "src_core": r // 4,
                    "src_offset": 4 * M + source,
                    "dst_device": r // 30,
                    "dst_core": r % 30,
                    "dst_offset": 5 * M + dest,
                    "bytes": n,
                    "source_field": "window_cache." + name,
                    "destination_field": "c1_reuse_fa." + name,
                    "logical_owner": str(r),
                }
            )
    s.transfer("window_cache_to_attention", rows)
    incoming = s.inputs.incoming
    for phase, name in [(0, "gather_segments"), (1, "fetch_sparse_shard"), (2, "execute_sparse_attn")]:
        tasks = []
        for d in range(4):
            a = TaskArgs()
            a.add_tensor(
                (s.gm[d] + 88 * M).tensor(shapes=(incoming["pool"].nbytes,), dtype=DataType.UINT8), TensorArgType.INPUT
            )
            a.add_tensor((s.gm[d] + 20 * M).tensor(shapes=(MAIL,), dtype=DataType.UINT8), TensorArgType.INOUT)
            for core in range(30):
                a.add_tensor(s.local(d, core, 5 * M).tensor(shapes=(ARENA,), dtype=DataType.UINT8), TensorArgType.INOUT)
            for value in [phase, len(incoming["table"]), len(incoming["pool"])]:
                a.add_scalar(value)
            tasks.append(a)
        s.execute("c1_reuse_fa_" + name, "c1_reuse_fa", tasks)
