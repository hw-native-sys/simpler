# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.attention import read_bf16, update_window
from tests.st.wse.host_build_graph.dsv41.reference.contracts import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes


def make_inputs(case):
    rng = np.random.default_rng(41093)
    paths = dict(cache_capture=str(generated("window-20")), kv_norm=str(generated("kv_norm")))
    angle = rng.uniform(-2, 2, (8, 32)).astype("f4")
    q = np.frombuffer(bf16_bytes(rng.normal(size=(8, 32768))), "<u2").reshape(8, 32768)
    kv = rng.normal(size=(8, 512)).astype("f4")
    kv[0] = 0
    return dict(
        paths=paths,
        q=q,
        kv=kv,
        rotation=np.stack((np.cos(angle), np.sin(angle)), axis=2),
    )


def reference(inputs):
    paths = inputs["paths"]
    root = Path(paths["cache_capture"])
    cs = inputs["rotation"]
    win = update_window(
        inputs["kv"],
        read_bf16(Path(paths["kv_norm"]) / "gamma.bin", 512),
        cs[:, :, 0],
        cs[:, :, 1],
        np.fromfile(root / "initial.bin", "u1").reshape(256, 544),
        np.fromfile(root / "slots.bin", "<u4"),
    )
    q = (inputs["q"].astype("<u4") << 16).view("<f4").reshape(8, 2, 32, 512)
    owners = sorted((owner, group) for group, members in enumerate(FA_GROUPS) for owner in members)
    return dict(
        window=np.broadcast_to(win, (80, *win.shape)),
        query=np.stack([q[group // 2, group % 2] for _, group in owners]),
    )
