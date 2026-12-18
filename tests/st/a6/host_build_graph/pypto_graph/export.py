# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regenerate the small HBG fixtures with the PyPTO compiler and PTOAS."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pypto.language as pl
from pypto import ir, passes
from pypto.backend import BackendType


@pl.jit.incore
def add(
    x: pl.Tensor[[16, 64], pl.FP32],
    y: pl.Tensor[[16, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    a = pl.tile.load(x, [0, 0], [16, 64])
    b = pl.tile.load(y, [0, 0], [16, 64])
    out = pl.tile.store(pl.tile.add(a, b), [0, 0], out)
    return out


@pl.jit
def graph(
    x: pl.Tensor[[16, 64], pl.FP32],
    y: pl.Tensor[[16, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    seed = pl.create_tensor([16, 64], dtype=pl.FP32)
    seed = add(x, y, seed)
    buf = pl.create_tensor([16, 64], dtype=pl.FP32)
    with pl.graph("pair"):
        mid = pl.create_tensor([16, 64], dtype=pl.FP32)
        mid = add(seed, y, mid)
        buf = add(mid, x, buf)
    out = add(buf, y, out)
    return out


@pl.jit
def flat(
    x: pl.Tensor[[16, 64], pl.FP32],
    y: pl.Tensor[[16, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    seed = pl.create_tensor([16, 64], dtype=pl.FP32)
    seed = add(x, y, seed)
    buf = pl.create_tensor([16, 64], dtype=pl.FP32)
    mid = pl.create_tensor([16, 64], dtype=pl.FP32)
    mid = add(seed, y, mid)
    buf = add(mid, x, buf)
    out = add(buf, y, out)
    return out


def export(root):
    files = {}
    for name, entry in (("flat", flat), ("graph", graph)):
        folder = root / name
        ir.compile(
            entry.specialize(),
            output_dir=str(folder),
            backend_type=BackendType.Ascend950,
            runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
            dump_passes=False,
        )
        kernel = (folder / "kernels/aiv/add.cpp").read_text()
        if files.setdefault("aiv/add.cpp", kernel) != kernel:
            raise ValueError("Both variants must use the same AIV kernel")
        orch = (folder / "orchestration" / f"{name}.cpp").read_text()
        if orch.count("rt_submit_graph(") != int(name == "graph") or orch.count("rt_submit_aiv_task(") != 4:
            raise ValueError(f"Unexpected task layout in {name}")
        files[f"orchestration/{name}.cpp"] = orch

    dest = Path(__file__).parent / "kernels"
    header = Path(__file__).read_text().split('"""', 1)[0]
    lines = [f" *{line[1:]}" for line in header.splitlines() if line.startswith("#")]
    license_text = "\n".join(["/*", *lines, " */", ""])
    for filename, source in files.items():
        path = dest / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(license_text + source.rstrip() + "\n")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        export(Path(tmp))
