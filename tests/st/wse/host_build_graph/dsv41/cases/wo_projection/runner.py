# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import struct

import numpy as np

from ...common.fixed_global_regions import native_span
from ...operators.wo_projection import program
from ...operators.wo_projection.kernels.orchestration import layout
from ..common.golden.numerics import bf16
from ..common.native_validation import read


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    views = program.output_bindings(worker, deployment)["attention_out"]
    return dict(attention_out=np.stack([read(worker, endpoint, "bf16", (8, 64)) for endpoint in views]))


def _check_reduce_scatter(worker, deployment, shards):
    """Check actual native peer directories and the complete FP32 producer order."""
    assert np.isfinite(shards).all(), "WO output was not refreshed"
    assert shards.shape == (80, 8, 64)
    total = np.zeros((8, 5120), dtype="<f4")
    tables = tuple(
        _read(worker, deployment["windows"][i] + int(arena.shapes[0]), layout.TABLE_BYTES)
        for i, arena in enumerate(deployment["arenas"])
    )
    for rank in range(64):
        slot = deployment["projections"].index(rank)
        child, core = deployment["placement"][slot]
        source = deployment["windows"][slot] + layout.PARTIAL
        for table in tables:
            entry = struct.unpack_from("<QQQIIII", table, rank * struct.calcsize("<QQQIIII"))
            assert entry == (source.base, 0, total.nbytes, deployment["device_ids"][child], core, 1, 0)
        payload = _read(worker, source, total.nbytes)
        partial = np.frombuffer(payload, dtype="<f4").reshape(total.shape)
        assert np.isfinite(partial).all(), f"WO partial {rank} was not refreshed"
        total += partial
    expected = bf16(total).reshape(8, 80, 64).transpose(1, 0, 2)
    np.testing.assert_array_equal(shards, expected)


def _check_inputs(worker, deployment, inputs):
    for slot, fields in enumerate(deployment["operands"]):
        rank = deployment["projections"][slot]
        if rank is None:
            assert fields is None
            continue
        address = deployment["windows"][slot]
        group, j = divmod(rank, 8)
        expected = (
            inputs["codes"].reshape(8, 8, 4096)[:, group],
            inputs["scales"].reshape(8, 8, 128)[:, group],
            inputs["wa"][group, j * 4 : j * 4 + 4].transpose(1, 0, 2),
            inputs["sa"][group, :, 128 * j : 128 * j + 128].transpose(1, 0, 2),
            inputs["wb"][:, 128 * rank : 128 * rank + 128].transpose(1, 0, 2),
            inputs["sb"][2 * rank : 2 * rank + 2].transpose(1, 0, 2),
        )
        for tensor, shard in zip(fields, expected, strict=True):
            base, size = native_span(tensor)
            assert size == shard.nbytes and base >= address.base
            assert _read(worker, address + (base - address.base), size) == shard.tobytes()
