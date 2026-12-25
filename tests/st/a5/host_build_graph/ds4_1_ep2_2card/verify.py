# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Derive directions, row counts and sizes from route IDs and verify the final layer on both ranks."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

D = 5120
SCALE = D // 32
CAPACITY = 16
PHASES = {"draft": (3, 5, 3, 4), "target": (40, 6, 6, 12)}


def routes(src, rows, topk, experts):
    result = defaultdict(list)
    for route in range(rows * topk):
        offset = route + src * (rows * topk + 1)
        result[offset % 2, offset // 2 % experts].append(route)
    return result


def traffic():
    """Count cross-rank data, metadata and signals. Exclude local accesses, packet headers and polling."""
    result = []
    for phase, (layers, rows, topk, experts) in PHASES.items():
        for src in range(2):
            dst = 1 - src
            table = routes(src, rows, topk, experts)
            counts = [len(table[dst, i]) for i in range(experts)]
            sent = sum(counts)
            # Each expert receives at least one descriptor of eight INT32 values, including the row count.
            desc = sum(max(1, count) for count in counts) * 32
            for op, sender, receiver, data, metadata in (
                ("dispatch", src, dst, sent * (D + SCALE), desc),
                ("combine", dst, src, sent * D * 2, 0),
            ):
                result.append(
                    dict(
                        model=phase,
                        layers=layers,
                        stage=op,
                        src=sender,
                        dst=receiver,
                        rows_per_layer=sent,
                        data_bytes_per_layer=data,
                        metadata_bytes_per_layer=metadata,
                        signal_bytes_per_layer=4,
                        total_bytes=layers * (data + metadata + 4),
                    )
                )
    return result


def _load(root, rank, phase, name, dtype):
    folder = Path(root) / f"rank{rank}" / "moe"
    (path,) = folder.glob(f"{phase}_{name}_buf*.bin")
    return np.fromfile(path, dtype=dtype)


def check_exchange(root):
    checked = {}
    for phase, (layers, rows, topk, experts) in PHASES.items():
        for dst in range(2):

            def read(name, dtype=np.int32):
                return _load(root, dst, phase, name, dtype)

            for signal in ("data_arrived", "combine_arrived"):
                if read(signal)[(1 - dst) * 128] != layers:
                    raise ValueError(f"{phase} rank {dst} signal {signal} did not reach the final layer")
            meta = read("recv_meta")[: 2 * experts].reshape(2, experts)
            received = read("recv_routes").reshape(experts, 2, CAPACITY, 8)
            payload = read("recv_x", np.uint8).reshape(experts, 2, CAPACITY, D + SCALE)
            for src in range(2):
                expected = routes(src, rows, topk, experts)
                output = _load(root, src, phase, "routed_output", np.uint16).reshape(-1, D)
                tested = 0
                for expert in range(experts):
                    indices = expected[dst, expert]
                    count = len(indices)
                    header = received[expert, src]
                    if int(meta[src, expert]) != count or int(header[0, 1]) != count:
                        raise ValueError(f"{phase} {src}->{dst} expert {expert} received the wrong row count")
                    if not count:
                        continue
                    np.testing.assert_array_equal(header[:count, 0], indices)
                    weights = header[:count, 2].copy().view(np.float32)
                    np.testing.assert_allclose(weights, 1.5 / topk, rtol=1e-4)
                    packets = torch.from_numpy(payload[expert, src, :count].copy())
                    quantized = packets[:, :D].view(torch.float8_e4m3fn).float()
                    scales = torch.exp2(packets[:, D:].float() - 127)
                    x = quantized * scales.repeat_interleave(32, dim=1)
                    if not torch.isfinite(x).all() or not (x * (1 - 2 * src) > 0).all():
                        raise ValueError(f"{phase} {src}->{dst} expert {expert} received invalid activations")
                    # W1 and W3 have identical columns, so compute just one. The expert rank determines the sign of W2.
                    a = (x.sum(dim=1) * 2**-13).bfloat16().float()
                    hidden = torch.nn.functional.silu(a) * a * torch.from_numpy(weights)
                    step = torch.exp2(torch.log2(hidden.abs().clamp_min(1e-4).double() / 448).ceil()).float()
                    rounded = (hidden / step).to(torch.float8_e4m3fn).float() * step
                    expected_y = (rounded * (2304 * 2**-18 * (1 - 2 * dst))).bfloat16().float()
                    actual = torch.from_numpy(output[indices]).view(torch.bfloat16).float()
                    if not (expected_y.abs() > 0).all():
                        raise ValueError("Reference outputs for routed rows must be nonzero")
                    torch.testing.assert_close(actual, expected_y[:, None].expand_as(actual), rtol=0.01, atol=0)
                    tested += count
                checked[f"{phase}:{src}->{dst}"] = tested
    return checked
