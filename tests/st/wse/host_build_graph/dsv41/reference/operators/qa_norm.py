# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.index_projection import norm
from tests.st.wse.host_build_graph.dsv41.reference.mhc import qr_fixture
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16, bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize


def regression_inputs(case):
    if case == "boundary":
        # Unit QA makes QR equal to Gamma, exposing the MX32 conversion boundaries.
        groups = np.zeros((40, 32), dtype="<f4")
        groups[1::4, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]  # ties
        groups[2::4, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]  # clipping
        groups[3::4, :5] = [2, 1.9921875, -2, 2.0**-124, -(2.0**-124)]  # scale step and underflow
        groups[0, :2] = [2.0**-122, -(2.0**-122)]  # zero E8M0 scale for a nonzero peak
        return np.ones((8, 1280), dtype="<f4"), bf16(groups.ravel())

    # Hold the inputs fixed across these cases except for the tail value or the zero row.
    rng = np.random.default_rng(41)
    qa = rng.normal(size=(8, 1280)).astype("<f4")
    gamma = rng.uniform(-2, 2, size=1280).astype("<f4")
    if case == "tail":
        qa[0, -1] = 128
    if case == "zero":
        qa[3] = 0
    return bf16(qa), bf16(gamma)


def make_inputs(case):
    rng = np.random.default_rng(41080)
    residual = bf16(rng.standard_normal((8, 4, 5120), dtype=np.float32))
    pre = rng.uniform(0.125, 0.875, (8, 4)).astype("<f4")
    gamma, qa = qr_fixture(41080)
    if case == "fixed_batch":
        qa = np.where(qa < 0, -1.0, 1.0).astype("f4") * np.exp2(np.arange(8, dtype="f4")[:, None] - 4)
    else:
        qa, gamma = regression_inputs(case)
    hidden = residual[:, 1].copy()
    codes, scales = quantize(hidden, "ocp_e4m3")
    coeff = np.tile(pre, (1, 6))
    return dict(residual=residual, qa=qa, gamma=gamma, norm=hidden, q=codes, qscale=scales, coefficients=coeff)


def pack(inputs, qr):
    codes, scales = quantize(qr, "ocp_e4m3")
    packet = bytearray()
    for owner in range(80):
        h = slice(64 * owner, 64 * (owner + 1))
        row, lane = divmod(owner, 10)
        cols = slice(128 * lane, 128 * (lane + 1))
        packet.extend(bf16_bytes(inputs["norm"][:, h]))
        packet.extend(inputs["q"][:, h].tobytes())
        packet.extend(inputs["qscale"][:, 2 * owner : 2 * (owner + 1)].tobytes())
        packet.extend(bf16_bytes(inputs["residual"][:, :, h]))
        packet.extend(bf16_bytes(qr[row, cols]))
        packet.extend(codes[row, cols].tobytes())
        packet.extend(scales[row, 4 * lane : 4 * (lane + 1)].tobytes())
        if owner == 0:
            packet.extend(inputs["coefficients"].tobytes())
    return np.frombuffer(packet, "u1")


def reference(inputs):
    packet = pack(inputs, norm(inputs["qa"], inputs["gamma"]))
    return dict(packet=np.broadcast_to(packet, (80, 1, packet.size)))


def unpack_qr(packet):
    # Each 6036-byte source record starts with 5648 bytes of predecessor data.
    # Source 0 has an extra 768-byte coefficient suffix before source 1.
    shards = []
    for source in range(80):
        start = 6036 * source + 768 * (source != 0) + 5648
        shards.append(packet[start : start + 256].view("<u2"))
    return np.concatenate(shards).reshape(8, 1280)


def bf16_ulp(actual, expected):
    def ordered(words):
        # Map both signed zeros to zero, with consecutive BF16 values one integer apart.
        bits = words.astype(np.int32)
        magnitude = bits & 0x7FFF
        return np.where(bits & 0x8000, -magnitude, magnitude)

    return np.abs(ordered(actual) - ordered(expected))


def check_packet(case, views):
    packets = views["packet"]
    packet = packets[0].ravel()
    checked = sum(value.size for value in packets.values())
    errors = []
    for owner, replica in packets.items():
        if not np.array_equal(replica.ravel(), packet):
            errors.append(f"core {owner}: packet differs from core 0")

    inputs = make_inputs(case)
    actual = unpack_qr(packet)
    x = inputs["qa"]
    inverse = 1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(1e-20))
    expected = np.frombuffer(bf16_bytes((x * inverse) * inputs["gamma"]), "<u2").reshape(actual.shape)
    distance = bf16_ulp(actual, expected)
    row, column = np.unravel_index(distance.argmax(), distance.shape)
    if distance[row, column] > 1:
        errors.append(f"QR differs by {distance[row, column]} BF16 ULP at ({row}, {column})")
    if case == "zero" and (actual[3] & 0x7FFF).any():
        errors.append("QR row 3 must be exactly zero")
    if case == "boundary" and not np.array_equal(actual, expected):
        errors.append("boundary QR must match the BF16 reference bit for bit")
    if ((actual & 0x7F80) == 0x7F80).any():
        errors.append("cannot verify MX codes and scales for nonfinite QR")
        return errors, checked

    # Compute MX from the device's rounded QR. Packing also checks the predecessor fields.
    qr = (actual.astype("<u4") << 16).view("<f4")
    mismatches = np.flatnonzero(packet != pack(inputs, qr))
    if mismatches.size:
        errors.append(f"MX or predecessor packet fields differ in {mismatches.size} bytes, first at {mismatches[0]}")
    return errors, checked
