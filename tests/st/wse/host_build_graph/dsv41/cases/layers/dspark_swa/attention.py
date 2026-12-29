# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent Draft history, noncausal attention and HC reference."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from simpler_setup.tools.wse.barrier_records import endpoint

from ....common.topology import DEFAULT_CORE_IDS, FA_GROUPS, interleaved_owner
from ...common import task_barrier
from ...common.golden.attention import attend, rotate, window_qkv, window_records
from ...common.golden.cann_hc import RMS_NORM_EPS, hc_post, hc_pre_rms
from ...common.golden.mix import attention_coefficients
from ...common.golden.numerics import bf16, mx_decode, rms_norm
from ...common.golden.projection import logical_wo_weights, project_kv, qa_projection, recipes_wo
from ...common.golden.quant import quantize


def make_params(layer, seed=8584, *, wo_exponent=120):
    """One layer's dense quantized projections and independently mapped initial window."""
    rng = np.random.default_rng([seed, layer])
    alphabet = np.array([0, 48, 56, 64, 176, 184, 192], dtype="u1")

    def codes(*shape):
        return alphabet[rng.integers(len(alphabet), size=shape, dtype="u1")]

    def scales(*shape, exponent=120):
        return rng.integers(exponent - 1, exponent + 1, shape, dtype="u1")

    def gamma(width):
        return bf16(rng.uniform(0.75, 1.25, width))

    def hc():
        return dict(
            fn=rng.uniform(-0.003, 0.003, (24, 4, 5120)).astype("f4"),
            gamma=gamma(5120),
            scale=np.array([0.8, 1.2, 1], "f4"),
            bias=rng.uniform(-0.25, 0.25, 24).astype("f4"),
        )

    angle = np.outer(np.arange(23), 10000.0 ** (-np.arange(32) / 32))
    rotation = bf16(np.stack([np.cos(angle), np.sin(angle)], axis=-1))
    slots = rng.permutation(256)[:23].astype("<i4")
    initial = np.full((256, 544), 0xA5, "u1")
    kv_gamma = gamma(512)
    initial[slots[:8]] = window_records(
        rng.standard_normal((8, 512), dtype="f4"),
        kv_gamma,
        rotation[:8, :, 0],
        rotation[:8, :, 1],
        norm_eps=RMS_NORM_EPS,
    )
    return dict(
        layer=layer,
        slots=slots,
        initial=initial,
        rotation=rotation,
        kv_gamma=kv_gamma,
        hc=(*hc().values(), codes(1280, 5120), scales(1280, 160, exponent=121)),
        qa_gamma=gamma(1280),
        qkv=dict(
            wq=codes(1024, 1280, 32),
            sq=scales(20, 32768, 2, exponent=122),
            wkv=codes(16, 5120, 32),
            skv=scales(512, 160, exponent=121),
        ),
        sink=rng.uniform(-1, 1, 64).astype("f4"),
        wo=dict(
            wa=codes(8, 32, 4096, 32),
            sa=scales(8, 64, 1024, 2, exponent=121),
            wb=codes(160, 8192, 32),
            sb=scales(128, 5120, 2, exponent=wo_exponent),
        ),
        ffn=hc(),
    )


def _mx(x):
    return mx_decode(*quantize(x, "ocp_e4m3"))


def reference(x, pre_mix, c, n, params):
    slots = params["slots"]
    rotation = params["rotation"]
    qkv = params["qkv"]
    wkv = qkv["wkv"].transpose(0, 2, 1).reshape(512, 5120)
    projected = project_kv(_mx(c[:n]), wkv, qkv["skv"])
    increment = window_records(
        np.pad(projected, ((0, 8 - n), (0, 0))),
        params["kv_gamma"],
        rotation[8:16, :, 0],
        rotation[8:16, :, 1],
        norm_eps=RMS_NORM_EPS,
    )
    history = params["initial"].copy()
    history[slots[8 : 8 + n]] = increment[:n]
    fn, gamma, scale, bias, weight, weight_scale = params["hc"]
    front = hc_pre_rms(x, pre_mix, fn, gamma, scale, bias, norm_eps=RMS_NORM_EPS)
    qa = qa_projection(*quantize(front["norm"], "ocp_e4m3"), weight, weight_scale)
    qr = rms_norm(qa, params["qa_gamma"], eps=RMS_NORM_EPS)
    angles = rotation[[*range(8 + n, 15 + n), 0]]
    cos, sin = angles[..., 0], angles[..., 1]
    current = window_qkv(
        qr,
        front["norm"],
        qkv["wq"].transpose(0, 2, 1).reshape(32768, 1280),
        qkv["sq"].transpose(1, 0, 2).reshape(32768, 40),
        wkv,
        qkv["skv"],
        cos,
        sin,
    )
    records = window_records(current["kv_sum"], params["kv_gamma"], cos, sin, norm_eps=RMS_NORM_EPS)
    window = history.copy()
    window[slots[16:]] = records[:7]
    visible = np.full((8, 128), -1, dtype="<i4")
    visible[:7, : 8 + n] = slots[: 8 + n]
    visible[:7, 8 + n : 15 + n] = slots[16:]
    swa = attend(current["query"], window, visible, params["sink"])
    packed = _mx(rotate(swa, cos, -sin).reshape(8, 8, 4096))
    wo = recipes_wo(packed, **logical_wo_weights(params["wo"]))
    # K201 reduces 80 K64 owners after splitting each HF32 coefficient
    # into a high BF16 and a BF16 residual. A single full dot can change
    # a downstream E4M3 code even when the first post_z is almost identical.
    coeff = attention_coefficients(x, fn, scale, bias, cube=True)
    post_z = hc_post(wo, x, coeff)
    mixed = hc_pre_rms(post_z, coeff[:, :4], **params["ffn"], norm_eps=RMS_NORM_EPS)
    return dict(
        history=history, window=window, swa=swa, post_z=post_z, xffn=mixed["norm"], ffn_coeff=mixed["coefficients"]
    )


def check_attention_tasks(graph, kernels, rounds, device, *, placement=DEFAULT_CORE_IDS):
    """Use task instances to distinguish history/query KV and repeated layers in one Run."""
    order = (231, 18, 20, 221, 201, 229, 1, 14, 18, 20, 226, 17, 216, 221, 134, 26, 101, 234)
    tasks = graph["tasks"]
    ids = [str(t["task_id"]) for t in tasks]
    roles = [t["kernel_ids"][0] for t in tasks]
    starts = [i for i, k in enumerate(roles) if k == 231]
    assert len(starts) in (1, 3)
    intervals = defaultdict(list)
    for begin, end in kernels.values():
        assert endpoint(begin) == endpoint(end)
        intervals[str(begin["task_id"])].append((begin, end))
    by_task = defaultdict(list)
    for barrier in rounds:
        assert barrier["complete"]
        by_task[str(barrier["arrivals"][0]["task_id"])].append(barrier)
    edges = {(str(e["pred"]), str(e["succ"])) for e in graph["edges"]}

    def ordered(*chain):
        assert set(pairwise(chain)) <= edges, (chain, edges)
        task_barrier._ordered([(tid, task_barrier._bounds(intervals[tid])) for tid in chain])

    dense = tuple(placement[interleaved_owner(i)] for i in range(80))
    kv = tuple(placement[interleaved_owner(i)] for i in range(80, 120))
    groups = {
        201: (1, dense, 1),
        229: (4, placement, 2),
        18: (7, kv, 1),
        1: (1, dense, 1),
        226: (1, dense, 2),
        216: (4, placement, 3),
        221: (4, placement, 7),
        26: (0, dense[:64], 1),
        101: (5, dense, 2),
        234: (6, dense, 2),
    }
    for start in starts:
        assert tuple(roles[start : start + len(order)]) == order
        stage = ids[start : start + len(order)]
        for chain in ((0, 1, 2, 3, 4, 5, 8, 9, 13, 14), (4, 6, 7, 10, 11, 12, 14), (14, 15, 16, 17)):
            ordered(*(stage[i] for i in chain))
        if len(starts) == 3:
            ordered(ids[roles.index(236)], stage[0])
            ordered(ids[start - 1], stage[4])
            ordered(stage[-1], ids[start + len(order)])
        for i, (role, tid) in enumerate(zip(order, stage, strict=True)):
            runs = intervals[tid]
            assert len(runs) == 4 * tasks[start + i]["block_num"] == len({endpoint(a) for a, _ in runs})
            if role == 231:
                assert all(a["core_id"] == placement[interleaved_owner(a["block_idx"])] for a, _ in runs)
            selected = []
            for barrier in by_task[tid]:
                arrivals = tuple(barrier["arrivals"].values())
                first = arrivals[0]
                assert {str(a["task_id"]) for a in arrivals} == {tid}
                members = {endpoint(a) for a in arrivals}
                if first["kind"] == "block":
                    assert members == task_barrier._members((device,), (first["core_id"],))
                if first["kind"] != "group":
                    continue
                if role == 134:
                    assert first["group_id"] in {2, *range(32, 48)}
                else:
                    assert first["group_id"] == groups[role][0]
                    assert members == task_barrier._members((device,), groups[role][1])
                selected.append(barrier)
            if role == 134:
                cores = tuple(tuple(placement[owner] for owner in team) for team in FA_GROUPS)
                task_barrier._check_paged_attention(selected, (device,), cores)
            elif role in groups:
                assert len(selected) == groups[role][2], (tid, role, len(selected))
