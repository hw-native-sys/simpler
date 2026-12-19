# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical layer inputs and the full expert projection for the fixed external EP rows."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations, weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated

from . import mhc
from .numerics import mx_quantize
from .quant import quantize


@dataclass
class LayerSample:
    options: dict
    tensors: dict
    incoming: dict
    front: tuple
    gate: tuple
    expert_weights: object
    ep_mx: tuple
    index: dict
    sliding: tuple
    attention: dict
    resident: dict = None
    remote_expert_outputs: object = None
    engram: dict | None = None


def slot_rows():
    return [
        [[1, 0], [0, 3]],
        [[1, 1], [1, 2]],
        [[0, 2]],
        [[0, 3], [0, 6], [0, 1], [0, 4], [0, 7], [0, 2], [0, 5], [0, 0]],
    ]


def sample(options, *, round_up_ep=False):
    common = {
        "projection": str(generated("projection")),
        "rotation": str(generated("rotation")),
        "capture": False,
        "stage": "hc_qr",
        "input_layout": "sharded",
        "kv_projection": str(generated("kv_projection")),
        "kv_norm": str(generated("kv_norm")),
        "output_chain": True,
        "capture_root": str(generated("wo")),
        "post_chain": True,
        "native_root": str(generated("hc")),
        "gate": True,
        "tie_case": True,
        "slot_rows": slot_rows(),
        "delivery_rows": (9, 10, 8, 8),
        "compact_expert_weights": True,
    }
    options = dict(common, **options)
    source = activations(options.get("expert_seed", 41112))
    incoming = {}
    seed = options.get("seed", 41080)
    from .paged_attention import read_inputs  # noqa: PLC0415

    attention = read_inputs(options["fa_sample"]) if options.get("fa_sample") else None
    index = None
    sliding = None
    if options.get("connected_index"):
        import numpy as np  # noqa: PLC0415

        from .indexer import stage_inputs  # noqa: PLC0415

        index = stage_inputs(options["index_seed"], options["index_ratio"], options["index_start"])
        sample_root = Path(options["fa_sample"])
        index["main_page_table"] = np.load(sample_root / "cmp_block_table.npy", allow_pickle=False).ravel().tolist()
        index["external_pool_slots"] = int(
            np.load(sample_root / "cmp_kv.npy", mmap_mode="r", allow_pickle=False).nbytes // 320
        )
    if options.get("swa_sample"):
        from .window import chained_slots  # noqa: PLC0415
        from .window import sample as window_sample  # noqa: PLC0415

        sliding = chained_slots(options), window_sample(options)[-1].ravel()
    operands = mhc.fixture(seed, options.get("input_pattern", "normal"))
    layer = options.get("layer")
    engram_case = {1: "fixed_batch", 14: "masked"}.get(layer)
    engram = None
    if engram_case is not None:
        from .engram import make_inputs  # noqa: PLC0415

        engram = make_inputs(engram_case, seed=4191 + layer)
        engram.pop("x")
        operands[0][engram["image_mask"], 0, 0] = -0.0
    return LayerSample(
        options,
        dict(ep=SimpleNamespace(data=source)),
        incoming,
        (operands, mhc.qr_fixture(seed)[0]),
        mhc.ffn_inputs(seed, options.get("tie_case", False))[-2:],
        weights,
        mx_quantize(source) if round_up_ep else quantize(source, "ocp_e4m3"),
        index,
        sliding,
        attention,
        engram=engram,
    )
