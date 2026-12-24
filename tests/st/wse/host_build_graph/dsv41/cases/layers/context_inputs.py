# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed long-context history for the resident and per-layer WSE tests."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ..common.golden import generated_inputs as fixtures
from ..common.golden.backbone import sample
from ..common.golden.index_history import with_index_history
from .l0_swa import golden as swa
from .l2_c2_full import golden as c2
from .l20_c1_full import golden as c1

START_1K = 1024 - 8
START_128K = 128 * 1024 - 8


def _paged(rng, directory, ratio, start):
    lengths = np.arange(start + 1, start + 9, dtype="<i4")
    slots = (lengths[:, None] - 128 + np.arange(128, dtype="<i4")) % 256
    data = dict(
        q=fixtures._bits(rng.normal(size=(8, 64, 512))),
        sinks=rng.uniform(-0.5, 0.5, 64).astype("<f4"),
        ori_kv=fixtures._window(rng).reshape(2, 128, 1, 544),
        ori_block_table=np.array([[0, 1]], "<i4"),
        ori_sparse_indices=slots[:, None, :],
        ori_topk_length=np.full((8, 1), 128, "<i4"),
    )
    if ratio:
        pages = (start + 8) // (128 * ratio)
        # Preserve the named FA fixture's random stream before generating KV.
        # The layer loader reads only KV, pages, visible slots and sinks.
        for length in lengths:
            rng.permutation(length // ratio)
        packed = rng.integers(0, 256, (pages * 128, 256), dtype="u1")
        scales = fixtures._bits(rng.uniform(0.125, 0.5, (pages * 128, 32))).view("u1")
        data.update(
            cmp_block_table=np.arange(pages - 1, -1, -1, dtype="<i4")[None, :],
            cmp_kv=np.concatenate((packed, scales), axis=1).reshape(pages, 128, 1, 320),
        )
    hashes = {}
    for name, array in data.items():
        path = directory / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "sample.json").write_text(json.dumps({"hashes": hashes}) + "\n")


def _history(name, start):
    """Publish the complete group atomically when pytest workers start together."""
    suffix = {START_1K: "1k", START_128K: "128k"}[start]
    group = f"{name}-{suffix}"
    version = hashlib.sha256(Path(__file__).read_bytes() + Path(fixtures.__file__).read_bytes()).hexdigest()
    root = Path(os.environ["DSV41_FIXTURES"]) / version
    destination = root / group
    if destination.is_dir():
        return str(destination)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as stage:
        directory = Path(stage) / group
        directory.mkdir()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "little"))
        if name.startswith("window-"):
            fixtures._binary(
                directory, initial=fixtures._window(rng), slots=np.arange(start, start + 8, dtype="<u4") % 256
            )
        else:
            _paged(rng, directory, {"swa": 0, "c1": 1, "c2": 2}[name], start)
        try:
            directory.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return str(destination)


def window(layer, start):
    name = f"window-{layer}"
    return _history(name, start) if start in (START_1K, START_128K) else str(fixtures.generated(name))


def source_inputs(layer, start):
    if layer == 0:
        opts = swa.make_inputs("l0_swa").options
        page = _history("swa", start)
        return sample(
            dict(opts, cache_capture=window(0, start), swa_sample=page, swa_window_source=page), round_up_ep=True
        )
    opts = c2.input_options("l2_c2_full") if layer == 2 else c1.input_options("l20_c1_full")
    opts.update(
        index_start=start, cache_capture=window(layer, start), fa_sample=_history(f"c{opts['index_ratio']}", start)
    )
    return with_index_history(sample(opts, round_up_ep=layer == 20))
