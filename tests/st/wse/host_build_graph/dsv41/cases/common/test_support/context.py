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
from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import backbone as fixtures
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import backbone as indexer
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import sample, with_index_history
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant, ordered_ids, position_scores
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, quantize, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    NAMES,
    bind_selection,
    private_window_and_cache,
)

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
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa import inputs as swa  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import inputs as c2  # noqa: PLC0415

    if layer == 0:
        opts = swa.make_inputs("l0_swa").options
        page = _history("swa", start)
        return sample(dict(opts, cache_capture=window(0, start), swa_sample=page, swa_window_source=page))
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import inputs as c1  # noqa: PLC0415

    opts = c2.input_options("l2_c2_full") if layer == 2 else c1.input_options("l20_c1_full")
    opts.update(
        index_start=start, cache_capture=window(layer, start), fa_sample=_history(f"c{opts['index_ratio']}", start)
    )
    return with_index_history(sample(opts))


def reindex_sample(index, seed):
    return dict(index, operands=indexer.operands(seed), qweights=[indexer.qweights(seed, head) for head in range(32)])


def _c1_front(inputs):
    """Replay only the prefix of evaluate_recipes needed to build an index input."""
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    hidden = layer_math._recipes_hc_pre_rms(x, pre, fn, gamma, scale, bias)["norm"]
    encoded = mx_decode(*quantize(hidden, "ocp_e4m3")).astype(np.float64)
    qa = bf16((encoded @ mx_decode(w, ws).astype(np.float64).T).astype(np.float32))
    return hidden, rms_norm(qa, inputs.front[1], eps=1e-20)


def _source_scores(cfg, index, hidden, qr, cache):
    """Use the same projections and BF16 position scores as the original indexer."""
    _, _, ww, _, _, _, _, cs_q = index["operands"]
    packet = layer_math.recipes_query_packet(mx_decode(*quantize(qr, "ocp_e4m3")), index["qweights"], cs_q, cfg)
    queries = dequant(packet[..., :64], packet[..., 64:])
    weights = bf16((bf16(hidden).astype(np.float64) @ ww.astype(np.float64).T).astype(np.float32) / np.float32(64.0))
    pages = index["history"][0]
    for token, query in enumerate(queries):
        positions = np.arange((cfg["index_start"] + token + 1) // cfg["index_ratio"], dtype="<i4")
        slots = 128 * pages[positions // 128] + positions % 128
        keys = dequant(cache["split_k"][slots], cache["split_s"][slots])
        yield position_scores(keys @ query.T, weights[token])


def _c2_source(inputs):
    cfg = dict(inputs.options, layer=2)
    hidden, qr = _c1_front(inputs)
    cache = layer_math._recipes_source_cache(cfg, hidden, inputs.attention, inputs.index)
    ids = layer_math._recipes_select_ids(
        cfg,
        qr,
        hidden,
        inputs.index,
        cache["split_k"],
        cache["split_s"],
        inputs.index["history"][0],
        None,
    )
    return cache, ids


def _candidate_blocks(scores):
    # The retrieval contract always retains a partially filled last block.
    maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), 8))
    if len(scores) % 8:
        maxima[-1] = np.inf
    return ordered_ids(maxima, np.arange(len(maxima), dtype="<i4"), 2048)


def c1_full(inputs, *, wse_mhc=False):
    """Keep the original Top-512 and compute the additional block handoff over all visible keys."""
    result = layer_math.evaluate_recipes(inputs, wse_mhc=wse_mhc)
    hidden, qr = _c1_front(inputs)
    scores = _source_scores(inputs.options, inputs.index, hidden, qr, result)
    result["candidates"] = [_candidate_blocks(row) for row in scores]
    return result


def cpu_predecessor(inputs):
    """Recompute only the producer stages, without accessing incoming device buffers."""
    cfg = inputs.options
    layer = cfg["layer"]
    table = inputs.attention["table"].copy()
    if layer == 3:
        cache, ids = _c2_source(inputs)
        return dict(pool=cache["pool"], table=table, ids=ids)
    if layer not in (24, 25):
        raise ValueError(f"no CPU predecessor for L{layer}")
    # L24 has private projections. Recover the source scan from the L20 seed.
    index = reindex_sample(inputs.index, cfg["index_seed"]) if layer == 24 else inputs.index
    hidden, qr = _c1_front(inputs)
    source = dict(cfg, layer=20)
    cache = layer_math._recipes_source_cache(source, hidden, inputs.attention, index)
    scores = _source_scores(source, index, hidden, qr, cache)
    blocks = layer_math.headers([_candidate_blocks(row) for row in scores], 2048).view("<i4")[:, 0]
    scan = dict(
        candidates=blocks[:, 1:],
        lengths=blocks[:, 0],
        combined=[cache["combined_k"]] * 8,
        combined_pages=index["history"][1].copy(),
    )
    if layer == 24:
        return dict(
            pool=cache["pool"],
            table=table,
            **scan,
            read_only_cache=dict(split_k=cache["split_k"], split_s=cache["split_s"]),
            index_cache_basis=cfg["index_history_basis"],
        )
    reindex = reindex_sample(index, cfg["index_seed"] + 4)
    ids = layer_math._recipes_select_ids(dict(cfg, layer=24), qr, hidden, reindex, None, None, None, scan)
    return dict(pool=cache["pool"], table=table, ids=ids)


def cpu_inputs(inputs):
    return replace(inputs, incoming=cpu_predecessor(inputs))


def _native_inputs(inp, layer, source):
    base, cache, incoming = private_window_and_cache(inp, layer, source)
    if layer != 24:
        bind_selection(inp, base, cache, incoming, id_layer=2 if layer == 3 else 24)
        return
    candidates, counts = cache.rows("candidate_blocks", 2048)
    inp.incoming = dict(
        incoming,
        candidates=candidates,
        lengths=counts,
        read_only_cache=dict(
            split_k=cache.read("split_k", 0, "u1", (-1, 64)),
            split_s=cache.read("split_s", 0, "u1", (-1, 4)),
        ),
        combined=[cache.read("combined_k", c, "u1", (-1, 544)) for c in range(8)],
        index_cache_basis=cache.meta.get("index_cache_basis"),
        combined_pages=cache.read("combined_pages", 0, "<u4", (-1,)),
        provenance=cache.reads,
    )


def make_inputs(layer, case):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa import inputs as swa  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import inputs as c2  # noqa: PLC0415

    if layer == 0 and case == "with_engram":
        return swa.make_inputs(case)
    if layer == 2 and case in ("with_engram", "cross_page_top512"):
        return c2.make_inputs(case)
    name = case.removesuffix("_128k")
    standalone = name.endswith("_standalone")
    source = {3: 2, 24: 20, 25: 20}.get(layer, layer)
    if name.removesuffix("_standalone") != NAMES[layer] or (standalone and layer == source):
        raise ValueError(case)
    if case.endswith("_128k"):
        inp = source_inputs(source, START_128K)
    elif source == 20:
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import inputs as c1  # noqa: PLC0415

        inp = c1.make_inputs(NAMES[source])
    else:
        inp = {0: swa, 2: c2}[source].make_inputs(NAMES[source])
    if layer == source:
        return inp
    inp.options["layer"] = layer
    if layer == 24:
        inp.index = reindex_sample(inp.index, inp.options["index_seed"] + 4)
    if standalone:
        inp.options["rotated_cache_by_layer"] = {str(layer): window(layer, inp.options["index_start"])}
        inp.incoming = dict(cpu_predecessor(inp), cpu_fixture=True)
    else:
        _native_inputs(inp, layer, source)
    return inp


def reference(inputs):
    layer = inputs.options["layer"]
    if layer == 3:
        return layer_math.layer_reference(cpu_inputs(inputs), wse_mhc=True)
    if layer in (2, 14):
        # Match the 80 WSE owner reductions, as in L24. A5 uses the dense Recipes path.
        return layer_math.layer_reference(inputs, wse_mhc=True)
    if layer == 24:
        return layer_math.layer_reference(cpu_inputs(inputs))
    if inputs.options.get("index_start") == START_128K and layer == 20:
        return layer_math.layer_outputs(inputs, c1_full(inputs))
    return layer_math.layer_reference(inputs)


def check_c1_precision(case, views, *, observations=None, provenance=None, exported=None):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import golden as c1  # noqa: PLC0415

    if case == NAMES[20]:
        return c1.check_precision(case, views, observations=observations, provenance=provenance, exported=exported)
    layer = 20 if case == NAMES[20] + "_128k" else 24
    inputs = make_inputs(layer, case)
    if provenance is not None and list(provenance) != list(inputs.incoming.get("provenance", ())):
        raise ValueError("native predecessor provenance differs from the actual layer inputs")
    if layer == 24:
        return layer_math.check_layer_precision(
            case, cpu_inputs(inputs), views, observations=observations, exported=exported, wse_mhc=True
        )
    # L20's short layer_reference derives blocks from the selected row count.
    # Supply the full-scan block records before applying the same output checks.
    expected = reference(inputs)
    if exported is not None and (
        expected.keys() != exported.keys()
        or any(
            value.dtype != exported[name].dtype
            or value.shape != exported[name].shape
            or value.tobytes() != exported[name].tobytes()
            for name, value in expected.items()
        )
    ):
        raise ValueError("native predecessor references differ from the logical layer inputs")
    results = layer_math.measure_layer_outputs(inputs, views, expected)
    if observations is not None:
        observations.update(results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {res}" for name, res in results.items() if not res["passed"]]
    return errors, sum(res["elements"] for res in results.values())
