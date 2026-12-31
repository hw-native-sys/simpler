# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check compressed-cache attention and rescan without intermediate Host submissions."""

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import ordered_ids
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import headers
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import assert_scan_attention_graph
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, same_span
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_reindex_fa import golden as reindex_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval.golden import verify_scan_sources
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def split_scan_inputs(inputs, *, shift_pages):
    """Prepare split K/S while the independent reference uses interleaved records."""
    packed = inputs["combined"]
    split_pages = inputs["combined_pages"]
    if shift_pages:
        # Shift split pages by one physical page. A page holds 16 groups of eight keys.
        packed = np.roll(packed, 16, axis=0)
        split_pages = (split_pages + 1) % len(split_pages)
    split = dict(split_k=packed[:, :512].reshape(-1, 64), split_s=packed[:, 512:].reshape(-1, 4))
    return dict(
        inputs,
        query_codes=inputs["query"],
        scan_weights=inputs["weight"],
        cand_pool=inputs["blocks"],
        history=(split_pages,),
        read_only_cache=split,
    )


@pytest.mark.parametrize(
    "case,remap",
    [pytest.param(case, False, id=case) for case in reindex_golden.CASES]
    + [pytest.param("fixed_batch", True, id="remapped")],
)
def test_c1_reindex_fa(case, remap, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = reindex_golden.make_inputs(case)
    args = split_scan_inputs(inputs, shift_pages=case == "history_128k")
    if remap:
        args["core_ids"] = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), physical_core_id(0))
    logical = reindex_golden.logical_inputs(inputs)
    ids = [ordered_ids(scores, coordinates, 512) for scores, coordinates in reindex_golden.compute_scores(logical)]
    expected_headers = headers(ids, 512).view("<i4").reshape(8, 513)
    expected_attention = reindex_golden.c1_reuse_attention(
        logical["q"], logical["window"], logical["visible"], logical["sink"], logical["pool"], logical["table"], ids
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        scan, binding = retrieval.prepare_reindex(worker, args)
        handle = worker.register(retrieval.build_program(scan, tmp_path / "build"))
        try:
            previous = None
            for run in range(2):
                capture = tmp_path / f"capture-{run}"
                config = CallConfig()
                config.enable_dep_gen = True
                config.output_prefix = str(capture)
                with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
                    scan.batch.wait(retrieval.launch_reindex(worker, handle, scan, binding, config), timeout=300)
                submit.assert_called_once()
                graph = json.loads((capture / "deps.json").read_text())
                assert_scan_attention_graph(graph)
                assert verify_scan_sources(worker, scan) > 0
                roots = scan.output_addresses["selected_positions"]
                assert set(roots) == {group[0] for group in LI_GROUPS}
                for token, group in enumerate(LI_GROUPS):
                    np.testing.assert_array_equal(read(worker, roots[group[0]], "<i4", (513,)), expected_headers[token])
                replicas = scan.outputs["selection_fa"]
                assert len(replicas) == 80
                for key, endpoint in replicas.items():
                    fields = binding["endpoints"][key]
                    assert same_span(endpoint, fields["selection"])
                    token, _, lane = key
                    if "length" in fields:
                        count = max(0, min(128, len(ids[token]) - 128 * (lane - 1)))
                        assert read(worker, fields["length"], "<u4", (1,))[0] == count
                        if count:
                            selected = ids[token][128 * (lane - 1) : 128 * (lane - 1) + count]
                            slots = 128 * inputs["table"][selected // 128].astype("i8") + selected % 128
                            np.testing.assert_array_equal(
                                read(worker, fields["records"].slice(0, 320 * count), "u1", (count, 320)),
                                inputs["pool"][slots],
                            )
                    np.testing.assert_array_equal(read(worker, endpoint, "<i4", (513,)), expected_headers[key[0]])
                observed = np.stack([read(worker, ep, "bf16", (32, 512)) for ep in binding.output_endpoints])
                if previous is not None:
                    np.testing.assert_array_equal(observed, previous)
                previous = observed
                tolerance = reindex_golden.SPARSE_ATTN
                result = reindex_golden.measure(
                    observed.reshape(expected_attention.shape), expected_attention, tolerance
                )
                assert result["passed"], result
        finally:
            scan.batch.close()
            worker.unregister(handle)


def _joint_preflight(worker, inputs, devices, monkeypatch):
    def reject_write(*args, **kwargs):
        pytest.fail("An invalid cache reached upload or submit")

    offsets = dict(
        split_k=72 << 20, split_s=73 << 20, combined_k=74 << 20, split_pages=75 << 20, combined_pages=76 << 20
    )
    pool = retrieval.bind_index_cache(
        worker,
        inputs["history"][0],
        inputs["combined_pages"],
        owners=range(8),
        owner_placement={i: (0, i) for i in range(8)},
        offsets=offsets,
        device_ids=devices,
        initial=dict(inputs["read_only_cache"], combined_k=inputs["combined"]),
    )
    words = pool["split_table"]
    old = read(worker, pool["split_pages"]["endpoints"][0], "<u4", words.shape)
    assert len(words) > 1 and not np.array_equal(words, np.roll(words, 1))
    base = set(worker._fixed_allocations)
    with monkeypatch.context() as guard:
        guard.setattr(worker, "copy_to", reject_write)
        guard.setattr(worker, "_submit_locked", reject_write)
        original = pool["split_k"]
        other_worker = dict(original, image=replace(original["image"], worker=object()))
        for bad, diagnostic in (
            (dict(pool, split_k=other_worker), "another Worker"),
            (dict(pool, split_table=np.roll(words, 1)), "page table"),
        ):
            with pytest.raises(ValueError, match=diagnostic):
                retrieval.prepare_reindex(worker, dict(inputs, index_cache=bad), device_ids=devices)
            assert set(worker._fixed_allocations) == base
    # A new, legitimate initializer on this same Worker supersedes the old
    # image even though all addresses, logical owners and pages are identical.
    original_pool = pool
    altered = dict(inputs["read_only_cache"], combined_k=inputs["combined"])
    altered["split_k"] = altered["split_k"].copy()
    altered["split_k"][23, 15] ^= np.uint8(1)
    pool = retrieval.bind_index_cache(
        worker,
        inputs["history"][0],
        inputs["combined_pages"],
        owners=range(8),
        owner_placement={i: (0, i) for i in range(8)},
        offsets=offsets,
        device_ids=devices,
        initial=altered,
    )
    with monkeypatch.context() as guard:
        guard.setattr(worker, "copy_to", reject_write)
        guard.setattr(worker, "_submit_locked", reject_write)
        with pytest.raises(ValueError, match="generation"):
            retrieval.prepare_reindex(worker, dict(inputs, index_cache=original_pool), device_ids=devices)
        assert set(worker._fixed_allocations) == base
    replacement, _ = retrieval.prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
    try:
        with monkeypatch.context() as guard:
            guard.setattr(worker, "copy_to", reject_write)
            guard.setattr(worker, "_submit_locked", reject_write)
            with pytest.raises(ValueError, match="overlap"):
                retrieval.prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
    finally:
        replacement.batch.close()
    assert set(worker._fixed_allocations) == base
    pool = retrieval.bind_index_cache(
        worker,
        inputs["history"][0],
        inputs["combined_pages"],
        owners=range(8),
        owner_placement={i: (0, i) for i in range(8)},
        offsets=offsets,
        device_ids=devices,
        initial=dict(inputs["read_only_cache"], combined_k=inputs["combined"]),
    )
    upload = worker.copy_to
    gm = worker.device_memory().get_base_addr(memory="global")
    for failure in ("pool", "workspace"):
        copies = []

        def interrupt(dst, src, **kwargs):
            target = "pool" if gm.base <= dst.base < gm.base + gm.nbytes else "workspace"
            if target == failure and (failure == "pool" or len(copies) == 2):
                raise OSError(f"injected attention {failure}")
            copies.append(target)
            return upload(dst, src, **kwargs)

        with monkeypatch.context() as guard:
            guard.setattr(worker, "copy_to", interrupt)
            with pytest.raises(OSError, match=f"injected attention {failure}"):
                retrieval.prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
        assert set(copies) == {"workspace"} and (len(copies) == 2 if failure == "workspace" else len(copies) > 2)
        assert set(worker._fixed_allocations) == base
    np.testing.assert_array_equal(read(worker, pool["split_pages"]["endpoints"][0], "<u4", words.shape), old)
    scan, bound = retrieval.prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
    assert bound["source"].published and bound["source"].upload is None
    scan.batch.close()
    assert set(worker._fixed_allocations) == base


def test_c1_reindex_preflight(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = split_scan_inputs(reindex_golden.make_inputs("history_513"), shift_pages=False)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        _joint_preflight(worker, inputs, st_device_ids, monkeypatch)
