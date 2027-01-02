# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression cases for the bound Scan entry."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import make_sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import check_selection
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    check_retrieval,
    read,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.sparse_attn.reuse_audit import check_scan_headers
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import RetrievalMode

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


# ── Execution ─────────────────────────


@pytest.mark.manual(["wsesim"])
def test_c1_tail_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    short = dict(samples.make_inputs("fixed_batch"), candidate_offset=6 << 20)
    long = dict(samples.make_inputs("candidate_capacity"), candidate_offset=6 << 20)
    full = dict(short, cand_pool=[[0, 1]] * 8)
    sparse = dict(short, cand_pool=[[], [0], [1], [1, 0], [], [1], [0], []])
    del full["candidate_offset"], sparse["candidate_offset"]
    images, regions = {}, {}
    prior = None
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for step, (label, data) in enumerate(
            (("long", long), ("short", short), ("long", long), ("full", full), ("sparse", sparse), ("full", full))
        ):
            scan = program.prepare(worker, data, mode=RetrievalMode.C1)
            handle = worker.register(program.build_program(scan, tmp_path / f"build-{step}"))
            try:
                if prior is not None:
                    assert prior.batch._state == "closed"
                    with pytest.raises(RuntimeError, match="inactive SRAM binding"):
                        program.launch(worker, handle, prior, CallConfig())
                rescan = "cand_pool" in data
                for field in ("selection_fa", "cand_pool"):
                    sites = tuple((ep.core, ep.address.base, ep.nbytes) for ep in scan.outputs.get(field, {}).values())
                    if sites and (field == "cand_pool" or rescan):
                        assert sorted(sites) == regions.setdefault(field, sorted(sites))
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = {
                        name: {
                            owner: read(worker, ep, "<i4", (1, -1)) for owner, ep in scan.output_addresses[name].items()
                        }
                        for name in ("selected_positions", "candidate_blocks")
                    }
                    sample = (
                        dict(
                            data,
                            query=data["query_codes"],
                            weight=data["scan_weights"],
                            blocks=data.get("cand_pool"),
                            combined=data["read_only_cache"]["combined_k"],
                            combined_pages=data["history"][1],
                        )
                        if rescan
                        else data
                    )
                    errors, count = check_selection(sample, views, 1, rescan, check_attention=False, ordered=True)
                    assert count > 0 and not errors, errors
                    check_scan_headers(worker, scan, views)
                    contents = tuple(row.tobytes() for values in views.values() for row in values.values())
                    assert contents == images.setdefault(label, contents)
            finally:
                worker.unregister(handle)
            prior = scan
        assert images["long"] != images["short"] and images["full"] != images["sparse"]
        prior.batch.close()


@pytest.mark.manual(["wsesim"])
def test_c1_uneven_reader_rounds_and_replay(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify independent 2-rank reader pairs under uneven rounds and repeated replay."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    base = samples.make_inputs("candidate_capacity")
    # Skew candidate pool counts across tokens so server cores serve unequal reader rounds (0, 1, 2, 3+).
    uneven = dict(
        base,
        core_ids=(119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0),
        cand_pool=[list(range(300)), [], list(range(60)), list(range(500)), [], list(range(15)), list(range(700)), [0]],
    )
    sample = dict(
        uneven,
        query=uneven["query_codes"],
        weight=uneven["scan_weights"],
        blocks=uneven["cand_pool"],
        combined=uneven["read_only_cache"]["combined_k"],
        combined_pages=uneven["history"][1],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        scan = program.prepare(worker, uneven, mode=RetrievalMode.C1)
        handle = None
        try:
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            counts = {token: len(uneven["cand_pool"][token]) for token in range(8)}
            assert len(set(counts.values())) >= 4
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(3):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = {
                        name: {
                            owner: read(worker, ep, "<i4", (1, -1)) for owner, ep in scan.output_addresses[name].items()
                        }
                        for name in ("selected_positions", "candidate_blocks")
                    }
                    errors, count = check_selection(sample, views, 1, True, check_attention=False, ordered=True)
                    assert count > 0 and not errors, errors
                    assert golden.verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
        finally:
            try:
                scan.batch.close()
            finally:
                if handle is not None and scan.batch._state == "closed":
                    worker.unregister(handle)


@pytest.fixture
def direct_cache(st_platform, st_device_ids, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs("fixed_batch")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def publish(base, **offsets):
            names = ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
            return program.bind_index_cache(
                worker,
                *inputs["history"][:2],
                owners=range(8),
                offsets={name: offsets.get(name, base + (i << 20)) for i, name in enumerate(names)},
                initial=inputs["read_only_cache"],
                device_ids=st_device_ids,
            )

        yield worker, inputs, publish


def test_cache_replacement_after_disjoint_publication(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    other = publish(24 << 20)
    program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1).batch.close()
    inputs["read_only_cache"]["split_k"] = inputs["read_only_cache"]["split_k"] ^ np.uint8(1)
    replacement = publish(16 << 20)
    with pytest.raises(ValueError, match="generation"):
        program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)
    for cache in (other, replacement):
        program.prepare(worker, dict(inputs, index_cache=cache), mode=RetrievalMode.C1).batch.close()


def test_cache_reader_blocks_partial_overlap(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    scan = program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)
    try:
        other = publish(24 << 20)
        with patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached upload")):
            with pytest.raises(ValueError, match="active readers"):
                publish(32 << 20, combined_pages=(16 << 20) + 4)
    finally:
        scan.batch.close()
    publish(32 << 20, combined_pages=(16 << 20) + 4)
    with pytest.raises(ValueError, match="generation"):
        program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)
    program.prepare(worker, dict(inputs, index_cache=other), mode=RetrievalMode.C1).batch.close()


def test_cache_interrupted_publication(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    other = publish(24 << 20)
    before = original["split_s"]["endpoints"][0]
    upload = worker.copy_to
    inputs["read_only_cache"]["split_k"] = inputs["read_only_cache"]["split_k"] ^ np.uint8(1)

    def interrupt(dst, src):
        upload(dst, src)
        raise OSError("interrupted publication")

    with patch.object(worker, "copy_to", interrupt), pytest.raises(OSError, match="interrupted publication"):
        publish(32 << 20, split_k=17 << 20)
    np.testing.assert_array_equal(
        read(worker, before, "u1", (before.nbytes,)), inputs["read_only_cache"]["split_k"].ravel()[: before.nbytes]
    )
    with pytest.raises(ValueError, match="generation"):
        program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)
    program.prepare(worker, dict(inputs, index_cache=other), mode=RetrievalMode.C1).batch.close()
    retry = publish(32 << 20, split_k=17 << 20)
    program.prepare(worker, dict(inputs, index_cache=retry), mode=RetrievalMode.C1).batch.close()


def test_cache_rejects_mixed_split_images(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    other = publish(24 << 20)
    with pytest.raises(ValueError, match="mixed index cache generations"):
        program.prepare(
            worker, dict(inputs, index_cache=dict(original, split_s=other["split_s"])), mode=RetrievalMode.C1
        )


def test_cache_malformed_replacement_preserves_generation(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    with patch.object(worker, "copy_to", side_effect=AssertionError("invalid cache reached upload")):
        keys = inputs["read_only_cache"]["split_k"]
        inputs["read_only_cache"]["split_k"] = keys.view("<u2")
        with pytest.raises(ValueError, match="packed index cache"):
            publish(16 << 20)
        inputs["read_only_cache"]["split_k"] = keys
        inputs["history"] = (np.array([1 << 32]), inputs["history"][1])
        with pytest.raises(ValueError, match="page table"):
            publish(16 << 20)
    program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1).batch.close()


def test_cache_requires_prepared_images(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    other = publish(24 << 20)
    missing = {name: dict(original[name], image=None) for name in ("split_k", "split_s", "split_pages")}
    with pytest.raises(ValueError, match="missing index cache"):
        program.prepare(worker, dict(inputs, index_cache=dict(original, **missing)), mode=RetrievalMode.C1)
    request = dict(inputs, index_cache=original)
    scan = program.prepare(worker, request, mode=RetrievalMode.C1)
    try:
        with patch.object(worker, "_submit_locked", side_effect=AssertionError("substituted cache reached launch")):
            request["index_cache"] = other
            with pytest.raises(ValueError, match="generation changed"):
                program.launch(worker, None, scan, CallConfig())
            del request["index_cache"]
            with pytest.raises(ValueError, match="generation changed"):
                program.launch(worker, None, scan, CallConfig())
    finally:
        scan.batch.close()


def test_cache_at_window_start(direct_cache, tmp_path):
    worker, inputs, publish = direct_cache
    cache = publish(0)
    inputs = dict(inputs, index_cache=cache)
    scan = program.prepare(worker, inputs, mode=RetrievalMode.C1)
    try:
        arena = next(iter(scan.arenas.values()))
        offset = arena.address.base - worker.device_memory().get_base_addr(coreid=arena.core).base
        with patch.object(worker, "copy_to", side_effect=AssertionError("workspace overlap reached upload")):
            with pytest.raises(ValueError, match="allocated SRAM"):
                program.bind_main_cache(
                    worker,
                    inputs["read_only_cache"]["pool"],
                    inputs["table"],
                    owners=(arena.core,),
                    owner_placement={arena.core: (0, arena.core)},
                    offset=0,
                    page_offset=offset,
                    device_ids=scan.device_ids,
                )
        handle = worker.register(program.build_program(scan, tmp_path / "build"))
        scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
        check_retrieval(worker, scan, golden, inputs)
        worker.unregister(handle)
    finally:
        scan.batch.close()
    expected = inputs["read_only_cache"]["split_k"]
    for ep in cache["split_k"]["endpoints"].values():
        np.testing.assert_array_equal(read(worker, ep, "u1", expected.shape), expected)


@pytest.mark.parametrize("case", ["fixed_batch", "candidate_capacity"])
def test_cache_and_explicit_candidate_ranges(direct_cache, case):
    worker, inputs, publish = direct_cache
    offset = 6 << 20
    request = dict(samples.make_inputs(case), candidate_offset=offset)
    scan = program.prepare(worker, request, mode=RetrievalMode.C1)
    try:
        memory = worker.device_memory()
        root = memory.get_base_addr(coreid=0)
        for edge in (offset, offset + 8195):
            tensor = (root + edge).tensor((1,), DataType.UINT8)
            with pytest.raises(ValueError, match="overlap"):
                memory.bind_input(tensor, shape=(1,), dtype=DataType.UINT8)
        with patch.object(worker, "copy_to", side_effect=AssertionError("candidate overlap reached upload")):
            with pytest.raises(ValueError, match="overlap"):
                publish(16 << 20, split_k=offset + 8192)
        publish(24 << 20, split_k=offset + 8196)
    finally:
        scan.batch.close()

    cache = publish(16 << 20, split_k=offset)
    with patch.object(worker, "copy_to", side_effect=AssertionError("overlapping scan reached upload")):
        with pytest.raises(ValueError, match="overlap"):
            program.prepare(worker, request, mode=RetrievalMode.C1)
    expected = inputs["read_only_cache"]["split_k"]
    for ep in cache["split_k"]["endpoints"].values():
        np.testing.assert_array_equal(read(worker, ep, "u1", expected.shape), expected)
    program.prepare(worker, dict(inputs, index_cache=cache), mode=RetrievalMode.C1).batch.close()


def test_cache_staging_failure_preserves_original(direct_cache):
    worker, inputs, publish = direct_cache
    original = publish(16 << 20)
    with patch.object(worker, "create_buffer", side_effect=MemoryError("staging")):
        with pytest.raises(MemoryError, match="staging"):
            publish(16 << 20)
    program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1).batch.close()


def test_main_cache_respects_attention_pool(direct_cache):
    worker, inputs, _ = direct_cache
    request = dict(inputs, **make_sample("c1"), cand_pool=[[0]] * 8)
    pool = request["pool"]

    def publish(offset):
        return program.bind_main_cache(
            worker,
            pool ^ np.uint8(1),
            request["table"],
            owners=range(8),
            offset=offset,
            page_offset=16 << 20,
            device_ids=scan.device_ids,
        )

    scan, binding = program.prepare_reindex(worker, request)
    try:
        with patch.object(worker, "copy_to", side_effect=AssertionError("retained pool write reached upload")):
            with pytest.raises(ValueError, match="overlap"):
                publish(pool.nbytes - 320)
        publish(pool.nbytes)
        raw = bytearray(pool.nbytes)
        worker.copy_from(raw, binding["source"].address)
        assert raw == pool.tobytes()
    finally:
        scan.batch.close()
    publish(0)


def test_cache_respects_borrowed_root(direct_cache):
    worker, _, publish = direct_cache
    memory = worker.device_memory()
    address = memory.get_base_addr(coreid=0) + (16 << 20) + 4
    memory.bind_input(address.tensor((64,), DataType.UINT8), shape=(64,), dtype=DataType.UINT8)
    with patch.object(worker, "copy_to", side_effect=AssertionError("borrowed input reached upload")):
        with pytest.raises(ValueError, match="overlap"):
            publish(16 << 20)
    publish(24 << 20)


def test_main_cache_pending_upload_excludes_attention(direct_cache, st_device_ids):
    worker, inputs, _ = direct_cache
    request = dict(inputs, **make_sample("c1"), cand_pool=[[0]] * 8)
    upload = worker.copy_to
    attempted = False

    def copy(dst, src):
        nonlocal attempted
        if not attempted:
            attempted = True
            with pytest.raises(ValueError, match="overlaps pending publication"):
                program.prepare_reindex(worker, request)
        upload(dst, src)

    with patch.object(worker, "copy_to", copy):
        program.bind_main_cache(
            worker,
            request["pool"],
            request["table"],
            owners=range(8),
            offset=0,
            page_offset=16 << 20,
            device_ids=st_device_ids,
        )
    assert attempted
    scan, _ = program.prepare_reindex(worker, request)
    scan.batch.close()


def test_k_writer_checks_all_scan_replicas_before_upload(direct_cache):
    worker, inputs, publish = direct_cache
    base = 16 << 20
    original = publish(base)
    scan = program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)
    names = ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
    offsets = {name: (32 + i) << 20 for i, name in enumerate(names)}
    offsets["combined_pages"] = base + 4

    def replace():
        return key.bind_index_cache(
            worker,
            *inputs["history"][:2],
            owners=range(8),
            offsets=offsets,
            initial=inputs["read_only_cache"],
            device_ids=scan.device_ids,
        )

    try:
        data = bytearray(16)
        ep = original["split_k"]["endpoints"][0]
        worker.copy_from(data, ep.address)
        with patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached first copy")):
            with pytest.raises(ValueError, match="active readers"):
                replace()
        after = bytearray(16)
        worker.copy_from(after, ep.address)
        assert after == data
    finally:
        scan.batch.close()
    replace()
    with pytest.raises(ValueError, match="generation"):
        program.prepare(worker, dict(inputs, index_cache=original), mode=RetrievalMode.C1)


def test_k_writer_respects_attention_pool(direct_cache):
    worker, inputs, _ = direct_cache
    request = dict(inputs, **make_sample("c1"), cand_pool=[[0]] * 8)
    scan, _ = program.prepare_reindex(worker, request)
    try:
        with patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached first copy")):
            with pytest.raises(ValueError, match="overlap"):
                key.bind_main_cache(
                    worker,
                    request["pool"],
                    request["table"],
                    owners=range(8),
                    offset=0,
                    page_offset=32 << 20,
                    device_ids=scan.device_ids,
                )
    finally:
        scan.batch.close()


def test_failed_scan_publication_releases_new_ranges(direct_cache):
    worker, _, publish = direct_cache
    initial = worker._fixed_input_ranges.copy()
    with patch.object(worker, "create_buffer", side_effect=MemoryError("staging")):
        with pytest.raises(MemoryError, match="staging"):
            publish(6 << 20)
    assert worker._fixed_input_ranges == initial


def test_same_range_independent_binding_survives_scan(direct_cache):
    worker, _, publish = direct_cache
    original = publish(16 << 20)
    ep = original["split_k"]["endpoints"][0]
    worker.device_memory().bind_input(ep.tensor(), shape=(ep.nbytes,), dtype=DataType.UINT8)
    with patch.object(worker, "copy_to", side_effect=AssertionError("borrowed root reached upload")):
        with pytest.raises(ValueError, match="borrowed SRAM"):
            publish(16 << 20)
    del original
    assert (ep.address.identity, ep.tensor().byte_offset, ep.nbytes) in worker._fixed_input_ranges


def test_k_staging_failure_keeps_prior_cache(direct_cache, st_device_ids):
    worker, inputs, publish = direct_cache
    base = 16 << 20
    cache = publish(base)
    with patch.object(worker, "create_buffer", side_effect=MemoryError("staging")):
        with pytest.raises(MemoryError, match="staging"):
            key.bind_main_cache(
                worker,
                np.zeros((128, 320), "u1"),
                [0],
                owners=(0,),
                offset=0,
                page_offset=base,
                device_ids=st_device_ids,
            )
    program.prepare(worker, dict(inputs, index_cache=cache), mode=RetrievalMode.C1).batch.close()


@pytest.mark.parametrize("binding", ["input", "allocation"])
def test_k_rejects_reserved_page_before_gm_upload(direct_cache, binding, st_device_ids):
    worker, _, _ = direct_cache
    memory = worker.device_memory()
    window = memory.get_base_addr(coreid=0)
    if binding == "input":
        memory.bind_input(window.tensor((16,), DataType.UINT8), shape=(16,), dtype=DataType.UINT8)
        offset = 4
    else:
        blocks = memory.alloc_local((0,), shape=(16,), dtype=DataType.UINT8)
        offset = blocks[0].base - window.base + 4
    try:
        with patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached GM upload")):
            with pytest.raises(ValueError, match="overlaps"):
                key.bind_main_cache(
                    worker,
                    np.zeros((128, 320), "u1"),
                    [0],
                    owners=(0,),
                    offset=0,
                    page_offset=offset,
                    device_ids=st_device_ids,
                )
    finally:
        if binding == "allocation":
            memory.free_local(blocks)


def test_k_holds_destination_through_last_copy(direct_cache, st_device_ids):
    worker, _, publish = direct_cache
    prior = publish(0)
    memory = worker.device_memory()
    window = memory.get_base_addr(coreid=0)
    original = worker.copy_to
    observations = []

    def guarded_copy(address, source):
        if address.base == window.base:
            blocks = memory.alloc_local((0,), shape=(128,), dtype=DataType.UINT8)
            try:
                observations.append(blocks[0].base - window.base)
                assert observations[-1] >= 4
            finally:
                memory.free_local(blocks)
        return original(address, source)

    with patch.object(worker, "copy_to", side_effect=guarded_copy):
        key.bind_main_cache(
            worker, np.zeros((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=0, device_ids=st_device_ids
        )
    assert observations and not prior["split_k"]["image"].live


def test_scan_retains_main_until_close_and_rejects_replaced_pool(direct_cache, st_device_ids):
    worker, inputs, _ = direct_cache
    data = inputs["read_only_cache"]["pool"]
    main = program.bind_main_cache(
        worker, data, inputs["table"], owners=(0,), offset=0, page_offset=16 << 20, device_ids=st_device_ids
    )
    request = dict(inputs, main_cache=main)
    scan = program.prepare(worker, request, mode=RetrievalMode.C1)
    home = main["pool"]["addresses"][0]
    try:
        with patch.object(worker, "copy_to", side_effect=AssertionError("active pool overwritten")):
            with pytest.raises(ValueError, match="reader"):
                key.upload(worker, home + (data.nbytes - 1), b"xx")
        request.pop("main_cache")
        with pytest.raises(ValueError, match="generation changed"):
            program.launch(worker, None, scan, CallConfig())
    finally:
        scan.batch.close()
    key.upload(worker, home, b"x")
    with pytest.raises(ValueError, match="generation"):
        program.prepare(worker, dict(inputs, main_cache=main), mode=RetrievalMode.C1)


def test_reindex_rechecks_published_pool_before_submission(direct_cache):
    worker, inputs, _ = direct_cache
    request = dict(inputs, **make_sample("c1"), cand_pool=[[0]] * 8)
    scan, fa = program.prepare_reindex(worker, request)
    try:
        fa.validate()
        with (
            patch.object(scan, "task_args", fa["tasks"]),
            patch.object(scan.batch, "launch", side_effect=AssertionError),
        ):
            with pytest.raises(ValueError, match="arguments"):
                program.launch_reindex(worker, None, scan, fa, CallConfig())
        source = fa.pop("source")
        with pytest.raises(ValueError, match="generation"):
            program.launch_reindex(worker, None, scan, fa, CallConfig())
        fa["source"] = source
        source.published = False
        with pytest.raises(ValueError, match="generation"):
            program.launch_reindex(worker, None, scan, fa, CallConfig())
    finally:
        scan.batch.close()
    key.upload(worker, source.address, b"x")


def test_private_scan_replicas_survive_replay(direct_cache, tmp_path):
    worker, inputs, _ = direct_cache
    scan = program.prepare(worker, inputs, mode=RetrievalMode.C1)
    k = scan.outputs["split_k"]["endpoints"][0]
    scale = scan.outputs["split_s"]["endpoints"][7]
    root = worker.device_memory().get_base_addr(coreid=k.core)
    page = root + (k.address.base - root.base)
    handle = None
    try:
        for _ in range(2):
            with patch.object(worker, "copy_to", side_effect=AssertionError("partial publication")):
                for ep in (k, scale):
                    with pytest.raises(ValueError, match="overlap"):
                        key.upload(worker, ep.address + (ep.nbytes - 1), b"x")
                with pytest.raises(ValueError, match="overlap"):
                    key.bind_main_cache(
                        worker,
                        np.zeros((128, 320), "u1"),
                        [0],
                        owners=(0,),
                        owner_placement={0: (0, k.core)},
                        offset=0,
                        page_offset={0: k.address},
                        device_ids=scan.device_ids,
                    )
            if handle is None:
                handle = worker.register(program.build_program(scan, tmp_path / "build"))
            scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
            check_retrieval(worker, scan, golden, inputs)
    finally:
        scan.batch.close()
        if handle is not None:
            worker.unregister(handle)
    key.upload(worker, page, b"x")
