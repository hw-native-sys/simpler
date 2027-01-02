# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Protect borrowed C2 cache bytes even when the next writer is an independent operator."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs
from simpler.worker import RunHandle, RunReclamationUnconfirmed
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program as writeback
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor import inputs as c1_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.c2_compressor import inputs as c2_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_k import inputs as k_inputs
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program as c2
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program as c1
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex import program as reindex
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse import program as reuse
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program as backbone
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program as c1_compressor
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2_compressor
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program as attention


@pytest.mark.parametrize("path", ["retrieval", "key", "writeback"])
def test_borrowed_pool_rejects_operator_before_publication(path):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        pool = np.zeros((128, 320), dtype=np.uint8)
        offset = 1 << 20
        home = worker.device_memory().get_base_addr(memory="global") + offset
        end = home.base + pool.nbytes
        worker._c2_resident = SimpleNamespace(spans=((end - 1, end + 31),))
        try:
            with (
                patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached upload")),
                patch.object(writeback, "SramBinding", side_effect=AssertionError("overlap reached preparation")),
                pytest.raises(ValueError, match="retained C2 storage"),
            ):
                if path == "retrieval":
                    retrieval.bind_main_cache(worker, pool, [0], owners=(0,), offset=offset, page_offset=0)
                elif path == "key":
                    key.upload(worker, home, pool.tobytes())
                else:
                    writeback.prepare(
                        worker,
                        {"pool": pool},
                        None,
                        device_ids=(0,),
                        rows=8,
                        scope=range(120),
                        replicas=range(8),
                        k_members=range(8),
                        k_owner=0,
                    )
        finally:
            worker._c2_resident = None
        key.upload(worker, home, pool.tobytes())


def test_k_rechecks_retained_rows_on_existing_cache():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        cache = key.bind_main_cache(worker, np.zeros((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=1 << 20)
        home = cache["pool"]["addresses"][0].base
        rows = key.main_updates(worker, cache, (0,), 0, 1)
        worker._c2_resident = SimpleNamespace(spans=((home + 319, home + 320),))
        try:
            with pytest.raises(ValueError, match="retained C2 storage"):
                key.main_updates(worker, cache, (0,), 0, 1)
            with pytest.raises(ValueError, match="retained C2 storage"):
                cache["pool"]["generation"].begin(worker, 0, rows)
            assert key.main_updates(worker, cache, (0,), 1, 1)
        finally:
            worker._c2_resident = None
        assert key.main_updates(worker, cache, (0,), 0, 1) == rows


@pytest.fixture
def device():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        yield worker


def _index(worker, module, value, *, base=1):
    names = ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
    offsets = {name: (base + i) << 20 for i, name in enumerate(names)}
    combined = np.zeros((16, 544), "u1")
    combined[:, :512] = value
    initial = dict(split_k=np.full((128, 64), value, "u1"), split_s=np.zeros((128, 4), "u1"), combined_k=combined)
    return module.bind_index_cache(worker, [0], [0], owners=tuple(range(8)), offsets=offsets, initial=initial)


def _read(worker, address):
    result = bytearray(1)
    worker.copy_from(result, address)
    return result[0]


def _pin(worker, address, size=1):
    worker.device_memory().bind_input(address.tensor((size,), DataType.UINT8), shape=(size,), dtype=DataType.UINT8)


@pytest.mark.parametrize("writer", [key, retrieval])
def test_index_generation_follows_storage_through_last_reader(device, writer):
    original = _index(device, key, 11)
    home = original["split_k"]["addresses"][0]
    generation = key.index_generation(device, original)
    with ExitStack() as first, ExitStack() as last:
        generation.retain(device, first)
        generation.retain(device, last)
        first.close()
        with patch.object(device, "copy_to", side_effect=AssertionError("reader overwritten")):
            with pytest.raises(ValueError, match="reader"):
                _index(device, writer, 22)
        assert _read(device, home) == 11
    _index(device, writer, 22)
    assert _read(device, home) == 22
    with pytest.raises(ValueError, match="generation"):
        key.index_generation(device, original)


@pytest.mark.parametrize("writer", [key, retrieval])
def test_partial_copy_invalidates_only_touched_generation(device, writer):
    original = _index(device, key, 11)
    unrelated = _index(device, key, 17, base=10)
    with patch.object(device, "create_buffer", side_effect=MemoryError), pytest.raises(MemoryError):
        _index(device, writer, 22)
    key.index_generation(device, original)
    copy = device.copy_to

    def fail(dst, src):
        copy(dst, src)
        raise OSError("partial")

    with patch.object(device, "copy_to", fail), pytest.raises(OSError, match="partial"):
        _index(device, writer, 22)
    assert _read(device, original["split_k"]["addresses"][0]) == 22
    with pytest.raises(ValueError, match="generation"):
        key.index_generation(device, original)
    key.index_generation(device, unrelated)
    _index(device, writer, 33)


@pytest.mark.parametrize("writer", [key, retrieval])
@pytest.mark.parametrize(("offset", "extent"), [(0, 1), (40959, 1), (-3, 5), (40956, 9)])
def test_bound_global_input_stops_every_copy(device, writer, offset, extent):
    base = 1 << 20
    gm = device.device_memory().get_base_addr(memory="global")
    _pin(device, gm + (base + offset), extent)
    pool = np.ones((128, 320), "u1")
    with patch.object(device, "copy_to", side_effect=AssertionError("borrowed GM overwritten")):
        with pytest.raises(ValueError, match="overlap"):
            writer.bind_main_cache(device, pool, [0], owners=(0,), offset=base, page_offset=0)
    writer.bind_main_cache(device, pool, [0], owners=(0,), offset=base + offset + extent, page_offset=0)


@pytest.mark.parametrize("flag", ["_dsv41_pending", "_dsv41_lost_registration"])
def test_blocked_scan_preserves_original(device, flag):
    original = _index(device, retrieval, 11)
    with patch.object(device, flag, object(), create=True), patch.object(device, "copy_to", side_effect=AssertionError):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="teardown"):
                _index(device, retrieval, 22)
    assert original["split_k"]["image"].live
    assert _read(device, original["split_k"]["endpoints"][0].address) == 11


def test_c1_ready_pool_protected_until_close(device):
    gm = device.device_memory().get_base_addr(memory="global")
    data = np.full((256, 320), 17, "u1")
    with SramBinding(device) as batch:
        c1.upload_pool(batch, gm, data)
    try:
        with pytest.raises(ValueError, match="overlap"):
            c2.upload(device, gm + (data.nbytes - 1), b"xx")
        assert _read(device, gm + (data.nbytes - 1)) == 17
        key.upload(device, gm + data.nbytes, b"x")
    finally:
        batch.close()
    key.upload(device, gm, b"x")


@pytest.mark.parametrize("writer", [key, retrieval])
def test_publication_excludes_late_bindings_through_last_copy(device, writer):
    memory = device.device_memory()
    gm = memory.get_base_addr(memory="global")
    page = memory.get_base_addr(coreid=0)
    pool = np.full((128, 320), 29, "u1")
    key.upload(device, gm, bytes([17]))
    copy = device.copy_to
    seen = []

    def during_copy(dst, src):
        seen.append(_read(device, gm))
        for target in (gm + (pool.nbytes - 1), page + 3):
            with pytest.raises(ValueError, match="overlap"):
                executor.submit(_pin, device, target).result(timeout=5)
        _pin(device, gm + pool.nbytes)
        _pin(device, page + 4)
        copy(dst, src)

    with ThreadPoolExecutor(max_workers=1) as executor, patch.object(device, "copy_to", during_copy):
        image = writer.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)
    assert seen == [17, 29]
    _pin(device, gm)
    image["pool"]["generation"].close()
    with pytest.raises(ValueError, match="overlap"):
        key.upload(device, gm, b"!")
    assert _read(device, gm) == 29


def test_deferred_page_keeps_allocator_out_until_close(device):
    memory = device.device_memory()
    root = memory.get_base_addr(coreid=0)
    pool = np.ones((128, 320), "u1")

    def allocation_offset():
        blocks = memory.alloc_local([0], shape=(1,), dtype=DataType.UINT8)
        try:
            return blocks[0].base - root.base
        finally:
            memory.free_local(blocks)

    with SramBinding(device) as batch:
        cache = key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0, batch=batch)
        assert allocation_offset() == 128
    try:
        assert allocation_offset() == 128
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, root + 3)
        assert key.main_updates(device, cache, (0,), 0, 1, batch=batch)
    finally:
        batch.close()
    assert allocation_offset() == 0


def test_failed_batch_initialization_releases_root_page(device):
    pool = np.ones((128, 320), "u1")
    with patch.object(device, "copy_to", side_effect=OSError("page write")):
        with pytest.raises(OSError, match="page write"), SramBinding(device) as batch:
            key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0, batch=batch)
    assert not device._fixed_write_leases
    key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)


def test_upload_allows_only_reserved_bytes_while_active(device):
    address = device.device_memory().get_base_addr(memory="global")
    with patch.object(device, "copy_to", side_effect=AssertionError("unreserved copy")):
        with key.cache_uploads(device, (key.region("first", address, 1),)) as copy:
            with pytest.raises(ValueError, match="outside reserved"):
                copy(address + 1, b"x")
        with pytest.raises(ValueError, match="outside reserved"):
            copy(address, b"x")


@pytest.fixture
def pools(device):
    gm = device.device_memory().get_base_addr(memory="global")
    data = {n: np.full((256, 320), n, "u1") for n in (2, 8, 14, 20)}
    return SimpleNamespace(
        worker=device,
        caches={
            n: SimpleNamespace(address=gm + i * p.nbytes, nbytes=p.nbytes) for i, (n, p) in enumerate(data.items())
        },
        pool_data=data,
    )


@pytest.mark.parametrize("late", [False, True])
def test_backbone_last_pool_conflict_is_atomic(device, pools, late):
    last = pools.caches[20]
    end = last.address + (last.nbytes - 1)
    with patch.object(device, "copy_to", side_effect=AssertionError("partial publication")):
        if not late:
            _pin(device, end)
            with pytest.raises(ValueError, match="overlap"), SramBinding(device) as batch:
                key.CacheGeneration(device, backbone._pool_regions(pools)).reserve(batch)
        else:
            with SramBinding(device) as batch:
                pools.pool_generation = key.CacheGeneration(device, backbone._pool_regions(pools)).reserve(batch)
                with pytest.raises(ValueError, match="overlap"):
                    _pin(device, end)
            batch.close()
            _pin(device, end)
    assert len(pools.pool_data) == 4


@pytest.mark.parametrize("change", ["swap", "remove", "clear", "size", "backing"])
def test_backbone_rechecks_entire_plan_before_upload(device, pools, change):
    with SramBinding(device) as batch:
        pools.pool_generation = key.CacheGeneration(device, backbone._pool_regions(pools)).reserve(batch)
    try:
        if change == "swap":
            pools.caches[2], pools.caches[20] = pools.caches[20], pools.caches[2]
        elif change == "remove":
            del pools.caches[20]
        elif change == "clear":
            pools.caches.clear()
        elif change == "size":
            pools.pool_data[20] = pools.pool_data[20][:-1]
        else:
            pools.caches[20].address = SimpleNamespace(base=pools.caches[20].address.base, nbytes=1)
        with patch.object(device, "copy_to", side_effect=AssertionError("partial publication")):
            with pytest.raises(ValueError):
                backbone._publish_pools(pools)
        assert len(pools.pool_data) == 4
    finally:
        batch.close()


def test_backbone_owns_each_pool_through_batch_retirement(device, pools):
    with SramBinding(device) as batch:
        pools.pool_generation = key.CacheGeneration(device, backbone._pool_regions(pools)).reserve(batch)
    try:
        backbone._publish_pools(pools)
        assert not pools.pool_data
        for n, ep in pools.caches.items():
            last = ep.address + (ep.nbytes - 1)
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, last, b"!")
            assert _read(device, last) == n
        key.upload(device, last + 1, b"!")
    finally:
        batch.close()
    for ep in pools.caches.values():
        key.upload(device, ep.address, b"!")


@pytest.mark.parametrize("writer", [key, retrieval])
def test_main_table_cannot_outlive_its_pool(device, writer):
    pool = np.ones((128, 320), "u1")
    old = key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)
    writer.bind_main_cache(device, pool + 1, [0], owners=(0,), offset=0, page_offset=64)
    with pytest.raises(ValueError, match="generation"):
        key.main_updates(device, old, (0,), 0, 1)


@pytest.mark.parametrize(
    ("number", "layer", "case"),
    [
        (24, reindex, "l24_c1_reindex_standalone"),
        (25, reuse, "l25_c1_reuse_standalone"),
    ],
)
def test_layer_owns_gm_after_prepare(device, number, layer, case, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = context.make_inputs(number, case)
    home = device.device_memory().get_base_addr(memory="global")
    binding = layer.prepare(device, inputs, built=None, global_offset=0)
    end = home + (inputs.incoming["pool"].nbytes - 1)
    name = "FA.pages.C1" if number == 24 else "FA.pages.CPU"
    page = next(iter(binding.stages["fa"]["endpoints"][name].values()))
    root = device.device_memory().get_base_addr(coreid=page.core)
    alias = root + (page.address.base - root.base)
    try:
        with patch.object(device, "copy_to", side_effect=AssertionError("GM reader overwritten")):
            for address in (page.address, alias + (page.nbytes - 1)):
                with pytest.raises(ValueError, match="overlap"):
                    key.upload(device, address, b"x")
            with pytest.raises(ValueError, match="overlap"):
                key.bind_main_cache(
                    device,
                    np.zeros((128, 320), "u1"),
                    [0],
                    owners=(0,),
                    owner_placement={0: (0, page.core)},
                    offset=1 << 20,
                    page_offset={0: page.address},
                )
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, end, b"xx")
        assert _read(device, end) == inputs.incoming["pool"].flat[-1]
    finally:
        binding.close()
    key.upload(device, alias, b"x")
    key.upload(device, end, b"x")
    assert _read(device, end) == 120


def test_reentrant_writer_and_reader_during_staging(device):
    old = _index(device, key, 11)
    generation = key.index_generation(device, old)
    home = old["split_k"]["addresses"][0]

    def stage(size):
        with pytest.raises(ValueError, match="pending"):
            key.upload(device, home, b"x")
        with ExitStack() as stack, pytest.raises(ValueError, match="pending"):
            generation.retain(device, stack)
        raise MemoryError("before DMA")

    with patch.object(device, "create_buffer", stage), pytest.raises(MemoryError, match="before DMA"):
        _index(device, retrieval, 22)
    assert key.index_generation(device, old) is generation
    assert _read(device, home) == 11


def test_main_and_pages_publish_together_on_copy_failure(device):
    pool = np.full((128, 320), 17, "u1")
    initial = retrieval.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)
    copy = device.copy_to
    calls = []

    def partial(dst, src):
        calls.append(dst.base)
        if len(calls) == 2:
            raise OSError("page copy")
        copy(dst, src)

    with patch.object(device, "copy_to", partial), pytest.raises(OSError, match="page copy"):
        retrieval.bind_main_cache(device, pool + 1, [0], owners=(0,), offset=0, page_offset=64)
    assert not initial["pages"]["image"].live
    assert not device._fixed_write_leases
    assert not device._fixed_input_ranges
    assert _read(device, initial["pool"]["addresses"][0]) == 18
    retrieval.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)


@pytest.mark.parametrize("owners", [(), (0, 0)])
@pytest.mark.parametrize("writer", [key, retrieval])
def test_main_requires_distinct_owners_before_copy(device, owners, writer):
    pool = np.full((128, 320), 17, "u1")
    initial = key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0)
    with patch.object(device, "copy_to", side_effect=AssertionError("invalid publication")):
        with pytest.raises(ValueError, match="owner"):
            writer.bind_main_cache(device, pool + 1, [0], owners=owners, offset=0, page_offset=0)
    assert key.main_updates(device, initial, (0,), 0, 1)
    assert _read(device, initial["pool"]["addresses"][0]) == 17


@pytest.mark.parametrize("refused", [True, False])
def test_k_releases_only_confirmed_submission_refusals(device, refused):
    original = _index(device, key, 11)
    image = key.index_generation(device, original)
    ep = original["split_k"]["endpoints"][0]
    batch = SimpleNamespace(worker=device, _state="ready")
    binding = Mock(
        spec=key.Binding,
        worker=device,
        batch=batch,
        generation=image,
        revision=0,
        writeback=SimpleNamespace(targets=(ep,)),
        validate=lambda: None,
        _run=None,
        _revision=None,
    )
    failure = RunPreparationRefused if refused else RuntimeError

    def launch(binding, config, *, before_submit):
        before_submit()
        batch._state = "closed" if refused else "quarantined"
        raise failure("native rejection")

    with pytest.raises(failure, match="native rejection"):
        key.Binding.launch(binding, SimpleNamespace(launch=launch))
    if refused:
        assert image.closed and not image.pending
        key.upload(device, ep.address, b"x")
    else:
        assert image.pending
        with pytest.raises(RuntimeError, match="teardown"):
            key.upload(device, ep.address, b"x")


def test_writeback_reserves_both_root_images(device):
    inputs = dict(
        pool=np.zeros((128, 320), "u1"),
        main=[0],
        split=[0],
        combined=[0],
        keys=np.zeros((1, 64), "u1"),
        scales=np.zeros((1, 4), "u1"),
    )
    sites = {n: (0, n) for n in range(8)}
    gm = device.device_memory().get_base_addr(memory="global")
    last = gm + (inputs["pool"].nbytes - 1)
    stage = device.create_buffer

    def staging(size):
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, last)
        return stage(size)

    with patch.object(device, "create_buffer", staging), SramBinding(device) as batch:
        cache = writeback.Cache(batch, inputs, (0,), sites, sites, main_writer=True, pool_offset=0)
        assert cache.main_plan is not None and cache.index_plan is not None
        targets = (cache.main_plan.copies[0][0], cache.index_plan.copies[0][0])
        cache.declare(None, ())
        for address in (gm, *targets):
            with pytest.raises(ValueError, match="overlap"):
                _pin(device, address)
    try:
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, last)
        cache.publish_static()
        _pin(device, last)
        for address in targets:
            with pytest.raises(ValueError, match="overlap"):
                _pin(device, address)
    finally:
        batch.close()
    for address in targets:
        _pin(device, address)


def test_device_update_excludes_new_bindings_until_completion(device):
    pool = np.full((128, 320), 17, "u1")
    with SramBinding(device) as batch:
        cache = key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=0, batch=batch)
    gm = cache["pool"]["addresses"][0]
    page = cache["pages"]["addresses"][0]
    image = cache["pool"]["generation"]
    try:
        key.upload(device, gm, pool.tobytes(), owner=image)
        rows = key.main_updates(device, cache, (0,), 0, 1, batch=batch)
        image.begin(device, 0, rows)
        try:
            for address in (gm, gm + 319, page):
                with pytest.raises(ValueError, match="overlap"):
                    _pin(device, address)
            _pin(device, gm + 320)
        finally:
            image.complete(device, revision=0)
        _pin(device, gm)
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, page)
    finally:
        batch.close()
    _pin(device, page)


@pytest.mark.parametrize("change", ["overwrite", "replace", "selection", "window", "republish"])
def test_paged_attention_guards_page_table(device, change):
    inputs = dict(
        pool=np.zeros((256, 320), "u1"),
        table=np.array([1, 0], "<u4"),
        window=np.zeros((128, 544), "u1"),
        visible=np.zeros((8, 128), "<i4"),
        q=np.zeros((8, 64, 512), "<u2"),
        sink=np.zeros(64, "<f4"),
        ids=[np.array([130], "<i4")] * 8,
    )
    binding = attention.prepare(device, inputs)
    alias = None
    try:
        binding.validate()
        pages = binding["endpoints"][0, 0, 1]["pages"]
        if change in ("selection", "window"):
            ep = binding["endpoints"][0, 0, int(change == "selection")][change]
            root = device.device_memory().get_base_addr(coreid=ep.core)
            alias = root + (ep.address.base - root.base)
            before = _read(device, ep.address)
            with (
                patch.object(device, "copy_to", side_effect=AssertionError("partial attention overwrite")),
                pytest.raises(ValueError, match="overlap"),
            ):
                key.bind_main_cache(
                    device,
                    np.zeros((128, 320), "u1"),
                    [0],
                    owners=(0,),
                    owner_placement={0: (0, ep.core)},
                    offset=1 << 20,
                    page_offset={0: ep.address},
                )
            assert _read(device, ep.address) == before
            binding.validate()
        elif change == "republish":
            source = binding["source"]
            assert source.published
            with (
                patch.object(device, "copy_to", side_effect=AssertionError("duplicate GM upload")),
                pytest.raises(ValueError, match="owner"),
            ):
                key.upload(device, source.address, bytes([1]) * inputs["pool"].nbytes, owner=source.generation)
            assert _read(device, source.address) == 0
            binding.validate()
        elif change == "overwrite":
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, pages.address + (pages.nbytes - 1), b"x")
        else:
            args = binding["tasks"]
            other = binding["endpoints"][1, 0, 1]["pages"]
            replaced = TaskArgs()
            for i in range(args.tensor_count()):
                tensor = args.tensor(i)
                replaced.add_tensor(other.tensor() if tensor == pages.tensor() else tensor, args.tag(i))
            for i in range(args.scalar_count()):
                replaced.add_scalar(args.scalar(i))
            binding["tasks"] = replaced
            with pytest.raises(ValueError, match="arguments"):
                binding.validate()
    finally:
        binding["batch"].close()
    if alias is not None:
        key.upload(device, alias, b"x")


@pytest.mark.parametrize("late", [False, True])
def test_backbone_guards_device_rows(device, pools, tmp_path, late):
    end = pools.caches[20].address + (136 * 320 - 1)
    run = SimpleNamespace(finalized=True)

    def prepare(batch, model, samples, boundary):
        model.caches = pools.caches
        model.pool_data = pools.pool_data
        model.pool_generation = key.CacheGeneration(device, backbone._pool_regions(model)).reserve(batch)
        model.pool_updates = key.compressor_rows(
            pools.caches[20].address, 256, [1, 0], dict(index_ratio=1, index_start=0)
        )

    def publish(model):
        original(model)
        if late:
            _pin(device, end)

    def launch(*args):
        assert not late, "submitted with a competing GM binding"
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, end)
        _pin(device, end + 1)
        return run

    original = backbone._publish_pools
    with (
        patch.object(backbone, "_prepare", prepare),
        patch.object(backbone, "_publish_pools", publish),
        patch.object(backbone, "build"),
        patch.object(device, "register", return_value=1),
        patch.object(device, "unregister"),
        patch.object(SramBinding, "launch", side_effect=launch) as submit,
        patch.object(SramBinding, "wait"),
    ):
        context = backbone.deploy(device, (), device_ids=(0,), build_dir=tmp_path)
        if late:
            with pytest.raises(ValueError, match="overlap"), context:
                pytest.fail("submitted with a competing GM binding")
            submit.assert_not_called()
        else:
            with context:
                _pin(device, end)
            submit.assert_called_once()


@pytest.mark.parametrize("failure", ["submit", "wait"])
def test_unconfirmed_sram_blocks_direct_cache_publication(device, failure):
    with SramBinding(device) as batch:
        pass
    run = Mock(finalized=False)

    def submit(root, args, config, *, before_l2_launch):
        before_l2_launch(set(), {})
        if failure == "submit":
            raise RuntimeError("lost acknowledgement")
        return run

    with patch.object(device, "_submit_locked", side_effect=submit):
        if failure == "submit":
            with pytest.raises(RuntimeError, match="lost acknowledgement"):
                batch.launch(Mock())
        else:
            run.wait.side_effect = RunReclamationUnconfirmed(RuntimeError("unconfirmed"))
            with pytest.raises(RunReclamationUnconfirmed):
                batch.wait(batch.launch(Mock()))
    with patch.object(device, "copy_to", side_effect=AssertionError("quarantined writer")):
        for module in (retrieval, key):
            with pytest.raises(RuntimeError, match="unconfirmed"):
                _index(device, module, 12)


def test_scan_output_lease(device):
    memory = device.device_memory()
    root = memory.get_base_addr(coreid=0)
    stage = device.create_buffer

    def check_output():
        for edge in (128, 128 + 8195):
            with pytest.raises(ValueError, match="overlap"):
                _pin(device, root + edge)
        _pin(device, root + 128 + 8196)

    def staging(size):
        check_output()
        return stage(size)

    with patch.object(device, "create_buffer", staging), SramBinding(device) as batch:
        key.reserve_fixed_output(batch, root, 128, 8196)
        batch.input(root.tensor((1,), DataType.UINT8), child=0, core=0, address=root, data=0)
    try:
        check_output()
        _pin(device, root)
        blocks = memory.alloc_local([0], shape=(256,), dtype=DataType.UINT8)
        try:
            assert blocks[0].base >= root.base + 128 + 8196
        finally:
            memory.free_local(blocks)
    finally:
        batch.close()
    _pin(device, root + 128)
    _pin(device, root + 128 + 8195)


def test_index_page_roles_cannot_be_swapped(device):
    names = ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")
    cache = key.bind_index_cache(
        device,
        [1, 0],
        [0, 1],
        owners=tuple(range(8)),
        offsets={name: (i + 1) << 20 for i, name in enumerate(names)},
        initial=dict(
            split_k=np.zeros((256, 64), "u1"),
            split_s=np.zeros((256, 4), "u1"),
            combined_k=np.zeros((32, 544), "u1"),
        ),
    )
    key.index_generation(device, cache)
    for suffix in ("pages", "table"):
        left, right = "split_" + suffix, "combined_" + suffix
        cache[left], cache[right] = cache[right], cache[left]
    with pytest.raises(ValueError, match="generation"):
        key.index_generation(device, cache)


def test_deferred_copy_cannot_replace_live_suballocation(device):
    memory = device.device_memory()
    blocks = memory.alloc_local([0], shape=(8,), dtype=DataType.UINT8)
    pool = np.zeros((256, 320), "u1")
    options = dict(owners=(0,), page_offset={0: blocks[0]})
    try:
        old = key.bind_main_cache(device, pool, [0, 1], offset=0, **options)
        with (
            patch.object(device, "copy_to", wraps=device.copy_to) as copy,
            pytest.raises(ValueError, match="overlap"),
            SramBinding(device) as batch,
        ):
            key.bind_main_cache(device, pool, [1, 0], offset=1 << 20, batch=batch, **options)
        copy.assert_not_called()
        assert _read(device, blocks[0]) == 0
        assert key.main_updates(device, old, (0,), 0, 1)
        old["pool"]["generation"].close()
        with SramBinding(device) as batch:
            key.bind_main_cache(device, pool, [1, 0], offset=1 << 20, batch=batch, **options)
        batch.close()
        assert _read(device, blocks[0]) == 1
    finally:
        memory.free_local(blocks)


@pytest.mark.parametrize("failure", ["stage", "copy", None])
def test_deferred_suballocation_excludes_root_alias(device, failure):
    memory = device.device_memory()
    blocks = memory.alloc_local([0, 1], shape=(8,), dtype=DataType.UINT8)
    root = memory.get_base_addr(coreid=1)
    alias = root + (blocks[1].base - root.base)
    pool = np.zeros((256, 320), "u1")
    stage, copy = device.create_buffer, device.copy_to
    touched = []

    def staging(size):
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, alias)
        if failure == "stage":
            raise OSError("staging")
        return stage(size)

    def writing(dst, src, **kwargs):
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, alias + 7)
        _pin(device, alias + 8)
        if failure == "copy" and touched:
            raise OSError("copy")
        copy(dst, src, **kwargs)
        touched.append(dst.base)

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(device, "create_buffer", staging))
            stack.enter_context(patch.object(device, "copy_to", writing))
            if failure:
                stack.enter_context(pytest.raises(OSError, match="staging|copy"))
            with SramBinding(device) as batch:
                key.bind_main_cache(
                    device,
                    pool,
                    [1, 0],
                    owners=(0, 1),
                    owner_placement={0: (0, 0), 1: (0, 1)},
                    offset=0,
                    page_offset=dict(enumerate(blocks)),
                    batch=batch,
                )
            batch.close()
        assert len(touched) == {"stage": 0, "copy": 1, None: 2}[failure]
        assert not device._fixed_write_leases
        _pin(device, alias)
    finally:
        memory.free_local(blocks)


def test_standalone_k_workspace_excludes_cache_in_both_orders(device):
    inputs = k_inputs.make_inputs("random")
    root = device.device_memory().get_base_addr(coreid=0)
    offset = 0x20000
    rope = offset + sum(inputs[name].nbytes for name in key.POST_NAMES[:5])
    pool = np.zeros((128, 320), "u1")
    old = key.bind_main_cache(device, pool, [0], owners=(0,), offset=0, page_offset=rope)
    with patch.object(device, "copy_to", side_effect=AssertionError("partial K initialization")):
        with pytest.raises(ValueError, match="overlap"):
            key.prepare(device, inputs, workspace_offset=offset)
    assert key.main_updates(device, old, (0,), 0, 1)
    old["pool"]["generation"].close()

    binding = key.prepare(device, inputs, workspace_offset=offset)
    try:
        assert binding.fields[0, "rope"].address.base == root.base + rope
        for target in (offset, rope, rope + 767):
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, root + target, b"x")
        key.upload(device, root + (offset - 1), b"x")
        binding.validate()
    finally:
        binding.batch.close()
    key.upload(device, root + rope, b"x")


def test_dynamic_k_workspace_is_protected_between_replays(device):
    binding = key.prepare(device, k_inputs.pipeline_inputs("pipeline"), workspace_offset=None)
    wk = binding.fields[0, "wk"]
    root = device.device_memory().get_base_addr(coreid=wk.core)
    alias = root + (wk.address.base - root.base)
    original = _read(device, wk.address)
    try:
        for _ in range(2):
            with patch.object(device, "copy_to", side_effect=AssertionError("partial cache publication")):
                with pytest.raises(ValueError, match="overlap"):
                    key.bind_main_cache(
                        device,
                        np.zeros((128, 320), "u1"),
                        [0],
                        owners=(0,),
                        owner_placement={0: (0, wk.core)},
                        offset=0,
                        page_offset={0: wk.address},
                    )
                with pytest.raises(ValueError, match="overlap"):
                    key.upload(device, alias, b"x")
            assert _read(device, wk.address) == original
            with ExitStack() as readers:
                binding.image.retain(device, readers)
                binding.validate()
    finally:
        binding.batch.close()
    key.upload(device, alias, b"x")


@pytest.mark.parametrize(
    ("number", "layer", "case"),
    [(24, reindex, "l24_c1_reindex_standalone"), (25, reuse, "l25_c1_reuse_standalone")],
)
def test_layer_sram_conflict_precedes_pool_copy(device, number, layer, case, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = context.make_inputs(number, case)
    old = key.bind_main_cache(device, np.ones((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=1 << 20)
    bind = c1.bind_layer

    def conflict(batch, *args, **kwargs):
        result = bind(batch, *args, **kwargs)
        view = next(reversed(batch._init_writes))
        _pin(device, view.window + view.offset)
        return result

    with (
        patch.object(c1, "bind_layer", conflict),
        patch.object(device, "copy_to", side_effect=AssertionError("premature GM upload")),
        pytest.raises(ValueError, match="overlap"),
    ):
        layer.prepare(device, inputs, built=None, global_offset=0)
    assert key.main_updates(device, old, (0,), 0, 1)
    assert _read(device, old["pool"]["addresses"][0]) == 1


@pytest.mark.parametrize("module,samples", [(c1_compressor, c1_inputs), (c2_compressor, c2_inputs)])
def test_fixed_compressor_respects_published_page(device, module, samples, monkeypatch, tmp_path):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs("fixed_batch")
    offset = 16 << 20
    home = device.device_memory().get_base_addr(coreid=0)
    old = key.bind_main_cache(device, np.zeros((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=offset + 64)
    with patch.object(device, "copy_to", side_effect=AssertionError("partial compressor preparation")):
        with pytest.raises(ValueError, match="overlap"):
            module.prepare(device, inputs)
    assert key.main_updates(device, old, (0,), 0, 1)
    old["pool"]["generation"].close()
    frames = module._frames

    def after_placement(*args):
        placed = frames(*args)
        with pytest.raises(ValueError, match="overlap"):
            key.bind_main_cache(device, np.zeros((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=offset + 64)
        return placed

    with patch.object(module, "_frames", after_placement):
        binding = module.prepare(device, inputs)
    try:
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, home + (offset + 64))
        with pytest.raises(ValueError, match="overlap"):
            key.upload(device, home + (offset + 64), b"x")
        key.upload(device, home + (offset - 1), b"x")
    finally:
        binding.batch.close()
    key.upload(device, home + (offset + 64), b"x")


@pytest.mark.parametrize(
    "failure,lost",
    [(ValueError, False), (RunPreparationRefused, False), (RunPreparationRefused, True), (RuntimeError, False)],
)
def test_k_registration_retires_only_after_confirmed_first_launch_failure(device, failure, lost):
    binding = key.prepare(device, k_inputs.make_inputs("random"))
    registration = key.Registration(binding, 12)

    def submit(*args, before_l2_launch):
        before_l2_launch(set(), {})
        raise failure("submission failed")

    def prepare():
        if failure is ValueError:
            raise ValueError("preparation failed")

    with patch.object(device, "_submit_locked", submit), patch.object(device, "unregister") as unregister:
        if lost:
            unregister.side_effect = RuntimeError("unregister failed")
        with pytest.raises(failure, match="failed") as caught:
            registration.launch(binding, None, before_submit=prepare)
        if lost:
            assert caught.value.__cause__ is unregister.side_effect
            with pytest.raises(RuntimeError, match="registration"):
                key.require_available(device)
        if failure is RuntimeError:
            assert binding.batch._state == "quarantined"
            assert not registration.retired
            unregister.assert_not_called()
            with pytest.raises(RuntimeError, match="teardown"):
                key.require_available(device)
            return
        assert binding.batch._state == "closed"
        unregister.assert_called_once_with(12)
        assert registration.retired
        with pytest.raises(ValueError, match="matching completion"):
            registration.retire(None)
        unregister.assert_called_once()


@pytest.mark.parametrize("change", ["image", "root", "unused"])
def test_k_registration_retires_on_close_without_submission(device, change):
    binding = key.prepare(device, k_inputs.make_inputs("random"))
    registration = key.Registration(binding, 12)
    with patch.object(device, "_submit_locked") as submit, patch.object(device, "unregister") as unregister:
        if change == "image":
            binding.image.close()
        elif change == "root":
            binding.root.add_scalar(42)
        if change != "unused":
            with pytest.raises(ValueError, match="generation|registration"):
                binding.launch(registration)
        submit.assert_not_called()
        binding.batch.close()
        binding.batch.close()
        unregister.assert_called_once_with(12)
        assert registration.retired


def test_local_k_input_respects_upload_in_progress(device):
    inputs = k_inputs.pipeline_inputs("pipeline")
    members = (5, 31, 62, 93, 17, 44, 75, 106)
    memory = device.device_memory()
    fields = {
        member: key.Endpoint(memory.get_base_addr(coreid=core) + 0x900000, 128 * 128, 0, core, 0)
        for core, member in enumerate(members, 10)
    }
    inputs = {**inputs, "k_members": members, "k_owner": 62, "kernel_id": 4, "input_bindings": fields}
    source = fields[members[0]]
    edge = source.address + (source.nbytes - 1)
    with key.cache_uploads(device, (key.region("last byte", edge, 1),)) as copy:
        with pytest.raises(ValueError, match="pending"):
            key.prepare(device, inputs)
        copy(edge, b"x")
    adjacent = source.address + source.nbytes
    with key.cache_uploads(device, (key.region("adjacent", adjacent, 1),)) as copy:
        binding = key.prepare(device, inputs)
        try:
            copy(adjacent, b"y")
            assert binding.fields[0, "x"] is source
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, edge, b"z")
        finally:
            binding.batch.close()
    key.upload(device, edge, b"z")


@pytest.mark.parametrize("role", ["input", "workspace", "output"])
def test_first_upload_excludes_late_batch(device, role):
    target = device.device_memory().get_base_addr(coreid=0) + 128
    with key.cache_uploads(device, (key.region("last byte", target + 3, 1),)) as copy:
        with pytest.raises(ValueError, match="pending"), SramBinding(device) as batch:
            kwargs = {"data": 0} if role == "input" else {}
            getattr(batch, role)(target.tensor((4,), DataType.UINT8), child=0, core=0, address=target, **kwargs)
        copy(target + 3, b"x")
    with SramBinding(device) as batch:
        batch.input(target.tensor((4,), DataType.UINT8), child=0, core=0, address=target, data=0)
    batch.close()


def test_k_external_producer_respects_page(device):
    inputs = k_inputs.pipeline_inputs("pipeline")
    memory = device.device_memory()
    offset = 0x900000
    src, dst = (key.Endpoint(memory.get_base_addr(coreid=c) + offset, 8192, 0, c, 0) for c in (50, 80))
    latent = dict(dtype="bf16", rows=8, cols=512, owner=80, endpoint=dst, ready_after_task=0)
    inputs = {**inputs, "latent_source": latent}
    old = key.bind_main_cache(
        device,
        np.zeros((128, 320), "u1"),
        [0],
        owners=(0,),
        owner_placement={0: (0, 80)},
        offset=0,
        page_offset=offset + dst.nbytes - 4,
    )
    image = old["pool"]["generation"]
    edge = SimpleNamespace(source=src, target=dst)
    with ExitStack() as readers:
        image.retain(device, readers)
        with pytest.raises(ValueError, match="overlap"):
            key.prepare(device, inputs, producer=(edge,))
    image.close()
    binding = key.prepare(device, inputs, producer=(edge,))
    try:
        with pytest.raises(ValueError, match="overlap"):
            _pin(device, dst.address + (dst.nbytes - 1))
        _pin(device, dst.address + dst.nbytes)
    finally:
        binding.batch.close()
    _pin(device, dst.address)


def test_k_registration_rejects_replaced_writeback(device, tmp_path):
    first, second = (_index(device, key, value, base=base) for value, base in ((11, 1), (22, 6)))
    inputs = {**k_inputs.pipeline_inputs("pipeline"), "index_cache": first, "start": 0}
    binding = key.prepare(device, inputs)
    try:
        root = binding.root
        replaced = TaskArgs()
        original = first["split_k"]["addresses"][0]
        other = second["split_k"]["addresses"][0]
        slot = next(
            i
            for i in range(root.tensor_count())
            if root.tensor(i) == original.tensor(shapes=root.tensor(i).shapes, dtype=root.tensor(i).dtype)
        )
        for i in range(root.tensor_count()):
            tensor = root.tensor(i)
            if i == slot:
                tensor = other.tensor(shapes=tensor.shapes, dtype=tensor.dtype)
            replaced.add_tensor(tensor, root.tag(i))
        for i in range(root.scalar_count()):
            replaced.add_scalar(root.scalar(i))
        binding.root = replaced
        with pytest.raises(ValueError, match="registration"):
            binding.validate()
        compiled = key.Program("wsesim", tmp_path, tmp_path, {})
        with patch.object(device, "register") as register, patch.object(device, "_submit_locked") as submit:
            with pytest.raises(ValueError, match="registration"):
                compiled.register(binding)
            with pytest.raises(ValueError, match="registration"):
                binding.launch(Mock())
            register.assert_not_called()
            submit.assert_not_called()
        for cache, value in ((first, 11), (second, 22)):
            assert key.index_generation(device, cache).revision == 0
            assert _read(device, cache["split_k"]["addresses"][0]) == value
    finally:
        binding.batch.close()


def test_k_producer_uses_own_suballocation(device):
    memory = device.device_memory()
    blocks = memory.alloc_local([80], shape=(8192,), dtype=DataType.UINT8)
    try:
        dst = key.Endpoint(blocks[0], 8192, 0, 80, 0)
        src = key.Endpoint(memory.get_base_addr(coreid=50) + 0x900000, 8192, 0, 50, 0)
        edge = SimpleNamespace(source=src, target=dst)
        latent = dict(dtype="bf16", rows=8, cols=512, owner=80, endpoint=dst, ready_after_task=0)
        inputs = {**k_inputs.pipeline_inputs("pipeline"), "latent_source": latent}
        window = memory.get_base_addr(coreid=80)
        alias = window + (dst.address.base - window.base)
        binding = key.prepare(device, inputs, producer=(edge,))
        try:
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, alias, b"x")
            with pytest.raises(ValueError, match="overlap"):
                _pin(device, alias + 8191)
        finally:
            binding.batch.close()
        key.upload(device, alias, b"x")
        _pin(device, alias + 8191)
        with pytest.raises(ValueError, match="overlap"):
            key.prepare(device, inputs, producer=(edge,))
    finally:
        memory.free_local(blocks)


@pytest.mark.parametrize("path", ["entry", "replace", "retry", "failed", "unconfirmed", "finish"])
def test_k_writeback_retires_with_batch(device, path):
    original = _index(device, key, 11)
    image = key.index_generation(device, original)
    binding = key.prepare(device, {**k_inputs.pipeline_inputs("pipeline"), "index_cache": original, "start": 0})
    entry = key.Registration(binding, 12)
    run = Mock(finalized=False, _cleanup_published=True, _finalization_abandoned=False, _error=None)

    def submit(*args, before_l2_launch):
        before_l2_launch(set(), {})
        return run

    with patch.object(device, "_submit_locked", submit):
        assert binding.launch(entry) is run
    assert image.pending
    if path == "retry":
        run.wait.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            entry.wait(run, timeout=0)
        with pytest.raises(RuntimeError, match="busy"):
            binding.batch.close()
        assert image.pending
        run.wait.side_effect = None
    run.finalized = True
    if path == "unconfirmed":
        run.wait.side_effect = RunReclamationUnconfirmed(RuntimeError("unknown"))
        with pytest.raises(RunReclamationUnconfirmed):
            binding.finish(run)
        with pytest.raises(RuntimeError, match="teardown"):
            key.require_available(device)
        assert image.pending
        return
    if path == "failed":
        run._error = run.wait.side_effect = RuntimeError("device error")
        with pytest.raises(RuntimeError, match="device error"):
            entry.wait(run)
    elif path == "finish":
        binding.finish(run)
    elif path == "replace":
        binding.batch.wait(run)
    else:
        entry.wait(run)
    with patch.object(device, "unregister") as unregister:
        entry.retire(run)
        if path == "replace":
            with SramBinding(device) as replacement:
                pass
            replacement.close()
        else:
            binding.batch.close()
        unregister.assert_called_once_with(12)
    assert not image.pending
    assert image.revision == int(path != "failed")
    assert image.closed == (path == "failed")
    current = _index(device, key, 22)
    assert _read(device, current["split_k"]["addresses"][0]) == 22


def test_c2_latent_survives_k_exchange_allocation(device, monkeypatch, tmp_path):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    producer = c2_compressor.prepare(device, c2_inputs.make_inputs("fixed_batch"), arena_offset=0)
    run = Mock(spec=RunHandle, _worker=device, finalized=True, _error=None)

    def submit(handle, args, config, *, before_l2_launch):
        before_l2_launch(set(args.identities()), {})
        return run

    with patch.object(device, "_submit_locked", submit):
        producer.launch(12)
    latent = producer.resident_outputs(run)["latent_k64"]
    homes = tuple(latent["addresses"][owner] for owner in latent["owners"])
    values = bytearray([37]) * 512
    for home in homes:
        device.copy_to(home, values)
        assert _read(device, home) == 37
    inputs = key.index_key_arguments(
        (np.zeros((128, 512), "<f4"), np.ones(128, "<f4"), np.zeros((4, 32, 2), "<f4")),
        np.zeros((128, 128), "<u2"),
        rows=4,
        quant_mode=0,
    )
    binding = key.prepare(device, dict(inputs, latent_k64=latent), workspace_offset=16384)
    try:
        assert binding.delivery is not None
        for home in homes:
            actual = bytearray(512)
            device.copy_from(actual, home)
            assert actual == values
            image = binding.latent_image
            assert (home.base, home.base + 512) in device._fixed_write_leases[image]
            for allocation, _, _, size in device._fixed_allocations.values():
                assert allocation.base + size <= home.base or home.base + 512 <= allocation.base
            with pytest.raises(ValueError, match="overlap"):
                key.upload(device, home + 511, b"x")
    finally:
        binding.batch.close()
    assert binding.latent_image not in device._fixed_write_leases
    for home in homes:
        key.upload(device, home, b"x")
