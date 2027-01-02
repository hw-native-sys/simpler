# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Checks for the DSV4.1 Scan and attention ABI, placement constraints and consumer lifetimes."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from threading import RLock
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs
from simpler.worker import RunHandle, RunReclamationUnconfirmed
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import assert_scan_attention_graph
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS, physical_core_words
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.scan_attention.edge_placement import validate
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.scan_attention.scan_attention import _placement_cost, unpack
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.program import plan_layout
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k.program import (
    CacheGeneration,
    CacheUpdates,
    Region,
    ReplicaImage,
    require_disjoint,
)
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as layout
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import PoolUpload
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.program import _attention_layout, _window


@pytest.mark.parametrize("stage", ["q", "scan", "attention"])
def test_explicit_stage_requires_rows(stage):
    options = {"index_ratio": 2, "index_start": 1}
    assert not plan_layout(dict(options=options, index=dict(history=((), ()))), {})[0].remapped
    with pytest.raises(ValueError, match=f"{stage} requires explicit placement rows"):
        plan_layout(dict(options=options, index=dict(history=((), ()))), {stage: None})


@pytest.fixture
def graph():
    return dict(
        runtime="host_build_graph",
        tasks=[
            dict(task_id="901", kernel_ids=[134, -1], block_num=80),
            dict(task_id="9007199254740993", kernel_ids=[-1, 138], block_num=120),
        ],
        edges=[
            dict(
                pred="9007199254740993",
                succ="901",
                source="tensormap",
                producer_shape=[40],
                consumer_shape=[4] if i % 2 else [40],
                producer_start_offset=0,
                consumer_start_offset=0,
                tensor_id=str(i),
            )
            for i in range(16)
        ],
    )


@pytest.mark.parametrize(
    "case", ["missing", "reverse", "duplicate", "foreign", "explicit", "blocks", "kernel", "task", "extra"]
)
def test_scan_to_attention_edges(graph, case):
    assert assert_scan_attention_graph(graph) == {138: "9007199254740993", 134: "901"}
    edges = graph["edges"]
    if case == "missing":
        edges.clear()
    elif case == "reverse":
        edges[0].update(pred="901", succ="9007199254740993")
    elif case == "duplicate":
        edges[1] = edges[0]
    elif case == "foreign":
        edges[0]["pred"] = "other-device"
    elif case == "explicit":
        edges[0]["source"] = "explicit"
    elif case == "blocks":
        graph["tasks"][0]["block_num"] = 19
    elif case == "kernel":
        graph["tasks"][0]["kernel_ids"] = [56]
    elif case == "task":
        graph["tasks"][0]["task_id"] = "9007199254740993"
    else:
        graph["tasks"].append(graph["tasks"][0])
    with pytest.raises(AssertionError):
        assert_scan_attention_graph(graph)


@pytest.mark.parametrize("n", [20, 30])
def test_physical_rows(n):
    row = tuple((7 * i + 13) % 30 for i in range(n))
    words = physical_core_words(row)
    assert unpack(words, n) == row
    last = (n - 1) // 8
    unused_bit = 8 * (n % 8) if n % 8 else 64
    for i, bit in ((0, 64), (last, unused_bit)):
        bad = list(words)
        bad[i] |= 1 << bit
        with pytest.raises(AssertionError):
            unpack(bad, n)
    for bad_core in (row[0], 120, 255):
        bad = list(words)
        bad[0] = (bad[0] & ~(0xFF << 8)) | (bad_core << 8)
        with pytest.raises(AssertionError):
            unpack(bad, n)


@pytest.mark.parametrize("v", [0, 1, 4, 7, 8, 9, 127, 128, 129, 511, 512, 513, 1023, 16384, 65536, 131072])
@pytest.mark.parametrize("fixed", [False, True])
def test_score_and_pair_assignment(v, fixed):
    fragments = layout.partition(v)
    assert len(fragments) == 15 and sum(x.rows for x in fragments) == v
    blocks = (v + 7) // 8
    parts = []
    for s, f in enumerate(fragments):
        a, b = blocks * s // 15, blocks * (s + 1) // 15
        rows = min(8 * b, v) - 8 * a
        expected = (a, b, rows, min(512, rows))
        assert (f.first, f.end, f.rows, f.take) == expected
        parts.append(expected)
    assert max(p[2] for p in parts) <= 8744
    assert sum(p[3] for p in parts) <= 7680
    for t in range(8):
        child = t // 2
        members = tuple((child, x % 30) for x in LI_GROUPS[t])
        slots = tuple((c, (11 * x + 2 + c) % 30) for c, x in members) if fixed else members
        row = tuple((7 * x + 13 + 3 * c) % 30 if fixed else x for c, x in members[:10])
        sites, merge = layout.choose_sites(
            slots,
            fragments,
            {(0, x) for x in range(8)},
            pinned=fixed,
        )
        assert set(sites) == set(slots)
        if fixed:
            assert sites == slots
        cores, primary = _attention_layout(row, child, min(512, v), {(child, x) for x in range(4)})
        roots = (0, 0)
        for h in (0, 1):
            assert cores[5 * h + roots[h]] == row[5 * h]
        readers = {lane: cores[5 * h + lane] for lane, h in primary.items()}
        assert set(readers) == set(range(1, 1 + min(4, (v + 127) // 128)))
        scan = dict(
            root=SimpleNamespace(child=child, core=slots[0][1]),
            merge=SimpleNamespace(core=merge[1]),
            count=min(v, 512),
            parts=parts,
        )
        _placement_cost(scan, [x for _, x in sites], pinned=fixed)
        if not fixed and 0 < v < 8:
            assert sites[14] == slots[0] == merge
            assert readers == {1: cores[1]}


def test_window_repeated_slots_and_holes():
    original = np.array([37, -1, 37, 255, 0, -1, 255], "<i4")
    local, unique = _window(original, False)
    assert local is original and not len(unique)
    visible, unique = _window(original, True)
    np.testing.assert_array_equal(unique, [37, 255, 0])
    np.testing.assert_array_equal(visible, [0, -1, 0, 1, 2, -1, 1])
    np.testing.assert_array_equal(unique[visible[visible >= 0]], original[original >= 0])


class Owner:
    def __init__(self):
        self._fixed_memory_lock = RLock()
        self._bound_input_ranges = set()
        self._fixed_write_leases = {}
        self._release_fixed_inputs = Mock()


@dataclass(frozen=True)
class Replica:
    child: int
    core: int
    device_id: int
    nbytes: int
    address: object

    def tensor(self, *, shapes, dtype):
        return self.address.identity, self.address.base, shapes, dtype


def test_cache_generation_and_page_bytes():
    worker = Owner()
    devices = (2, 0, 3, 1)
    ep = Replica(0, 7, 2, 8, SimpleNamespace(identity="g1", base=1024))
    table = np.array([1, 0], "<u4")
    generation = CacheGeneration(worker, [Region("pages", (1024,), 8)])
    image = ReplicaImage(worker, devices, ((0, ep),), (2,), "u32", table.tobytes(), None, generation, "pages")
    binding = dict(
        shape=(2,),
        dtype="u32",
        worker=worker,
        device_ids=devices,
        owners=(0,),
        owner_placement={0: (0, 7)},
        addresses={0: ep.address},
        endpoints={0: ep},
        tensors={0: ep.tensor(shapes=(2,), dtype=DataType.UINT32)},
    )
    image.verify(worker, devices, binding, words=table)
    for bad in (
        dict(owner_placement={0: (0, 6)}),
        dict(dtype="u8"),
        dict(tensors={0: None}),
        dict(owners=(0, 1)),
        dict(endpoints={0: replace(ep, address=SimpleNamespace(identity="g2", base=1024))}),
    ):
        with pytest.raises(ValueError):
            image.verify(worker, devices, dict(binding, **bad), words=table)
    with pytest.raises(ValueError):
        image.verify(Owner(), devices, binding, words=table)
    with pytest.raises(ValueError):
        image.verify(worker, devices[::-1], binding, words=table)
    with pytest.raises(ValueError):
        image.verify(worker, devices, binding, words=table[::-1])


def test_resident_pool_overlap_and_release():
    worker = Owner()
    pool = Region("pool", (8192, 16384, 24576, 32768), 320)
    owner = CacheGeneration(worker, [pool])
    for start in (8000, 8192, 8511):
        with pytest.raises(ValueError, match="overlaps"):
            require_disjoint((*owner.regions, Region("replacement", (start,), 320)))
    require_disjoint((*owner.regions, Region("adjacent", (8512,), 320)))
    owner.close()
    with pytest.raises(ValueError, match="generation"):
        owner.require(worker, 0)
    CacheGeneration(worker, [pool]).require(worker, 0)


def test_fixed_home_alias_ownership_and_limited_publication():
    worker = Owner()
    homes = (8192, 16384, 24576, 32768)
    pool = Region("pool", homes, 320)
    row = Region("row", tuple(a + 64 for a in homes), 64)
    owner = CacheGeneration(worker, [pool])
    for a in homes:
        with pytest.raises(ValueError):
            owner.check(worker, 0, [Region("partial alias", (a + 1,), 1)])
        require_disjoint((pool, Region("adjacent", (a + 320,), 64)))
    owner.begin(worker, 0, [row])
    owner.complete(worker, revision=0)
    with pytest.raises(ValueError):
        owner.begin(worker, 1, [Region("larger", row.starts, 128)])
    owner.require(worker, 1)


def test_publication_rejects_lost_repeated_or_reordered_writes():
    worker = Owner()
    pages = tuple(Region("page", (128 * i,), 8) for i in range(8))
    owner = CacheGeneration(worker, pages)
    owner.begin(worker, 0, pages)
    owner.complete(worker, revision=0)
    for changed in (pages[:-1], (*pages, pages[-1]), pages[::-1]):
        with pytest.raises(ValueError):
            owner.begin(worker, 1, changed)
        assert not owner.pending
    owner.require(worker, 1)


@pytest.mark.parametrize("offset", [0, 127])
def test_image_is_current_until_first_real_overlapping_write(offset):
    worker = Owner()
    generation = CacheGeneration(worker, [Region("WK", (64,), 128)])
    write = Region("replace", (64 + offset,), 1)
    generation.check(worker, 0, [write])
    generation.require(worker, 0)
    generation.begin(worker, 0, [write])
    with pytest.raises(ValueError):
        generation.require(worker, 0)
    generation.complete(worker, revision=0)
    with pytest.raises(ValueError):
        generation.require(worker, 0)
    generation.require(worker, 1)


def test_pending_cache_update_prevents_other_writers():
    worker = Owner()
    field = Region("pages", (128,), 16)
    image = CacheGeneration(worker, [field])
    image.begin(worker, 0, [field])
    with pytest.raises(ValueError):
        image.begin(worker, 0, [field])
    with pytest.raises(ValueError), ExitStack() as stack:
        image.retain(worker, stack)
    image.complete(worker, revision=0)
    image.require(worker, 1)


@pytest.mark.parametrize("authorized", [False, True])
def test_two_ordered_updates_retain_every_home_until_completion(authorized):
    worker = Owner()
    homes = (128, 512, 1024, 2048)
    pool = Region("pool", homes, 320)
    page = Region("page", (4096,), 8)
    cache = CacheGeneration(worker, [pool, page])
    target = Region("codes", homes, 64)
    for revision in range(2):
        if not authorized:
            with pytest.raises(ValueError):
                cache.begin(worker, revision, [Region("alias", homes[:1], 64)])
        cache.begin(worker, revision, [target])
        for base in homes:
            with pytest.raises(ValueError):
                cache.check(worker, revision, [Region("last", (base + 319,), 1)])
            require_disjoint((pool, Region("adjacent", (base + 320,), 1)))
        with pytest.raises(ValueError):
            cache.begin(worker, revision, [page])
        with pytest.raises(ValueError):
            cache.complete(worker, revision=revision - 1)
        cache.complete(worker, revision=revision)
        with pytest.raises(ValueError):
            cache.complete(worker, revision=revision)
        cache.require(worker, revision + 1)
    cache.close()
    with pytest.raises(ValueError):
        cache.require(worker, 2)


def test_update_checks_readers_duplicates_and_all_targets_before_mutation():
    worker = Owner()
    page = Region("pages", (128,), 16)
    image = CacheGeneration(worker, [page])
    with ExitStack() as stack:
        image.retain(worker, stack)
        with pytest.raises(ValueError, match="reader"):
            image.begin(worker, 0, [page])
    for writes in ((page, page), (page, Region("unknown", (160,), 1))):
        with pytest.raises(ValueError):
            image.begin(worker, 0, writes)
        image.require(worker, 0)
    image.begin(worker, 0, [page])
    image.complete(worker, revision=0, error=ValueError("cancelled"))
    assert image.closed


def _updates(monkeypatch, batch):
    worker = batch.worker
    main = Region("pool", (128, 512), 320)
    row = Region("update", main.starts, 64)
    replicas = tuple(Region("page", (2048 + 128 * i,), 8) for i in range(80))
    address = SimpleNamespace(base=128, nbytes=320)
    owner = CacheUpdates(batch, main, address, bytes(320), (row,), replicas, replicas)
    copy = Mock()
    monkeypatch.setattr(key, "upload", copy)
    owner.publish()
    copy.assert_called_once_with(worker, address, bytes(320), producer=None, owner=owner.images[0])
    return owner


@pytest.mark.parametrize("failure", ["missing", "other", "pending", "repeated", "unconfirmed", "cancelled"])
def test_issued_payload_cannot_publish_without_an_update_fence(monkeypatch, failure):
    with ExitStack() as batch:
        batch.worker = Owner()
        owner = _updates(monkeypatch, batch)
        run = Mock(spec=RunHandle, finalized=False)
        owner.begin_updates()
        if failure == "missing":
            with pytest.raises(ValueError):
                owner.finish_updates(run)
        owner.submitted(run)
        if failure == "pending":
            with pytest.raises(ValueError):
                owner.finish_updates(run)
        run.finalized = True
        if failure == "other":
            with pytest.raises(ValueError):
                owner.finish_updates(Mock(spec=RunHandle, finalized=True))
        for image in owner.images:
            assert image.pending and image.revision == 0
        if failure == "unconfirmed":
            owner.finish_updates(run, error=RunReclamationUnconfirmed(RuntimeError("lost")))
            owner.close()
            assert owner.phase == "quarantined" and all(i.pending for i in owner.images)
        elif failure == "cancelled":
            owner.finish_updates(run, error=ValueError("cancelled"))
            assert all(i.closed and i.revision == 0 for i in owner.images)
        else:
            owner.finish_updates(run)
            if failure == "repeated":
                with pytest.raises(ValueError):
                    owner.finish_updates(run)
            assert all(i.revision == 1 and not i.pending for i in owner.images)


def test_last_external_page_conflict_precedes_first_writer(monkeypatch):
    with ExitStack() as batch:
        batch.worker = Owner()
        owner = _updates(monkeypatch, batch)
        with ExitStack() as readers:
            owner.images[-1].retain(batch.worker, readers)
            with pytest.raises(ValueError, match="reader"):
                owner.begin_updates()
            assert all(not i.pending for i in owner.images)
        owner.begin_updates()
        assert all(i.pending for i in owner.images)
        owner.finish_updates(None, error=RuntimeError("cancelled"))


def test_main_pool_reader_handoff_and_batch_retirement():
    worker = Owner()
    pool = Region("pool", (128,), 320)
    image = CacheGeneration(worker, [pool])
    with ExitStack() as producer:
        image.retain(worker, producer)
        reader = producer.pop_all()
    with reader:
        with pytest.raises(ValueError, match="reader"):
            image.begin(worker, 0, [pool])
    image.begin(worker, 0, [pool])
    image.complete(worker, revision=0)
    image.require(worker, 1)


@pytest.mark.parametrize("failure", ["SRAM", "before DMA", "after DMA"])
def test_failed_batch_never_returns_a_partial_pool(failure):
    worker = Owner()
    address = SimpleNamespace(base=128)
    batch = SimpleNamespace(worker=worker)
    owner = SimpleNamespace(published=False)
    calls = []

    def copy(actual, addr, data):
        assert actual is worker and addr is address and len(data) == 320
        if failure == "before DMA":
            raise OSError(failure)
        calls.append(addr.base)
        raise OSError(failure)

    with pytest.raises(OSError, match=failure):
        pending = PoolUpload(address, bytes(320), batch, owner)
        if failure == "SRAM":
            raise OSError(failure)
        pending.publish(worker, copy)
    assert not owner.published
    assert calls == ([128] if failure == "after DMA" else [])


def test_stable_packed_inputs_keep_padding_and_exclude_written_slices():
    worker = Owner()
    packed = (Region("packed", (160,), 16), Region("packed", (192,), 32))
    writes = (Region("payload", (128,), 32), Region("projection", (176,), 16))
    current = CacheGeneration(worker, packed)
    require_disjoint((*current.regions, *writes))
    current.require(worker, 0)
    with pytest.raises(ValueError):
        require_disjoint((*current.regions, Region("tail", (223,), 1)))


def test_outer_upload_group_checks_the_final_byte_before_issuing_any_copy(monkeypatch):
    worker = Owner()
    homes = (4096, 8192, 12288, 16384)
    pool = Region("pool", homes, 320)
    remote = SimpleNamespace(base=homes[-1] + 319, nbytes=1)
    local = SimpleNamespace(base=16, nbytes=1024)
    copy = Mock()
    monkeypatch.setattr(key, "upload", copy)
    with pytest.raises(ValueError, match="overlaps"):
        key.initialize_cache(
            worker,
            [(local, bytes(1024), None), (remote, b"x", None)],
            batch=None,
            permit=None,
            pool=(pool, SimpleNamespace(base=4096, nbytes=320), bytes(320)),
        )
    copy.assert_not_called()


def test_completed_source_is_distinct_from_a_live_destination_prefix():
    src = Region("source", (0,), 64)
    require_disjoint((src, Region("data", (64,), 64)))
    for start in (0, 63):
        with pytest.raises(ValueError, match="overlaps"):
            require_disjoint((src, Region("data", (start,), 64)))


@pytest.mark.parametrize("failure", [0, 1, 2])
def test_partial_copy_discards_only_the_possibly_touched_prefix(monkeypatch, failure):
    worker = Owner()
    addresses = [
        SimpleNamespace(base=i * 256, nbytes=64, identity=i, tensor=Mock(return_value=SimpleNamespace(byte_offset=0)))
        for i in range(4)
    ]
    copies = [(address, bytes(64), None) for address in addresses]
    seen = []

    worker._fixed_memory_lock = RLock()
    worker._fixed_allocations = {}
    worker._bound_input_ranges = set()
    worker._fixed_write_leases = {}
    worker._bind_fixed_input = Mock()
    worker._release_fixed_inputs = Mock()

    def copy(worker, address, data, *, owner):
        assert owner is None
        seen.append(address.base)
        if len(seen) == failure + 1:
            raise OSError("copy failed")

    monkeypatch.setattr(key, "_copy", copy)
    with pytest.raises(OSError, match="copy failed"):
        key.initialize_cache(worker, copies, batch=None, permit=None)
    assert seen == [address.base for address in addresses[: failure + 1]]


def test_excluded_slots_need_a_matching_request_and_reason():
    reason = "explicit scan_placement row in this invocation"
    cost = {"a": 8, "b": reason}
    plan = dict(slots=["a", "b"], selected=["a"], rows=[dict(shard="Q", chosen="a", cost=cost)])
    assert validate(plan, requested=("a",), exclusion=reason)["full_min"] == 8
    with pytest.raises(AssertionError, match="without"):
        validate(plan)
    with pytest.raises(AssertionError, match="requested placement"):
        validate(plan, requested=("b",), exclusion=reason)
    cost["b"] = "unsupported reason"
    with pytest.raises(AssertionError, match="exclusion"):
        validate(plan, requested=("a",), exclusion=reason)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 31, 32, 33, 127, 128, 129, 511, 512, 513, 1024, 1025, 4376])
def test_scan_scratch_has_only_current_field_prefixes(n):
    cap = next(c for c in layout.SCRATCH_BYTES if c >= n)
    frame = SimpleNamespace(
        fragment=SimpleNamespace(rows=n), total=min(n, 512), flags=layout.MERGE, block_capacity=0, capacity=cap
    )
    writes = [(start, start + size) for start, size in layout.scratch_writes(frame) if size]
    assert len(writes) == 8 and writes[0] == (0, 2 * n)
    assert [end - start for start, end in writes] == [2 * n, 4 * n, 4 * n, 4 * min(n, 512), 4 * min(n, 512), 4, 2048, 4]
    assert all(end <= start for (_, end), (start, _) in zip(writes[:-1], writes[1:], strict=True))
    assert writes[-1][1] <= layout.SCRATCH_BYTES[cap]
    assert writes[3][0] == layout.sentinel_offset(cap) and writes[5][0] == layout.counter_offset(cap)
    if n == 1:
        assert writes[:4] == [(0, 2), (512, 516), (1536, 1540), (2560, 2564)]


def test_full_assignment_rejects_cheaper_unselected_slot_and_cycles():
    query = dict(a=0, b=8, c=8)
    key = dict(a=8, b=8, c=8)
    plan = dict(
        slots=["a", "b", "c"],
        selected=["a", "b"],
        rows=[
            dict(shard="Q", chosen="a", cost=query),
            dict(shard="K", chosen="b", cost=key),
        ],
    )
    assert validate(plan)["full_min"] == 8
    key["c"] = 0
    with pytest.raises(AssertionError, match="unused"):
        validate(plan)
    key.update(a=0, c=8)
    query["b"] = 0
    with pytest.raises(AssertionError, match="exchange"):
        validate(plan)


@pytest.mark.parametrize("mutation", ["reader", "old", "already", "targets"])
def test_replay_update_authority(mutation):
    worker = Owner()
    main = Region("main", (4096, 8192), 128)
    index = Region("index", (12288,), 128)
    image = CacheGeneration(worker, (main, index))
    image.begin(worker, 0, [main, index])
    image.complete(worker, revision=0)
    with ExitStack() as cleanup:
        if mutation == "reader":
            image.retain(worker, cleanup)
        if mutation == "already":
            image.begin(worker, 1, [main, index])
        targets = [main, Region("wrong", (12288,), 64)] if mutation == "targets" else [main, index]
        with pytest.raises(ValueError):
            image.begin(worker, 0 if mutation == "old" else 1, targets)
        assert image.pending == (mutation == "already")
        assert image.revision == 1


def test_c2_rank_mask():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        placement = tuple((0, rank) for rank in range(c2.BLOCKS))
        memory = worker.device_memory()
        frames = tuple(Endpoint(memory.get_base_addr(coreid=rank), 132096, 0, rank, 0) for _, rank in placement)
        targets = tuple(
            SimpleNamespace(child=0, core=rank, tensor=frames[rank].tensor()) for rank in (7, 6, 63, 64, 79, 0, 3, 2)
        )
        roles = c2._roles(placement, targets, odd=True, batches=1)
        binding = c2.Binding(
            batch=cast(SramBinding, SimpleNamespace(worker=worker)),
            device_ids=(0,),
            placement=placement,
            roles=roles,
            frames=frames,
            fields={(r, "wk"): frame.slice(1024, 131072) for r, frame in enumerate(frames)},
            options=dict(batches=1, start=1, main=True),
            arguments=None,
            writer_masks=(),
            indirect=(),
            source_bindings=((),),
            cache=None,
            pool_updates=(),
            writes=(),
        )
        operands = {(0, rank): frame.tensor() for rank, frame in enumerate(frames)}
        root = c2.arguments(binding, operands, targets, 0)
        assert {rank for rank, role in enumerate(roles) if role.pool != c2.MISSING} == {0, 63, 64, 79}
        assert root.scalar(5) == (1 << 63) | 1
        assert root.scalar(6) == (1 << 15) | 1

        # Reject bits beyond rank 79 and masks that disagree with the configured roles.
        for slot, bits in ((6, 1 << 16), (5, 1 << 63), (6, 1), (6, 1 << 15), (5, 1 << 62)):
            changed = TaskArgs()
            for i in range(root.tensor_count()):
                changed.add_tensor(root.tensor(i), root.tag(i))
            for i in range(root.scalar_count()):
                changed.add_scalar(root.scalar(i) ^ (bits if i == slot else 0))
            binding.arguments = changed
            with pytest.raises(ValueError, match="invalid C2 writer mask"):
                binding.validate()
