# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Checks for the DSV4.1 Scan and attention ABI, placement constraints and consumer lifetimes."""

import json
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.edge_placement import validate
from tests.st.wse.host_build_graph.dsv41.cases.common.graph_dependencies import (
    assert_layer_graph,
    assert_scan_attention_graph,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.scan_attention import _placement_cost, invocation, unpack
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import _layer_groups
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import ReplicaImage
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS, pack_core_list
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import (
    Image,
    Region,
    Reservation,
    activate_batch,
    begin_writes,
    preflight,
    reservation,
    stable_parts,
    written,
)
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import Uploads, initialize_all
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.kernels.orchestration.deploy import plan_layout
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration import layout
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.cache import PoolUpload
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.paged import _assign, _window


@pytest.mark.parametrize("stage", ["q", "scan", "attention"])
def test_explicit_stage_requires_rows(stage):
    options = {"index_ratio": 2, "index_start": 1}
    assert not plan_layout(options, {}).remapped
    with pytest.raises(ValueError, match=f"{stage} requires explicit placement rows"):
        plan_layout(options, {stage: None})


@pytest.fixture
def graph():
    return dict(
        runtime="host_build_graph",
        tasks=[
            dict(task_id="901", kernel_ids=[134, -1], block_num=20),
            dict(task_id="9007199254740993", kernel_ids=[-1, 138], block_num=30),
        ],
        edges=[dict(pred="9007199254740993", succ="901", source="explicit")],
    )


@pytest.mark.parametrize(
    "case", ["missing", "reverse", "duplicate", "foreign", "implicit", "blocks", "kernel", "task", "extra"]
)
def test_explicit_edge(graph, case):
    assert assert_scan_attention_graph(graph) == {138: "9007199254740993", 134: "901"}
    edges = graph["edges"]
    if case == "missing":
        edges.clear()
    elif case == "reverse":
        edges[0].update(pred="901", succ="9007199254740993")
    elif case == "duplicate":
        edges.append(edges[0])
    elif case == "foreign":
        edges[0]["pred"] = "other-device"
    elif case == "implicit":
        edges[0]["source"] = "tensormap"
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
    words = pack_core_list(row)
    assert unpack(words, n) == row
    for i, bit in ((0, 63), (2, 5 * max(0, n - 24))):
        bad = words.copy()
        bad[i] |= 1 << bit
        with pytest.raises(AssertionError):
            unpack(bad, n)
    for bad_core in (row[0], 30, 31):
        bad = words.copy()
        bad[0] = (bad[0] & ~(31 << 5)) | (bad_core << 5)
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
            receivers=tuple((child, x) for x in row),
            fixed_receivers=fixed,
        )
        assert set(sites) == set(slots)
        if fixed:
            assert sites == slots
        selection = {merge, slots[0]}
        cores, roots, primary = _assign(t, selection, min(512, v), {(0, x) for x in range(4)}, row, fixed=fixed)
        if fixed:
            assert tuple(cores) == row
        for h in (0, 1):
            assert cores[5 * h + roots[h]] == row[5 * h]
            assert set(cores[5 * h : 5 * h + 5]) == set(row[5 * h : 5 * h + 5])
        readers = {lane: cores[5 * h + lane] for lane, h in primary.items()}
        assert set(readers) == set(range(1, 1 + min(4, (v + 127) // 128)))
        scan = dict(
            root=SimpleNamespace(child=child, core=slots[0][1]),
            merge=SimpleNamespace(core=merge[1]),
            count=min(v, 512),
            parts=parts,
        )
        _placement_cost(scan, [x for _, x in sites], cores, row if fixed else None, readers, pinned=fixed)
        if not fixed and 0 < v < 8:
            assert sites[14] == slots[0] == merge
            assert roots == (1, 0) and readers == {1: slots[0][1]}
            with pytest.raises(AssertionError):
                _placement_cost(scan, [x for _, x in sites], cores, None, {1: cores[6]}, pinned=False)


def test_window_repeated_slots_and_holes():
    original = np.array([37, -1, 37, 255, 0, -1, 255], "<i4")
    local, unique = _window(original, False)
    assert local is original and not len(unique)
    visible, unique = _window(original, True)
    np.testing.assert_array_equal(unique, [37, 255, 0])
    np.testing.assert_array_equal(visible, [0, -1, 0, 1, 2, -1, 1])
    np.testing.assert_array_equal(unique[visible[visible >= 0]], original[original >= 0])
    with pytest.raises(ValueError, match="local Device"):
        _assign(0, {(1, 5)}, 1, set(), tuple(range(10)), fixed=False)


class Owner:
    pass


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
    generation = Image(worker, [Region("pages", (1024,), 8)])
    image = ReplicaImage(worker, devices, ((0, ep),), (2,), "u32", table.tobytes(), None, generation)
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
    current = [Region("pool", (8192, 16384, 24576, 32768), 320)]
    with reservation(worker, current):
        for start in (8000, 8192, 8511):
            with (
                pytest.raises(ValueError, match="overlaps retained"),
                reservation(worker, [Region("replacement", (start,), 320)]),
            ):
                pytest.fail("overlapping payload was admitted")
        with reservation(worker, [Region("next", (8512,), 320)]), reservation(Owner(), current):
            pass
    with reservation(worker, current):
        pass


def test_fixed_home_alias_ownership_and_limited_publication():
    worker = Owner()
    homes = (8192, 16384, 24576, 32768)
    row = Region("row", tuple(a + 64 for a in homes), 64)
    with reservation(worker, [Region("pool", homes, 320)], publications=1) as owner:
        for a in homes:
            with pytest.raises(ValueError, match="overlaps retained"):
                preflight(worker, [Region("alias", (a + 1,), 1)])
            preflight(worker, [Region("adjacent", (a + 320,), 64)])
        with owner.writer([row]) as permit:
            preflight(worker, [row], permit=permit)
            with pytest.raises(ValueError, match="authorized"):
                preflight(worker, [Region("larger", (8192,), 128)], permit=permit)
            written(permit, begin_writes(worker, [row], permit=permit))
        owner.require_published(worker)
        with pytest.raises(ValueError, match="no further publication"), owner.writer([row]):
            pytest.fail("published content reopened for writes")
        with pytest.raises(ValueError, match="no longer"):
            preflight(worker, [row], permit=permit)
    with pytest.raises(ValueError, match="no longer live"):
        owner.require_live(worker)
    preflight(worker, [row])


def test_publication_rejects_lost_repeated_or_reordered_writes():
    worker = Owner()
    left, right = Region("left", (256,), 4), Region("right", (260,), 4)
    for targets, reason in (([left], "every authorized"), ([left, left], "order"), ([right, left], "order")):
        with reservation(worker, [left, right], publications=1) as current:
            with pytest.raises(ValueError, match=reason), current.writer([left, right]) as permit:
                for target in targets:
                    written(permit, begin_writes(worker, [target], permit=permit))
            with pytest.raises(ValueError, match="incomplete"):
                current.require_published(worker)


def test_image_is_current_until_first_real_overlapping_write():
    worker = Owner()
    row = Region("row", (64, 128), 16)
    image = Image(worker, [row])
    target = Region("other home", (143,), 1)
    preflight(worker, [target])
    begin_writes(worker, [Region("adjacent", (144,), 4)])
    image.require(worker, 0)
    begin_writes(worker, [target])
    with pytest.raises(ValueError, match="generation"):
        image.require(worker, 0)


def test_pending_cache_update_prevents_other_writers():
    worker = Owner()
    whole = Region("cache", (64, 128), 16)
    row = Region("row", (128,), 8)
    image = Image(worker, [whole])
    with ExitStack() as readers:
        image.retain(worker, readers)
        with pytest.raises(ValueError, match="reader"):
            begin_writes(worker, [row], update=(image, 0))
    begin_writes(worker, [row], update=(image, 0))
    with pytest.raises(ValueError, match="in-flight"):
        preflight(worker, [Region("other home", (64,), 1)])
    with pytest.raises(ValueError, match="incomplete"):
        image.require(worker, 0)
    image.complete(worker)
    with pytest.raises(ValueError, match="generation"):
        image.require(worker, 0)
    image.require(worker, 1)


@pytest.mark.parametrize("authorized", [False, True])
def test_two_ordered_updates_retain_every_home_until_completion(authorized):
    worker = Owner()
    homes = (128, 512, 1024, 2048)
    pool = Region("pool", homes, 320)
    page = Region("page", (4096,), 8)
    cache = Image(worker, (pool, page))
    other = Image(worker, [Region("alias", (homes[2] + 7,), 1)])
    untouched = Image(worker, [Region("other", (homes[1] + 320,), 1)])
    reservation_or_none = reservation(worker, [pool, page], publications=2) if authorized else nullcontext()
    with reservation_or_none as held:
        for revision in range(2):
            target = Region("codes", homes, 64)
            with held.writer([target]) if held else nullcontext() as permit:
                issued = begin_writes(worker, [target], permit=permit, update=(cache, revision))
                with pytest.raises(ValueError, match="generation"):
                    other.require(worker, 0)
                for base in homes:
                    alias = Region("last", (base + 319,), 1)
                    with pytest.raises(ValueError, match="retained|in-flight"):
                        preflight(worker, [alias], replacing=True)
                    with pytest.raises(ValueError, match="retained|in-flight"):
                        Reservation(worker, [alias], replacing=True)
                    with pytest.raises(ValueError, match="in-flight"):
                        Image(worker, [alias])
                with pytest.raises(ValueError, match="retained|in-flight"):
                    begin_writes(worker, [page])
                with pytest.raises(ValueError, match="in-flight"):
                    cache.close()
                with pytest.raises(ValueError, match="current cache update"):
                    cache.complete(worker, revision=revision - 1)
                written(permit, issued)
                cache.complete(worker, revision=revision)
                with pytest.raises(ValueError, match="current cache update"):
                    cache.complete(worker, revision=revision)
                cache.require(worker, revision + 1)
                untouched.require(worker, 0)
        if held:
            held.require_published(worker)
    begin_writes(worker, [Region("last", (homes[0] + 319,), 1)])
    with pytest.raises(ValueError, match="generation"):
        cache.require(worker, 2)


def test_update_checks_readers_duplicates_and_all_targets_before_mutation():
    worker = Owner()
    whole = Region("pool", (64, 256), 32)
    first, alias = Region("first", (64,), 8), Region("alias", (256,), 8)
    cache = Image(worker, [whole])
    same = Image(worker, [alias])
    with ExitStack() as stack:
        same.retain(worker, stack)
        with pytest.raises(ValueError, match="reader"):
            begin_writes(worker, [first], update=(cache, 0))
    for writes in ((), (first, alias), (Region("mixed", (64, 257), 8),), (first, Region("outside", (95,), 2))):
        with pytest.raises(ValueError):
            begin_writes(worker, writes, update=(cache, 0))
        cache.require(worker, 0)
        same.require(worker, 0)
    begin_writes(worker, [first], update=(cache, 0))
    cache.complete(worker, revision=0, error=ValueError("partial submission"))
    for old in (same, cache):
        with pytest.raises(ValueError, match="generation"):
            old.require(worker, 0)
    preflight(worker, [whole])


def test_ordered_permit_needs_issued_and_completed_writes():
    worker = Owner()
    target = Region("halves", (64,), 16)
    cache = Image(worker, [target])
    with reservation(worker, [target], publications=1) as held:
        with pytest.raises(ValueError, match="incomplete ordered"), held.writer([target]) as permit:
            with pytest.raises(ValueError, match="without the original"):
                written(permit, [target])
            begin_writes(worker, [target], permit=permit, update=(cache, 0))
            cache.complete(worker, revision=0)
        with pytest.raises(ValueError, match="incomplete"):
            held.require_published(worker)
        with pytest.raises(ValueError, match="generation"):
            cache.require(worker, 0)


def test_issued_payload_cannot_publish_without_an_update_fence():
    worker = Owner()
    target = Region("pool", (32, 128), 16)
    image = Image(worker, [target])
    with reservation(worker, [target], publications=1) as held:
        with pytest.raises(ValueError, match="update fence"), held.writer([target]) as permit:
            issued = begin_writes(worker, [target], permit=permit, update=(image, 0))
            written(permit, issued)
        with pytest.raises(ValueError, match="incomplete"):
            held.require_published(worker)
        with pytest.raises(ValueError, match="incomplete"):
            image.require(worker, 0)
        image.complete(worker, revision=0, error=ValueError("cancelled"))
    preflight(worker, [target])


def test_last_external_page_conflict_precedes_first_writer():
    worker = Owner()
    pages = tuple(Region("page", (128 * i,), 8) for i in range(80))
    cache = Image(worker, [Region("last byte", (128 * 79 + 7,), 1)])
    with reservation(worker, pages, publications=1) as held:
        with ExitStack() as readers:
            cache.retain(worker, readers)
            with pytest.raises(ValueError, match="reader"), held.writer(pages):
                pytest.fail("writer granted before checking the last page")
        with held.writer(pages) as permit:
            for page in pages:
                written(permit, begin_writes(worker, [page], permit=permit))
        held.require_published(worker)
    with pytest.raises(ValueError, match="generation"):
        cache.require(worker, 0)


class Batch(ExitStack):
    def __init__(self, worker):
        super().__init__()
        self.worker = worker


def test_main_pool_reader_handoff_and_batch_retirement():
    worker = Owner()
    page = Region("page", (32,), 8)
    pool = Region("pool", (128, 512, 1024, 2048), 320)
    previous = Image(worker, [page])
    with Batch(worker) as batch:
        cache = Image(worker, [page], batch=batch, deferred=pool)
        previous.require(worker, 0)
        cache.require(worker, 0, batch=batch)
        held = batch.enter_context(reservation(worker, [pool], publications=1))
        activate_batch(batch, [cache])
        with pytest.raises(ValueError, match="generation"):
            previous.require(worker, 0)
        with pytest.raises(ValueError, match="incomplete"):
            cache.require(worker, 0)
        with pytest.raises(ValueError, match="publication"):
            cache.publish_pool(worker, batch, held)
        with held.writer([pool]) as permit:
            actual = Region("DMA", (pool.starts[1],), pool.size)
            written(permit, begin_writes(worker, [actual], permit=permit))
        cache.publish_pool(worker, batch, held)
        held.close()
        cache.require(worker, 0)
        cache.retire_with(batch)
        assert cache.readers == 1
        with ExitStack() as extra:
            cache.retain(worker, extra)
            assert cache.readers == 2
            with pytest.raises(ValueError, match="reader"):
                preflight(worker, [page], replacing=True)
        for base in pool.starts:
            with pytest.raises(ValueError, match="reader"):
                preflight(worker, [Region("last", (base + 319,), 1)])
            preflight(worker, [Region("adjacent", (base + 320,), 1)])
        preflight(worker, [page], replacing=True)
    with pytest.raises(ValueError, match="generation"):
        cache.require(worker, 0)
    assert cache.readers == 0
    preflight(worker, [pool, page])


@pytest.mark.parametrize("failure", ["SRAM", "before DMA", "after DMA"])
def test_failed_batch_never_returns_a_partial_pool(failure):
    worker = Owner()
    page = Region("page", (32,), 8)
    pool = Region("pool", (128, 512, 1024, 2048), 320)
    old = Image(worker, [pool])
    calls = []

    def copy(owner, address, data, *, permit):
        assert owner is worker and len(data) == 320
        if failure == "before DMA":
            raise OSError(failure)
        begin_writes(worker, [Region("DMA", (address.base,), len(data))], permit=permit)
        calls.append(address.base)
        raise OSError(failure)

    with pytest.raises(OSError, match=failure), Batch(worker) as batch:
        current = Image(worker, [page], batch=batch, deferred=pool)
        cleanup = ExitStack()
        batch.callback(cleanup.close)
        hold = Reservation(worker, [pool], publications=1)
        cleanup.callback(hold.close)
        pending = PoolUpload(SimpleNamespace(base=128), bytes(320), current, hold, batch, cleanup)
        activate_batch(batch, [current])
        if failure == "SRAM":
            raise OSError(failure)
        pending.publish(worker, copy)
    with pytest.raises(ValueError, match="generation"):
        current.require(worker, 0)
    if failure == "after DMA":
        assert calls == [128]
        with pytest.raises(ValueError, match="generation"):
            old.require(worker, 0)
    else:
        assert not calls
        old.require(worker, 0)
    preflight(worker, [page, pool])


def test_stable_packed_inputs_keep_padding_and_exclude_written_slices():
    packed = Region("packed", (128,), 96)
    writes = (Region("payload", (128,), 32), Region("projection", (176,), 16))
    assert stable_parts([packed], writes) == (Region("packed", (160,), 16), Region("packed", (192,), 32))
    worker = Owner()
    current = Image(worker, stable_parts([packed], writes))
    begin_writes(worker, writes)
    current.require(worker, 0)
    begin_writes(worker, [Region("tail", (223,), 1)])
    with pytest.raises(ValueError, match="generation"):
        current.require(worker, 0)


def test_outer_upload_group_checks_the_final_byte_before_issuing_any_copy():
    worker = Owner()
    copies = []
    homes = [SimpleNamespace(identity=i, base=4096 * (i + 1), nbytes=4096) for i in range(4)]
    memories = [SimpleNamespace(get_base_addr=lambda *, memory, home=h: home) for h in homes]
    local = SimpleNamespace(identity=99, base=16, nbytes=1024)
    remote = Region("last home", (homes[-1].base + 319,), 1)

    def record(owner, address, data):
        assert owner is worker
        begin_writes(owner, [Region("copy", (address.base,), len(data))])
        copies.append((address.base, len(data)))

    initial = Image(worker, [Region("WK", (16,), 1024)])
    first = Uploads(worker, memories, (0, 1, 2, 3))
    first.add(record, local, bytes(1024))
    last = Uploads(worker, memories, (0, 1, 2, 3))
    last.add(record, homes[0], bytes(320))
    with reservation(worker, [remote]), pytest.raises(ValueError, match="retained"):
        initialize_all([first, last])
    assert not copies
    initial.require(worker, 0)
    initialize_all([first, last])
    assert copies == [(16, 1024), (4096, 320)]
    with pytest.raises(ValueError, match="generation"):
        initial.require(worker, 0)
    first.verify()
    last.verify()
    begin_writes(worker, [remote])
    with pytest.raises(ValueError, match="generation"):
        last.verify()
    first.verify()


def test_completed_source_is_distinct_from_a_live_destination_prefix():
    worker = Owner()
    source = SimpleNamespace(identity=0, base=0, nbytes=64)
    data = SimpleNamespace(identity=1, base=256, nbytes=64)
    plan = Uploads(worker, (), ())
    ep = SimpleNamespace(address=source, nbytes=64)
    plan.borrow((ep, ep))
    plan.add(lambda *_: None, data, bytes(64))
    plan.overwrite((Region("delivery", (256,), 16),))
    plan.initialize()
    begin_writes(worker, [Region("live rows", (256,), 16)])
    plan.verify()
    with ExitStack() as readers:
        plan.image.retain(worker, readers)
        for offset in (0, 63, 272, 319):
            with pytest.raises(ValueError, match="reader"):
                preflight(worker, [Region("byte", (offset,), 1)])
        preflight(worker, [Region("adjacent", (64,), 1)])
    begin_writes(worker, [Region("new source", (63,), 1)])
    with pytest.raises(ValueError, match="generation"):
        plan.verify()


def test_partial_copy_discards_only_the_possibly_touched_prefix():
    worker = Owner()
    targets = [Region("field", (i * 256,), 128) for i in range(4)]
    original = [Image(worker, [part]) for part in targets]
    seen = []

    def copy(owner, location, payload):
        assert owner is worker
        begin_writes(owner, [Region("issued", (location.base,), len(payload))])
        seen.append(location.base)
        if len(seen) == 3:
            raise OSError("third upload")

    stages = [Uploads(worker, (), ()) for _ in range(2)]
    for i, target in enumerate(targets):
        address = SimpleNamespace(identity=i, base=target.starts[0], nbytes=128)
        stages[i // 2].add(copy, address, bytes(128))
    with pytest.raises(OSError, match="third upload"):
        initialize_all(stages)
    assert seen == [0, 256, 512]
    for stage in stages:
        with pytest.raises(ValueError, match="not initialized"):
            stage.verify()
    for before in original[:3]:
        with pytest.raises(ValueError, match="generation"):
            before.require(worker, 0)
    original[3].require(worker, 0)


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


def _layer_capture(child=0, active=2, query_kernel=17) -> tuple[dict, dict, dict]:
    """Four-PE launch rows and direct task edges from the 22/436 and 21/428 dispatches."""
    full = tuple(range(30))
    dense, kv = full[:20], full[20:]
    query = (0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17)
    orders = {
        201: dense,
        229: dense + kv,
        18: kv,
        20: kv[:8],
        61: dense,
        131: dense,
        1: dense,
        14: dense,
        226: query + (2, 5, 11, 14),
        17: query,
        "qb": query,
        216: full,
        221: full,
        "post": (0, 3) if active == 2 else full[:active],
        138: full,
        134: tuple(core for core in full if core % 3 != 2),
        26: query,
        101: dense,
        234: dense,
        238: full,
        244: full,
    }
    edges = [
        (201, 229),
        (229, 18),
        (18, 20),
        (229, 61),
        (201, 61),
        (201, 131),
        (61, 131),
        (229, 1),
        (131, 1),
        (1, 14),
        (14, 226),
        (226, 17),
        (226, "qb"),
        (17, "qb"),
        (18, 216),
        (20, 216),
        (131, 216),
        (226, 216),
        (17, 216),
        ("qb", 216),
        (20, 221),
        (216, 221),
        (131, "post"),
        ("qb", "post"),
        (216, "post"),
        (221, "post"),
        ("post", 138),
        (216, 134),
        (221, 134),
        (138, 134),
        (138, 26),
        (134, 26),
        (138, 101),
        (26, 101),
        (101, 234),
        (138, 238),
        (134, 238),
        (234, 238),
        (238, 244),
    ]
    if child == 0:
        orders[132] = dense[:8]
        edges.extend([(61, 132), ("post", 132), (132, 138)])
        if not set(orders[132]) <= set(orders["post"]):
            edges.append((221, 132))
    else:
        edges.append((61, 138))
    if active < 30:
        edges.append((221, 138))
    ids = {role: str(2**56 - 3 * i) for i, role in enumerate(orders)}
    kernels = {17: query_kernel, "qb": 130, "post": 130}
    tasks = [
        dict(kernel_ids=[-1, kernels.get(role, role), -1], block_num=len(row), task_id=ids[role])
        for role, row in reversed(orders.items())
    ]
    links = [dict(pred=ids[a], succ=ids[b], source="explicit") for a, b in reversed(edges)]
    return dict(runtime="host_build_graph", tasks=tasks, edges=links), ids, orders


def _link(graph, ids, source, target):
    (edge,) = [e for e in graph["edges"] if (e["pred"], e["succ"]) == (ids[source], ids[target])]
    return edge


@pytest.mark.parametrize("child", range(4))
@pytest.mark.parametrize("active", [1, 2, 16, 30])
def test_layer_roles(child, active):
    layer, ids, orders = _layer_capture(child, active, 137 if child % 2 else 17)
    assert len(layer["tasks"]) == (21 if child else 22)
    assert sum(t["block_num"] for t in layer["tasks"]) == (426 if child else 434) + active
    assert assert_layer_graph(layer, child, active) == ids
    assert assert_layer_graph(layer, child, active, orders=orders) == ids


@pytest.mark.parametrize("mutation", ["missing", "reverse", "foreign", "k", "post", "alias", "duplicate", "extra_qb"])
def test_layer_depgen_join(mutation):
    layer, ids, _ = _layer_capture()
    assert assert_layer_graph(layer, 0, 2) == ids
    links = layer["edges"]
    pair = _link(layer, ids, 138, 134)
    if mutation == "missing":
        links.remove(pair)
    elif mutation == "reverse":
        pair.update(pred=ids[134], succ=ids[138])
    elif mutation == "foreign":
        links[0]["pred"] = "unobserved"
    elif mutation == "k":
        _link(layer, ids, 132, 138)["source"] = "implicit"
    elif mutation == "post":
        next(t for t in layer["tasks"] if t["task_id"] == ids["post"])["block_num"] = 3
    elif mutation == "alias":
        layer["tasks"][1]["task_id"] = int(layer["tasks"][2]["task_id"])
    elif mutation == "duplicate":
        links.append(links[0].copy())
    else:
        layer["tasks"].append(dict(task_id="third", block_num=16, kernel_ids=[130]))
    with pytest.raises(AssertionError):
        assert_layer_graph(layer, 0, 2)


@pytest.mark.parametrize("kind", ["explicit", "tensormap"])
@pytest.mark.parametrize(
    "source,target", [(1, 20), (20, 1), (17, 18), (18, 14), (20, "qb"), (61, 18), (244, 238), (101, 101)]
)
def test_layer_rejects_branch_serialization_and_cycles(source, target, kind):
    layer, ids, _ = _layer_capture()
    assert assert_layer_graph(layer, 0, 2) == ids
    layer["edges"].append(dict(pred=ids[source], succ=ids[target], source=kind))
    message = "contains a cycle" if source in (244, 101) else "unexpected ancestor path"
    with pytest.raises(AssertionError, match=message):
        assert_layer_graph(layer, 0, 2)


def test_key_does_not_delay_index_weights():
    layer, ids, _ = _layer_capture()
    for source in (221, "post"):
        layer["edges"].remove(_link(layer, ids, source, 132))
    layer["edges"].append(dict(pred=ids[132], succ=ids[131], source="explicit"))
    with pytest.raises(AssertionError, match="Key blocks Index Weights"):
        assert_layer_graph(layer, 0, 2)


def test_layer_requires_both_k130_calls():
    layer, ids, _ = _layer_capture()
    assert assert_layer_graph(layer, 0, 2) == ids
    layer["tasks"] = [t for t in layer["tasks"] if t["task_id"] != ids["post"]]
    layer["edges"] = [e for e in layer["edges"] if ids["post"] not in (e["pred"], e["succ"])]
    with pytest.raises(AssertionError, match="expected two distinct K130 tasks"):
        assert_layer_graph(layer, 0, 2)


@pytest.mark.parametrize("source,target", [("qb", 216), (216, "post")])
def test_k130_visibility_when_both_calls_have_sixteen_blocks(source, target):
    layer, ids, _ = _layer_capture(active=16)
    assert assert_layer_graph(layer, 0, 16) == ids
    _link(layer, ids, source, target)["source"] = "tensormap"
    with pytest.raises(AssertionError, match="QB and Post must be ordered"):
        assert_layer_graph(layer, 0, 16)


@pytest.mark.parametrize(
    "source,target",
    [
        (216, 221),
        (221, 138),
        (221, "post"),
        (131, "post"),
        ("qb", "post"),
        (226, "qb"),
        (131, 216),
        (17, 216),
        (216, 134),
        (221, 134),
        (138, 26),
        (138, 101),
        (134, 238),
        (138, 238),
    ],
)
@pytest.mark.parametrize("mutation", ["missing", "tensormap"])
def test_layer_requires_direct_explicit_producers(source, target, mutation):
    layer, ids, orders = _layer_capture(child=1)
    assert assert_layer_graph(layer, 1, 2, orders=orders) == ids
    edge = _link(layer, ids, source, target)
    if mutation == "missing":
        layer["edges"].remove(edge)
    else:
        edge["source"] = "tensormap"
    with pytest.raises(AssertionError, match=f"missing layer dependency {source} -> {target}"):
        assert_layer_graph(layer, 1, 2, orders=orders)


def test_wo_input_barrier_covers_all_attention_producers():
    devices = (2, 0, 3, 1)
    orders = {device: _layer_capture(child, 30)[2] for child, device in enumerate(devices)}
    binding = SimpleNamespace(
        device_ids=devices, bindings=SimpleNamespace(records={}), scan_audit={"scan_rounds": [0] * 8}
    )
    groups = _layer_groups(binding, orders)
    assert [key for key in groups if key[0] == 26] == [(26, device, 0) for device in devices]
    for device in devices:
        members, rounds = groups[26, device, 0]
        assert rounds == 1 and len(members) == 16 * 4
        assert members == {(device, core, pe) for core in orders[device][26] for pe in range(4)}


def test_layer_reuse_follows_core_intersections():
    layer, ids, orders = _layer_capture()
    assert assert_layer_graph(layer, 0, 2, orders=orders) == ids
    # All sixteen head owners follow attention. Two are outside the WO reduction.
    orders[26] = orders[134][:16]
    with pytest.raises(AssertionError, match="missing layer dependency 26 -> 238"):
        assert_layer_graph(layer, 0, 2, orders=orders)
    layer["edges"].append(dict(pred=ids[26], succ=ids[238], source="explicit"))
    with pytest.raises(AssertionError, match="unexpected layer dependency 138 -> 26"):
        assert_layer_graph(layer, 0, 2, orders=orders)
    layer["edges"].remove(_link(layer, ids, 138, 26))
    assert assert_layer_graph(layer, 0, 2, orders=orders) == ids
    orders[26] = (orders[26][1], *orders[26][1:])
    with pytest.raises(AssertionError, match="invalid physical Core row for 26"):
        assert_layer_graph(layer, 0, 2, orders=orders)


@pytest.mark.parametrize("replay", [False, True])
def test_layer_invocation_checks_every_dispatch_without_barrier_capture(tmp_path, replay):
    devices = (3, 1, 0, 2)
    path = tmp_path / ("capture-replay" if replay else "capture-layer")
    previous, current = object(), object()
    worker = object()
    run = 2 if replay else 1
    graphs = [_layer_capture(child, 30) for child in range(4)]
    for child, (layer, _, _) in enumerate(graphs):
        folder = path / f"rank{child}" / f"d{run - 1}"
        folder.mkdir(parents=True)
        identity = dict(
            owner_instance_id="owner",
            run_id=run,
            callable_digest="layer",
            chip_rank=child,
            group_index=child,
            group_size=4,
            endpoint_dispatch_id=run,
            local_capture_index=run - 1,
            task_slot=3,
            pipeline_slot=1,
            pipeline_generation=run,
        )
        (folder / "dispatch_identity.json").write_text(json.dumps(identity))
        (folder / "wse_sram.json").write_text(json.dumps(dict(device_id=devices[child])))
        (folder / "deps.json").write_text(json.dumps(layer))

    def rows(role):
        return [orders[role] for _, _, orders in graphs]

    sites = {
        (30 * child + block, 14): SimpleNamespace(child=child, core=core)
        for child, row in enumerate(rows("post"))
        for block, core in enumerate(row)
    }
    arguments = [f"operands-{child}" for child in range(4)]
    binding = SimpleNamespace(
        worker=worker,
        device_ids=devices,
        calls=SimpleNamespace(completed=(previous, current) if replay else (current,)),
        scan_audit=dict(argument_hashes=arguments, scan_rows=rows(138), attention_rows=rows(134)),
        bindings=SimpleNamespace(records={}),
        scan_producer=SimpleNamespace(index=SimpleNamespace(scan_inputs=dict(scan_q=sites))),
        stages=dict(
            front=dict(hc=dict(cores=rows(201)), qkv=dict(kv_cores=rows(18), query_cores=rows(17)), qr_cores=rows(226)),
            key=SimpleNamespace(cores=graphs[0][2][132]),
            wo_input=dict(cores=[tuple(row) + tuple(k for k in range(30) if k not in row) for row in rows(26)]),
            wo_projection=dict(cores=rows(101)),
            hc_ffn=dict(cores=rows(234)),
            gate=dict(owners=range(120)),
            ffn=dict(owners=range(120)),
        ),
    )
    events = [
        dict(
            op="submit",
            owner_instance_id="owner",
            run_id=run,
            start_ns=2,
            end_ns=5,
            worker=id(worker),
            handle=id(current),
        ),
        dict(
            op="submit_next_level_group",
            workers=list(range(4)),
            arguments=arguments,
            callable_digest="layer",
            start_ns=3,
            end_ns=4,
        ),
        dict(op="wait", handle=id(current), finalized=True, start_ns=6),
    ]
    actual = invocation(binding, path, events)
    assert [(row["device"], row["tasks"]) for row in actual] == [(devices[i], g[1]) for i, g in enumerate(graphs)]
    layer, ids, _ = graphs[3]
    layer["edges"].append(dict(pred=ids[20], succ=ids[1], source="tensormap"))
    (path / "rank3" / f"d{run - 1}" / "deps.json").write_text(json.dumps(layer))
    with pytest.raises(AssertionError, match="unexpected ancestor path"):
        invocation(binding, path, events)


@pytest.mark.parametrize("mutation", ["reader", "old", "already", "targets"])
def test_replay_update_authority(mutation):
    from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as regions  # noqa: PLC0415

    worker = Owner()
    fields = (regions.Region("main", (4096, 8192), 128), regions.Region("index", (12288,), 128))
    pairs = []
    for field in fields:
        holder = regions.Reservation(worker, (field,), publications=1)
        image = regions.Image(worker, (field,))
        with holder.writer((field,)) as permit:
            issued = regions.begin_writes(worker, (field,), permit=permit, update=(image, 0))
            regions.written(permit, issued)
            image.complete(worker, revision=0)
        pairs.append((holder, image, 1))
    owner, last, _ = pairs[-1]
    with ExitStack() as cleanup:
        if mutation == "reader":
            last.retain(worker, cleanup)
        if mutation == "old":
            pairs[-1] = (owner, last, 0)
        if mutation in ("old", "reader"):
            with pytest.raises(ValueError, match="latest unborrowed"):
                regions.renew_updates(worker, pairs)
            assert all(h.remaining == 0 for h, _, _ in pairs)
        else:
            regions.renew_updates(worker, pairs)
            assert all(h.remaining == 1 for h, _, _ in pairs)
            if mutation == "already":
                with pytest.raises(ValueError, match="latest unborrowed"):
                    regions.renew_updates(worker, pairs)
            else:
                partial = regions.Region("wrong", (12288,), 64)
                with pytest.raises(ValueError, match="same ordered"), owner.writer((partial,)):
                    pytest.fail("unauthorized replay reached the writer")
    for holder, image, _ in pairs:
        holder.close()
        image.close()


@pytest.mark.parametrize("bit", [13, 14, 15, 16, 35, 36, 63])
def test_c2_rank_mask(bit):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.observations import _rank_words  # noqa: PLC0415

    ranks = tuple(range(0, 80, 4))
    words = [sum(r << (7 * i) for i, r in enumerate(ranks[start : start + 9])) for start in (0, 9, 18)]
    words[2] |= 60 << 16
    _rank_words(words, ranks, 60)
    words[2] ^= 1 << bit
    with pytest.raises(AssertionError, match="writer mask"):
        _rank_words(words, ranks, 60)
