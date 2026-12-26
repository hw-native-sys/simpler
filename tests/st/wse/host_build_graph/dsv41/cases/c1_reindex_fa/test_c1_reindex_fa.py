# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import json
import struct
from dataclasses import replace

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, bf16_fma
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import ordered_ids, rounding_recheck_sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import result as attention_reference
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    check_cache_readers,
    check_groups,
    scan_roles,
    verify_scan_sources,
)
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import (
    check_reuse,
    check_scan_headers,
    invoke,
    measure_initialization,
    poison_records,
)
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import bind_index_cache
from tests.st.wse.host_build_graph.dsv41.common.deployment import COLUMNS, CORES, FA_GROUPS, LI_GROUPS, RETICLES, ROWS
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span, retained_intervals
from tests.st.wse.host_build_graph.dsv41.common.host_binding import same_span
from tests.st.wse.host_build_graph.dsv41.common.index_scan_inputs import SELECTION
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import (
    build_reindex,
    launch_reindex,
    prepare_reindex,
)
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.reuse import check_pages
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application
from .golden import compute_scores, logical_inputs, make_inputs

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, address, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    host = worker.create_buffer(count)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.host_view(), dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


def check_cann_bf16_fma_midpoints():
    # CANNBot QLI midpoint witnesses, including an addend lost in FP64.
    lhs = [7971459301376.0, 7971459301376.0, 1 + 3 / 128]
    rhs = [-0.6875, -0.6875, 1.5]
    acc = [1120.0, -1120.0, 2.0**-100]
    expected = [-5463198400512.0, -5497558138880.0, 1.5390625]
    np.testing.assert_array_equal(bf16_fma(lhs, rhs, acc), expected)


def check_c1_reindex_cutoff_matches_qsli_bf16_fma():
    fixture = rounding_recheck_sample()
    logical = dict(
        fixture,
        query=fixture["query_codes"],
        weight=fixture["scan_weights"],
        combined=fixture["combined_k"],
        blocks=fixture["candidate_blocks"],
    )
    scores, positions = compute_scores(logical)[0]
    np.testing.assert_array_equal(scores[511:513], [1.0078125, 1.015625])
    np.testing.assert_array_equal(ordered_ids(scores, positions, 512), np.r_[0:511, 512])
    # Separate FP32 mul/add + BF16 rounding and pure FP32 sum both drop -2^-25 and pick 511.
    q = fixture["query_codes"].reshape(8, 32, 68)[0]
    dq = dequant(q[:, :64], q[:, 64:])
    rec = fixture["combined_k"]
    codes = rec[:, :512].reshape(-1, 64)[511:513]
    scales = rec[:, 512:].reshape(-1, 4)[511:513]
    qk = dequant(codes, scales) @ dq.T
    w = bf16(fixture["scan_weights"][0])
    sep = np.zeros(2, dtype=np.float32)
    for h in range(32):
        sc = bf16(qk[:, h])
        sep = np.where(sc > 0.0, bf16(np.float32(sep + np.float32(sc * w[h]))), sep)
    fp32 = (np.maximum(qk, np.float32(0.0)) @ w).astype(np.float32)
    assert sep[0] == sep[1]
    assert fp32[0] == fp32[1]


def _check_rounding_attention(views):
    """Build the complete cutoff and attention reference without reading the device selections."""
    inputs = make_inputs("score_rounding_top512")
    ids = [ordered_ids(values, positions, 512) for values, positions in compute_scores(logical_inputs(inputs))]
    reference = attention_reference(dict(inputs, ids=ids)).reshape(16, 32, 512)
    for group, selected in zip(LI_GROUPS, ids, strict=True):
        np.testing.assert_array_equal(selected, np.r_[0:511, 512])
        np.testing.assert_array_equal(views["selected_positions"][group[0]][0], np.r_[len(selected), selected])
    for group, expected in zip(FA_GROUPS, reference, strict=True):
        delta = views["attention"][group[0]].astype("f8") - expected
        assert np.isfinite(delta).all()
        assert (np.abs(delta) <= 0.002 + 0.016 * np.abs(expected)).all()
        assert np.linalg.norm(delta) <= 0.008 * np.linalg.norm(expected.astype("f8"))
    return dict(output="attention", check="cpu_ordered_ids", elements=reference.size)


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


def _joint_preflight(worker, inputs, devices, monkeypatch, reject_write):
    offsets = dict(
        split_k=72 << 20, split_s=73 << 20, combined_k=74 << 20, split_pages=75 << 20, combined_pages=76 << 20
    )
    pool = bind_index_cache(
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
    old = read(worker, pool["split_pages"]["addresses"][0], words.shape, "<u4")
    assert len(words) > 1 and not np.array_equal(words, np.roll(words, 1))
    base = set(worker._fixed_allocations)
    with monkeypatch.context() as guard:
        guard.setattr(Worker, "copy_to", reject_write)
        original = pool["split_k"]
        other_worker = dict(original, image=replace(original["image"], worker=object()))
        for bad, diagnostic in (
            (dict(pool, split_k=other_worker), "another Worker"),
            (dict(pool, split_table=np.roll(words, 1)), "page table"),
        ):
            with pytest.raises(ValueError, match=diagnostic):
                prepare_reindex(worker, dict(inputs, index_cache=bad), device_ids=devices)
            assert set(worker._fixed_allocations) == base
    # A new, legitimate initializer on this same Worker supersedes the old
    # image even though all addresses, logical owners and pages are identical.
    original_pool = pool
    altered = dict(inputs["read_only_cache"], combined_k=inputs["combined"])
    altered["split_k"] = altered["split_k"].copy()
    altered["split_k"][23, 15] ^= np.uint8(1)
    pool = bind_index_cache(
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
        guard.setattr(Worker, "copy_to", reject_write)
        with pytest.raises(ValueError, match="generation"):
            prepare_reindex(worker, dict(inputs, index_cache=original_pool), device_ids=devices)
        assert set(worker._fixed_allocations) == base
    replacement, _ = prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
    replacement.batch.close()
    assert set(worker._fixed_allocations) == base
    pool = bind_index_cache(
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
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    for failure in ("pool", "workspace"):
        copies = []

        def interrupt(_worker, dst, src, **kwargs):
            target = "pool" if dst.identity == gm.identity else "workspace"
            if target == failure and (failure == "pool" or len(copies) == 2):
                raise OSError(f"injected attention {failure}")
            copies.append(target)
            return upload(dst, src, **kwargs)

        with monkeypatch.context() as guard:
            guard.setattr(Worker, "copy_to", interrupt)
            with pytest.raises(OSError, match=f"injected attention {failure}"):
                prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
        assert set(copies) == {"workspace"} and (len(copies) == 2 if failure == "workspace" else len(copies) > 2)
        assert set(worker._fixed_allocations) == base
    np.testing.assert_array_equal(read(worker, pool["split_pages"]["addresses"][0], words.shape, "<u4"), old)
    scan, bound = prepare_reindex(worker, dict(inputs, index_cache=pool), device_ids=devices)
    assert bound["source"].published and bound["source"].upload is None
    scan.batch.close()
    assert set(worker._fixed_allocations) == base


def _sram_usage(worker, scan):
    """Measure live intervals after joint Scan and FA preparation, including fixed outputs."""
    spans = list(retained_intervals(worker))
    spans.extend((ep.address.base, ep.address.base + ep.nbytes) for ep in scan.arenas.values())
    with worker._fixed_memory_lock:
        windows = dict(worker._fixed_sram_windows)
        by_id = {window.identity: window.base for window in windows.values()}
        for _, origin, offset, size in worker._fixed_allocations.values():
            if origin in by_id:
                start = by_id[origin] + offset
                spans.append((start, start + size))
        for origin, offset, size in worker._fixed_input_ranges:
            if origin in by_id:
                start = by_id[origin] + offset
                spans.append((start, start + size))
    spans.sort()
    usage = []
    for (device, core), window in windows.items():
        cursor = window.base
        end = cursor + window.nbytes
        used = largest = 0
        for a, b in spans:
            if b <= cursor or a >= end:
                continue
            largest = max(largest, a - cursor)
            used += min(end, b) - max(cursor, a)
            cursor = min(end, b)
        usage.append(
            dict(device=device, core=core, capacity=window.nbytes, used=used, largest_gap=max(largest, end - cursor))
        )
    return usage


def _check_rescan_resources(worker, scan, args, start, ratio):
    """Check every admissible header length against the actual sender capacity and directory."""
    active = 0
    absent = 0xFFFFFFFF
    for token in range(8):
        visible = (start + token + 1) // ratio
        limit = min(2048, (visible + 7) // 8)
        root = scan.arenas[token, 0]
        meta = read(worker, root.address, (32,), "<u4")
        assert int(meta[20]) == 14 and int(meta[27]) == min(visible, 15 * 512)
        packets = read(worker, root.address + int(meta[19]), (14 * 40,), "u1")
        for stripe in range(15):
            arena = scan.arenas[token, stripe]
            words = read(worker, arena.address, (32,), "<u4")
            blocks = max(n * (stripe + 1) // 15 - n * stripe // 15 for n in range(limit + 1))
            rows = min(visible, 8 * blocks)
            take = min(512, rows)
            assert tuple(words[6:8]) == (rows, take) and bool(words[2] & 1) == bool(rows)
            assert bool(words[25]) == bool(rows or stripe == 0)
            if rows:
                active += 1
            else:
                assert all(int(words[i]) == absent for i in range(13, 19))
                child, offset = token // 2, 6 * (15 * (token % 2) + stripe)
                for i, size in enumerate((1, 2, 4), 1):
                    assert native_span(scan.task_args[child].tensor(offset + i)) == (arena.address.base, size)
                if stripe:
                    assert int(words[24]) == absent
                    assert arena.nbytes == 128 + 80 * (stripe < 10)
            if stripe:
                address = arena.address.base + (int(words[15]) if rows else 0)
                if rows:
                    assert int(words[16]) == int(words[15]) + 4 * take
                assert struct.unpack_from("<QQQIIII", packets, 40 * (stripe - 1)) == (
                    address,
                    0,
                    6 * take if rows else 16,
                    arena.device_id,
                    arena.core,
                    1,
                    0,
                )
    assert verify_scan_sources(worker, scan) == 2 * active


def _rescan(worker, deployment, attention, handle, config, inputs):
    assert len(deployment.fixed_writes) == 80
    deployment.validate()
    attention.validate()
    poison_records(worker, attention, upload)
    args = invoke(
        worker,
        lambda: launch_reindex(worker, handle, deployment, attention, config),
        config,
        deployment.device_ids,
        (138, 134),
        timeout=1800,
    )
    roles = scan_roles(worker, deployment)
    _check_rescan_resources(worker, deployment, args, inputs["start"], inputs["ratio"])
    assert roles["launched_scan_cores_per_device"] == [30] * 4
    _check_summaries(roles["scan_roles"], inputs["cand_pool"], inputs["start"], inputs["ratio"])
    if "scope_owners" not in inputs and "index_cache" not in inputs:
        rows = {(r["device"], r["core"]): r["rows"] for r in roles["scan_roles"]}
        sites = {(k.device, k.core) for k, _ in deployment.cache_sources.values()}
        assert len(sites) == 8
        assert sorted(rows[x] for x in sites) == sorted(rows.values())[-8:]
        for key, (source, _) in deployment.cache_sources.items():
            reader = deployment.arenas[key]
            if (reader.device_id, reader.core) in sites:
                assert (source.device, source.core) == (reader.device_id, reader.core)
    regions = {
        source.base: (source.address, source.nbytes) for pair in deployment.cache_sources.values() for source in pair
    }
    assert len(regions) == 16
    check_cache_readers(worker, regions.values())
    return roles, args


def _check_summaries(roles, headers, start, ratio):
    for token, ids in enumerate(headers):
        visible = (start + token + 1) // ratio
        members = sorted((r for r in roles if r["token"] == token), key=lambda r: r["stripe"])
        counts = [0] * 15
        for i, block in enumerate(ids):
            counts[((i + 1) * 15 - 1) // len(ids)] += min(8, visible - 8 * int(block))
        assert [r["rows"] for r in members] == counts
        assert [r["summary_sender"] for r in members] == [False, *map(bool, counts[1:])]
        assert [r["summary_receiver"] for r in members] == [any(counts[1:]), *([False] * 14)]
        assert members[0]["summary_received_bytes"] == sum(6 * min(512, n) for n in counts[1:])
        assert members[0]["summary_entries"] == (14 if visible else 0)
        assert all(r["gather_barrier"] == bool(visible) and r["selection_barrier"] for r in members)
        assert sum(r["selection_bytes"] for r in members) == 9 * 4 * (1 + min(512, visible))


def _reject_aliases(worker, deployment, attended, records, inputs, devices, monkeypatch, reject_write):
    # Scan cannot overwrite a live page while publishing a C1 selection.
    size = 4 * len(inputs["table"])
    pages = {
        key: Endpoint(
            worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core) + (78 << 20),
            size,
            ep.child,
            ep.core,
            ep.device_id,
        )
        for key, ep in deployment.outputs["selection_fa"].items()
    }
    metadata = deployment.arenas[0, 0].slice(0, 128)
    checked = dict(inputs, page_bindings=pages, page_count=len(inputs["table"]))
    check_pages(worker, checked, devices, writes=(("Scan metadata", metadata),))
    pages[0, 0, 0] = metadata.slice(0, size)
    control = read(worker, metadata.address, (32,), "<u4")
    with monkeypatch.context() as guard:
        guard.setattr(Worker, "copy_to", reject_write)
        with pytest.raises(ValueError, match="overlaps writable"):
            check_pages(worker, checked, devices, writes=(("Scan metadata", metadata),))
    np.testing.assert_array_equal(read(worker, metadata.address, (32,), "<u4"), control)
    arena = records[0].address
    pages[0, 0, 0] = Endpoint(arena, pages[0, 0, 0].nbytes, 0, 0, devices[0])
    original = read(worker, arena, (1,), "<u4")
    with pytest.raises(ValueError, match="overlaps writable"):
        prepare_reindex(
            worker,
            dict(inputs, start=inputs["start"] + 1, page_bindings=pages, page_count=len(inputs["table"])),
            device_ids=devices,
        )
    np.testing.assert_array_equal(read(worker, arena, (1,), "<u4"), original)
    deployment.validate()
    attended.validate()


@pytest.mark.parametrize(
    "case, remap",
    [pytest.param(name, False, id=name) for name in application.cases]
    + [pytest.param("fixed_batch", True, id="remapped")],
)
def test_c1_reindex_fa(request, case, remap, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    if case == "score_rounding_top512":
        check_cann_bf16_fma_midpoints()
        check_c1_reindex_cutoff_matches_qsli_bf16_fma()
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    views = {}
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def reject_write(*args, **kwargs):
            pytest.fail("invalid Reindex inputs reached a device write")

        def run(inputs):
            inputs = split_scan_inputs(inputs, shift_pages=case == "history_128k")
            split = inputs["read_only_cache"]
            if case == "history_513" and not remap:
                _joint_preflight(worker, inputs, devices, monkeypatch, reject_write)
            if case == "fixed_batch" and not remap:
                with monkeypatch.context() as guard:
                    guard.setattr(Worker, "copy_to", reject_write)
                    for bad in (
                        dict(query_codes=inputs["query_codes"][..., :-1]),
                        dict(scan_weights=inputs["scan_weights"][:, :-1]),
                        dict(read_only_cache=dict(split, split_k=split["split_k"][:, :-1])),
                        dict(start=256, cand_pool=[[16]] * 8),
                    ):
                        with pytest.raises(ValueError):
                            prepare_reindex(worker, dict(inputs, **bad), device_ids=devices)

            per_device = ROWS * COLUMNS
            owners = range(CORES)
            if remap:
                owners = tuple(30 * c + (29 - 7 * b + c) % 30 for c in range(4) for b in range(30))
                inputs = dict(inputs, scope_owners=owners)
            elif case == "history_513":
                owners = tuple(
                    child * per_device + core for child in range(RETICLES) for core in reversed(range(per_device))
                )
                inputs = dict(inputs, scope_owners=owners)
            with measure_initialization(tmp_path / "preparation", pool=True) as prepared:
                deployment, attended = prepare_reindex(worker, inputs, device_ids=devices)
            if case == "history_128k":
                usage = _sram_usage(worker, deployment)
                (tmp_path / "sram_usage.json").write_text(json.dumps(usage, indent=2))
                assert len(usage) == CORES and all(0 < row["used"] <= row["capacity"] for row in usage)
            check_scan_headers(worker, deployment, inputs, prepared, base=12 << 20)
            assert not deployment.output_addresses["candidate_blocks"]
            selected = deployment.outputs["selected_positions"]
            records = deployment.output_addresses["selected_positions"]
            assert set(selected) == {group[0] for group in LI_GROUPS}
            header_bytes = SELECTION * np.dtype("<i4").itemsize
            for owner, endpoint in records.items():
                assert selected[owner] == endpoint.tensor(shapes=(1, header_bytes), dtype=DataType.UINT8)
            handle = worker.register(build_reindex(tmp_path / "build", deployment))
            previous = None
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"run_{generation}")

                roles, submitted = _rescan(worker, deployment, attended, handle, config, inputs)
                (tmp_path / f"scan_roles_{generation}.json").write_text(json.dumps(roles, indent=2) + "\n")
                attention = {}
                for group, endpoint in zip(FA_GROUPS, attended.output_endpoints, strict=True):
                    bits = read(worker, endpoint.address, (32, 512), "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                views["selected_positions"] = {
                    owner: read(worker, endpoint.address, (1, 513), "<i4") for owner, endpoint in records.items()
                }
                rows = [views["selected_positions"][group[0]][0] for group in LI_GROUPS]
                ids = [row[1 : 1 + row[0]] for row in rows]
                check_reuse(worker, attended, submitted, inputs, ids, scan=deployment)
                replicas = deployment.outputs["selection_fa"]
                assert len(replicas) == 80
                copies = {}
                for (token, half, lane), endpoint in replicas.items():
                    assert same_span(endpoint, attended["endpoints"][token, half, lane]["selection"])
                    owner = FA_GROUPS[2 * token + half][lane]
                    assert (endpoint.child, endpoint.core) == divmod(owners[owner], per_device)
                    copies[owner] = read(worker, endpoint.address, (1, 513), "<i4")
                    np.testing.assert_array_equal(copies[owner], views["selected_positions"][FA_GROUPS[2 * token][0]])
                if inputs["observe_selection_fa"]:
                    views["selection_fa"] = {owner: row.view("u1") for owner, row in copies.items()}
                if previous is not None:
                    for name, fields in views.items():
                        for owner, value in fields.items():
                            np.testing.assert_array_equal(value, previous[name][owner])
                previous = views.copy()
            worker.unregister(handle)
            if case == "fixed_batch" and not remap:
                _reject_aliases(worker, deployment, attended, records, inputs, devices, monkeypatch, reject_write)
            deployment.batch.close()
            return views

        checks = []

        groups = {}

        def compare(actual, expected=None, *, final_check=None):
            name = next(name for name, fields in views.items() if fields is actual)
            if final_check is not None:
                groups.setdefault(final_check, []).append(name)
            else:
                stacked = np.stack([actual[owner] for owner in sorted(actual)])
                assert stacked.dtype == expected.dtype
                np.testing.assert_array_equal(stacked, expected)
                checks.append(dict(output=name, check="exact", elements=stacked.size))

        application.example(case, run, compare)
        checks.extend(check_groups(case, application.final_checks, groups, views))
        if case == "score_rounding_top512":
            checks.append(_check_rounding_attention(views))
        (tmp_path / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    finally:
        worker.close()
