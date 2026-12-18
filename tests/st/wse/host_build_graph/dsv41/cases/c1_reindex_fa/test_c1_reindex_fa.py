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

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, bf16_fma
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import ordered_ids, rounding_recheck_sample
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups
from tests.st.wse.host_build_graph.dsv41.common.deployment import COLUMNS, CORES, FA_GROUPS, LI_GROUPS, RETICLES, ROWS
from tests.st.wse.host_build_graph.dsv41.common.host_binding import same_span
from tests.st.wse.host_build_graph.dsv41.common.index_scan_inputs import SELECTION
from tests.st.wse.host_build_graph.dsv41.common.sparse_attn.fetch import build_program as build_fetch
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex.kernels.orchestration.deploy import (
    bind_indexed_attention,
)
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import build_program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application
from .golden import compute_scores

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
    program = build_program(tmp_path / "build")
    fetch_program = build_fetch(tmp_path / "fetch")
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
            if case == "fixed_batch" and not remap:
                with monkeypatch.context() as guard:
                    guard.setattr(worker, "copy_to", reject_write)
                    for bad in (
                        dict(query_codes=inputs["query_codes"][..., :-1]),
                        dict(scan_weights=inputs["scan_weights"][:, :-1]),
                        dict(read_only_cache=dict(split, split_k=split["split_k"][:, :-1])),
                        dict(start=256, cand_pool=[[16]] * 8),
                    ):
                        with pytest.raises(ValueError):
                            bind_indexed_attention(worker, dict(inputs, **bad), device_ids=devices)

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
            deployment, fetch = bind_indexed_attention(worker, inputs, device_ids=devices)
            assert not deployment.output_addresses["candidate_blocks"]
            selected = deployment.outputs["selected_positions"]
            records = deployment.output_addresses["selected_positions"]
            assert set(selected) == {group[0] for group in LI_GROUPS}
            header_bytes = SELECTION * np.dtype("<i4").itemsize
            for owner, endpoint in records.items():
                assert selected[owner] == endpoint.tensor(shapes=(1, header_bytes), dtype=DataType.UINT8)
            handles = program.register(worker, deployment)
            fetch_handles = fetch_program.register(worker, fetch)
            previous = None
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    ready = deployment.launch(orch, handles, config)
                    fetch.launch(orch, fetch_handles, config, dependencies=(ready,))

                worker.submit(launch).wait(timeout=1800)
                attention = {}
                for group, endpoint in zip(FA_GROUPS, fetch.output_endpoints, strict=True):
                    bits = read(worker, endpoint.address, (32, 512), "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                views["selected_positions"] = {
                    owner: read(worker, endpoint.address, (1, 513), "<i4") for owner, endpoint in records.items()
                }
                replicas = deployment.outputs["selection_fa"]
                assert len(replicas) == 80
                copies = {}
                for (token, half, lane), endpoint in replicas.items():
                    assert same_span(endpoint, fetch.endpoints[token, half, lane]["selection"])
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
            if case == "fixed_batch" and not remap:
                # A resident page may not overlap the Scan metadata, even before the first task starts.
                pages = {key: fields["pages"] for key, fields in fetch.endpoints.items()}
                arena = (
                    worker.device_memory(worker_id=0).get_base_addr(coreid=0)
                    + deployment.task_args[0].tensor(0).byte_offset
                )
                pages[0, 0, 0] = Endpoint(arena, pages[0, 0, 0].nbytes, 0, 0, devices[0])
                original = read(worker, arena, (1,), "<u4")
                with pytest.raises(ValueError, match="overlaps writable"):
                    bind_indexed_attention(
                        worker,
                        dict(inputs, start=inputs["start"] + 1, page_bindings=pages, page_count=len(inputs["table"])),
                        device_ids=devices,
                    )
                np.testing.assert_array_equal(read(worker, arena, (1,), "<u4"), original)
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
        (tmp_path / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    finally:
        worker.close()
