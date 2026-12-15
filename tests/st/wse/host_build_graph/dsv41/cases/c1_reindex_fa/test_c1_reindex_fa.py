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
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, bf16_fma
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import ordered_ids, rounding_recheck_sample
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.c1_reindex_fa.kernels.orchestration.deploy import deploy
from tests.st.wse.host_build_graph.dsv41.operators.c1_reindex_fa.program import build_program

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
        return np.frombuffer(host.shm.buf, dtype=dtype).copy().reshape(shape)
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
    np.testing.assert_array_equal(ordered_ids(scores, positions, 512, threshold_last=True), np.r_[0:511, 512])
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


@pytest.mark.parametrize("case", application.cases)
def test_c1_reindex_fa(case, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    if case == "score_rounding_top512":
        check_cann_bf16_fma_midpoints()
        check_c1_reindex_cutoff_matches_qsli_bf16_fma()
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = build_program(tmp_path / "build", pto_isa_root=None)
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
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
            if case == "fixed_batch":
                with monkeypatch.context() as guard:
                    guard.setattr(worker, "copy_to", reject_write)
                    for bad in (
                        dict(query=inputs["query"][..., :-1]),
                        dict(weight=inputs["weight"][:, :-1]),
                        dict(combined=inputs["combined"][:, :-1]),
                        dict(start=256, blocks=[[16]] * 8),
                    ):
                        with pytest.raises(ValueError):
                            deploy(worker, dict(inputs, **bad), device_ids=devices)

            deployment = deploy(worker, inputs, device_ids=devices)
            handles = program.register(worker, deployment)
            evidence = []
            previous = None
            for generation in range(2):
                config = CallConfig()
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    deployment.launch(orch, handles, config)

                worker.submit(launch).wait(timeout=1800)
                evidence.append(deployment.verify(worker))
                attention = {}
                for i, group in enumerate(FA_GROUPS):
                    token, half = divmod(i, 2)
                    bits = read(worker, deployment.output_addresses[token, half], (32, 512), "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                views["selected_positions"] = {
                    owner: read(worker, endpoint.address, (1, 513), "<i4")
                    for owner, endpoint in deployment.selected.items()
                }
                replicas = deployment.outputs["selection_fa"]
                assert len(replicas) == 80
                copies = {}
                for (token, half, lane), endpoint in replicas.items():
                    owner = FA_GROUPS[2 * token + half][lane]
                    assert (endpoint.child, endpoint.core) == divmod(owner, 30)
                    copies[owner] = read(worker, endpoint.address, (1, 513), "<i4")
                    np.testing.assert_array_equal(copies[owner], views["selected_positions"][FA_GROUPS[2 * token][0]])
                evidence[-1]["selection_replicas"] = len(copies)
                if inputs["observe_selection_fa"]:
                    views["selection_fa"] = {owner: row.view("u1") for owner, row in copies.items()}
                if previous is not None:
                    for name, fields in views.items():
                        for owner, value in fields.items():
                            np.testing.assert_array_equal(value, previous[name][owner])
                previous = views.copy()
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence), indent=2) + "\n"
            )
            if case == "fixed_batch":
                # A resident page may not overlap the Scan metadata, even before the first task starts.
                pages = {key: fields["pages"] for key, fields in deployment.fetch.endpoints.items()}
                arena = (
                    worker.device_memory(worker_id=0).get_base_addr(coreid=0)
                    + deployment.scan_args[0].tensor(0).byte_offset
                )
                pages[0, 0, 0] = Endpoint(arena, pages[0, 0, 0].nbytes, 0, 0, devices[0])
                original = read(worker, arena, (1,), "<u4")
                with pytest.raises(ValueError, match="overlaps writable"):
                    deploy(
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
