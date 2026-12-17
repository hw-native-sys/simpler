# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full retrieval cases on the original eight SRAM cache owners."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant, position_scores
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    check_cache_readers,
    check_retrieval_registration,
    verify_full_scan,
)
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import (
    check_candidate_segments,
    check_scan_args,
    check_scan_headers,
    invoke,
    measure_initialization,
)
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import bind_index_cache, bind_main_cache
from tests.st.wse.host_build_graph.dsv41.common.topology import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import build_program, launch, prepare
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application
from .golden import make_inputs

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, endpoint, *, bf16=False, shape=None):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        value = np.frombuffer(host.host_view(), dtype="<u2" if bf16 else "<i4").copy()
    finally:
        worker.release_buffer(host)
    if bf16:
        value = (value.astype("<u4") << 16).view("<f4")
    return value.reshape(shape) if shape else value


def _run_whole_operator(case, tmp_path, st_platform, st_device_ids, native_profile, *, chip_level, bound_cache=False):
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert st_platform == "wsesim" and len(devices) == 4
    program = build_program(tmp_path / "build", pto_isa_root=None)
    check_retrieval_registration(program)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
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

        def run(inputs):
            bound_inputs = inputs
            global_offset = 0
            if bound_cache:
                initial = inputs["read_only_cache"]
                # Prepare externally owned input state using the public cache contract.
                main = bind_main_cache(
                    worker,
                    initial["pool"],
                    inputs["table"],
                    owners=range(8),
                    offset=0,
                    page_offset=0x3000000,
                    device_ids=devices,
                )
                pages = bind_index_cache(
                    worker,
                    *inputs["history"][:2],
                    owners=range(8),
                    offsets=dict(
                        split_k=0x1000000,
                        split_s=0x2000000,
                        combined_k=0x2100000,
                        split_pages=0x3001000,
                        combined_pages=0x3002000,
                    ),
                    initial=initial,
                    device_ids=devices,
                )
                bound_inputs = dict(inputs, main_cache=main, index_cache=pages)
                global_offset = 0x100000000
                with pytest.raises(ValueError, match="page table"):
                    prepare(worker, dict(bound_inputs, start=131064), mode=RetrievalMode.C2, device_ids=devices)
            with measure_initialization(tmp_path / "preparation", pool=not bound_cache) as prepared:
                deployment = prepare(
                    worker, bound_inputs, mode=RetrievalMode.C2, device_ids=devices, global_offset=global_offset
                )
            check_scan_headers(worker, deployment, bound_inputs, prepared)
            replicas = deployment.outputs["selection_fa"]
            assert len(replicas) == 80
            assert not deployment.fixed_writes
            assert ("candidate_blocks" in deployment.outputs) == (inputs["ratio"] == 1)
            handle = worker.register(program)
            previous = {}
            evidence = []
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = chip_level
                config.output_prefix = str(tmp_path / f"run_{generation}")

                args = invoke(
                    worker, lambda: launch(worker, handle, deployment, config), config, devices, (138,), timeout=2400
                )
                for child, task in enumerate(args):
                    check_scan_args(deployment, child, task)
                evidence.append(verify_full_scan(worker, deployment))
                if inputs["ratio"] == 1:
                    check_candidate_segments(worker, deployment, require_moved=case == "ratio_one_history_16401")
                if case == "fixed_batch":
                    pool = deployment.outputs["compressed_pool"]
                    check_cache_readers(
                        worker,
                        (
                            (
                                worker.device_memory(worker_id=child).get_base_addr(memory="global")
                                + pool["global_offset"],
                                pool["nbytes"],
                            )
                            for child in range(4)
                        ),
                    )
                for name, endpoints in deployment.output_addresses.items():
                    if not endpoints or (name == "scan_scores" and not inputs.get("observe_scores")):
                        continue
                    is_bf16 = name in ("scan_weights", "scan_scores")
                    views[name] = {
                        owner: read(worker, endpoint, bf16=is_bf16, shape=(1, 32) if name == "scan_weights" else None)
                        for owner, endpoint in endpoints.items()
                    }
                for (token, half, lane), endpoint in replicas.items():
                    owner = LI_GROUPS[token][5 * half + lane]
                    assert (endpoint.child, endpoint.core) == divmod(owner, 30)
                    np.testing.assert_array_equal(
                        read(worker, endpoint), views["selected_positions"][LI_GROUPS[token][0]]
                    )
                if previous:
                    for name, fields in views.items():
                        for owner, value in fields.items():
                            np.testing.assert_array_equal(value, previous[name][owner])
                previous = {
                    name: {owner: value.copy() for owner, value in fields.items()} for name, fields in views.items()
                }
            worker.unregister(handle)
            deployment.batch.close()
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence), indent=2) + "\n"
            )
            return {name: np.stack([fields[owner] for owner in sorted(fields)]) for name, fields in views.items()}

        def compare(actual, expected=None, *, final_check=None):
            if final_check is not None:
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)
            else:
                np.testing.assert_array_equal(actual, expected)

        application.example(case, run, compare)
    finally:
        worker.close()


def check_c2_cutoff_scores_from_logical_inputs():
    inputs = make_inputs("score_rounding_top512")
    keys, scales = inputs["history"][-2:]
    cutoff_keys = dequant(keys[511:513], scales[511:513])
    for query, weights in zip(inputs["query_codes"], inputs["scan_weights"], strict=True):
        qk = cutoff_keys @ dequant(query[:, :64], query[:, 64:]).T
        np.testing.assert_array_equal(position_scores(qk, weights), [1.0078125, 1.015625])


@pytest.mark.parametrize("case", application.cases)
def test_c2_retrieval(request, case, tmp_path, st_platform, st_device_ids, native_profile):
    if case == "score_rounding_top512":
        check_c2_cutoff_scores_from_logical_inputs()
    _run_whole_operator(
        case, tmp_path, st_platform, st_device_ids, native_profile, chip_level=requested_chip_level(request)
    )


def test_c2_retrieval_bound_cache(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        bound_cache=True,
    )
