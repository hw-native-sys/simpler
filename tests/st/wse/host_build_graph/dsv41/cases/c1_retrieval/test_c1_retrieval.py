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

from tests.st.wse.host_build_graph.dsv41.cases.c1_candidate_capacity import application as capacity
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    check_groups,
    check_retrieval_registration,
    verify_full_scan,
)
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import bind_index_cache, bind_main_cache
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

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


def _run_whole_operator(
    case, tmp_path, st_platform, st_device_ids, native_profile, *, chip_level, bound_cache=False, remap=False
):
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert st_platform == "wsesim" and len(devices) == 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    scenario = capacity if case == "candidate_capacity" else application
    scenario_case = "capacity" if scenario is capacity else case
    program = scenario.build_program(tmp_path / "build", pto_isa_root=None)
    check_retrieval_registration(program.scan)
    views = {}
    outputs = {}
    checks = []
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            owners = range(120)
            if remap:
                owners = tuple(30 * c + (29 - 7 * b + c) % 30 for c in range(4) for b in range(30))
                inputs = dict(inputs, scope_owners=owners)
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
                with pytest.raises(ValueError, match="page table"):
                    scenario.deploy(worker, dict(bound_inputs, start=256), device_ids=devices)
            deployment = scenario.deploy(worker, bound_inputs, device_ids=devices, global_offset=global_offset)
            if bound_cache:
                assert deployment.next_global_offset >= main["pool"]["nbytes"]
                pool = main["pool"]
                base = worker.device_memory(worker_id=0).get_base_addr(memory="global")
                for published in deployment.peer_bindings:
                    for slots in published.publications:
                        if slots is not None:
                            assert slots[0].base >= base.base + pool["nbytes"]
            handles = program.register(worker, deployment)
            previous = {}
            evidence = []
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = chip_level
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    deployment.launch(orch, handles, config)

                worker.submit(launch).wait(timeout=2400)
                evidence.append(verify_full_scan(worker, deployment))
                for name, endpoints in deployment.output_addresses.items():
                    if not endpoints or (name == "scan_scores" and not inputs.get("observe_scores")):
                        continue
                    is_bf16 = name in ("scan_weights", "scan_scores")
                    views[name] = {
                        owner: read(worker, endpoint, bf16=is_bf16, shape=(1, 32) if name == "scan_weights" else None)
                        for owner, endpoint in endpoints.items()
                    }
                selections = deployment.outputs["selection_fa"]
                assert len(selections) == 80
                for (token, half, lane), endpoint in selections.items():
                    owner = LI_GROUPS[token][5 * half + lane]
                    assert (endpoint.child, endpoint.core) == divmod(owners[owner], 30)
                    np.testing.assert_array_equal(
                        read(worker, endpoint), views["selected_positions"][LI_GROUPS[token][0]]
                    )
                evidence[-1]["selection_replicas"] = len(selections)
                if previous:
                    for name, fields in views.items():
                        for owner, value in fields.items():
                            np.testing.assert_array_equal(value, previous[name][owner])
                previous = {
                    name: {owner: value.copy() for owner, value in fields.items()} for name, fields in views.items()
                }
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence), indent=2) + "\n"
            )
            outputs.update(
                {name: np.stack([fields[owner] for owner in sorted(fields)]) for name, fields in views.items()}
            )
            return outputs

        groups = {}

        def compare(actual, expected=None, *, final_check=None):
            name = next(name for name, value in outputs.items() if value is actual)
            if final_check is not None:
                groups.setdefault(final_check, []).append(name)
            else:
                assert actual.dtype == expected.dtype
                np.testing.assert_array_equal(actual, expected)
                checks.append(dict(output=name, check="exact", elements=actual.size))

        scenario.example(scenario_case, run, compare)
        checks.extend(check_groups(scenario_case, scenario.final_checks, groups, views))
        (tmp_path / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    finally:
        worker.close()


@pytest.mark.parametrize("case", application.cases)
def test_c1_retrieval(request, case, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        case, tmp_path, st_platform, st_device_ids, native_profile, chip_level=requested_chip_level(request)
    )


def test_c1_retrieval_bound_cache(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        bound_cache=True,
    )


def test_c1_retrieval_remapped(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        remap=True,
    )
