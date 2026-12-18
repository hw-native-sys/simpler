# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups, read
from tests.st.wse.host_build_graph.dsv41.cases.q import application, golden, qa_norm_input
from tests.st.wse.host_build_graph.dsv41.common import tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.operators.q import program
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import core_count
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.qa_norm_input import validate_source


def _profile(profile):
    profile = Path(profile or os.environ["DSV41_PROFILE"])
    manifest = json.loads(profile.read_text())
    RuntimeBuilder._LIB_DIR = Path(manifest["lib_dir"])
    return manifest


def compare_exact(actual, expected, *, exact=False):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def run_case(
    case,
    work,
    *,
    chip_level=0,
    profile=None,
    repetitions=2,
    pto_isa_root=None,
    source_mode=None,
    device_ids=(0, 1, 2, 3),
    remap=False,
):
    if source_mode not in (None, "qr_source"):
        raise ValueError("unknown whole Q source binding mode")
    _profile(profile)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    compiled = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root)
    gather_program = exchange.build(build_dir=work / "exchange-build", pto_isa_root=pto_isa_root)
    producer_program = (
        tensor_transfer.build(build_dir=work / "producer-build", pto_isa_root=pto_isa_root) if source_mode else None
    )
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        memories = tuple(worker.device_memory(worker_id=c) for c in range(4))
        for memory in memories:
            memory.get_base_addr(coreid=29)
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)
        evidence = []

        def run(inputs):
            cores = max(8, core_count(inputs))
            inputs["resident_cores"] = cores
            inputs = golden.make_deployment_inputs(inputs, cores)
            producer = None
            guards = ()
            source_frames = ()
            if source_mode:
                source, producer, guards, source_frames = qa_norm_input.producer_config(
                    worker, inputs, memories, device_ids=device_ids
                )
                normalized = validate_source(memories, source, 1, members=range(cores), device_ids=device_ids)
                assert normalized["shape"] == [1, 1280] and normalized["scale_shape"] == [1, 40]
                assert [(shard["row"], shard["column"]) for shard in normalized["shards"]] == [
                    (0, 128 * lane) for lane in range(10)
                ]
                inputs = dict(inputs, qr_source=source, kernel_id=7, gather_kernel_id=9)
            placement = None
            if remap:
                placement = tuple(
                    tuple((29 - 7 * block + child) % 30 for block in range(cores // 4)) for child in range(4)
                )
            binding = program.prepare(worker, inputs, memories=memories, device_ids=device_ids, placement=placement)
            if remap:
                for child in range(4):
                    assert tuple(core for c, core, _ in binding.placement if c == child) == placement[child]
            handles = compiled.register(worker, binding.counts, kernel_id=inputs.get("kernel_id", 0))
            gather_handles = gather_program.register(
                worker, set.union(*(g.counts for g in binding.gathers)), kernel_id=inputs.get("gather_kernel_id", 1)
            )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            producer_handles = producer_program.register(worker, producer.counts) if producer is not None else {}

            def launch(orch, _args, _config):
                ready = producer.launch(orch, producer_handles, config) if producer is not None else ()
                return binding.launch(orch, handles, gather_handles, config, dependencies=ready)

            worker.submit(launch).wait(timeout=1800)
            for guard in guards:
                assert np.all(read(worker, guard, "u1", (guard.nbytes,)) == 0xA5)
            evidence.append(
                dict(
                    case=case,
                    source_mode=source_mode,
                    owners=cores,
                    frontend_stages=[1, 2],
                    frontend_kernel_id=inputs.get("kernel_id", 0),
                    gather_kernel_id=inputs.get("gather_kernel_id", 1),
                    publication_kernel_id=120,
                    logical_gather_members=list(range(cores)),
                    placement=[
                        dict(owner=owner, child=child, core=core, device=device)
                        for owner, (child, core, device) in enumerate(binding.placement)
                    ],
                    qr_source_regions=list(source_frames),
                    private_allocations=list(binding.allocations),
                    gather_count=len(binding.gathers),
                    producer_kind="native_prequantized_fixture_copy" if source_mode else None,
                    actual_qa_predecessor=False if source_mode else None,
                )
            )
            actual = {}
            for name in (
                "header",
                "tasks",
                "qb_weights",
                "qb_scales",
                "sine",
                "cosine",
                "hadamard",
                "source",
                "destination",
                "records",
            ):
                actual[name] = np.stack(
                    [
                        read(worker, binding.fields[owner, name], "u1", (1, binding.fields[owner, name].nbytes))
                        for owner in range(cores)
                    ]
                )
            p = inputs["plan"]
            receivers = tuple(dict.fromkeys(t.core for t in p.qb_tasks))
            for name, offset, width in (
                ("qb_input_payload", 64, p.qr_width),
                ("qb_input_scale", 64 + 64 * p.qr_width, p.qr_width // 32),
            ):
                actual[name] = np.stack(
                    [
                        read(
                            worker,
                            binding.fields[owner, "destination"].slice(offset, p.query_count * width),
                            "u1",
                            (p.query_count, width),
                        )
                        for owner in receivers
                    ]
                )
            return actual

        checks = []

        def observe(inputs):
            observed.clear()
            observed.update(run(inputs))
            return observed

        def compare(actual, expected=None, *, exact=False, final_check=None):
            name = next(name for name, array in observed.items() if array is actual)
            if final_check is None:
                compare_exact(actual, expected, exact=exact)
                checks.append(dict(output=name, check="exact", elements=actual.size))
                return
            groups.setdefault(final_check, []).append(name)

        observed = {}
        spec = qa_norm_input.input_spec() if source_mode else None
        for _ in range(repetitions):
            groups = {}
            application.example(case, observe, compare, spec=spec)
            views = {field: dict(enumerate(array)) for field, array in observed.items()}
            checks.extend(check_groups(case, application.final_checks, groups, views, spec=spec))
        (work / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        (work / "binding-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return dict(
            case=case,
            repetitions=repetitions,
            owners=evidence[-1]["owners"],
            source_mode=source_mode,
            evidence=evidence,
        )
