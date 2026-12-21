# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original two-case exact validation with fresh bindings on a reused Worker."""

import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.common import indexer_build
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm

from . import application, bound_producers, program
from .deploy import deploy
from .deploy import outputs as chain_outputs


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _read_outputs(worker, binding, producer):
    outputs = {}
    formats = dict(
        chain_q_records=("u1", (32, 68)),
        chain_weights=("bf16", (8, 32)),
        k_pipeline_partial=("<f4", (8, 128)),
        k_pipeline_rope=("bf16", (8, 128)),
        k_pipeline_output=("bf16", (8, 128)),
        k_pipeline_records=("u1", (8, 68)),
        bound_qr_payload=("u1", (1, 128)),
        bound_qr_scale=("u1", (1, 4)),
        bound_normalized_x=("bf16", (8, 64)),
        bound_latent_output=("bf16", (8, 512)),
    )
    endpoints = chain_outputs(binding) | (producer.outputs if producer is not None else {})
    for name, endpoints_for_name in endpoints.items():
        dtype, shape = formats[name]
        outputs[name] = np.stack([read(worker, endpoint, dtype, shape) for endpoint in endpoints_for_name])
    return outputs


def _check_k_layout(binding, k_inputs):
    """Preflight frames must name the allocated K fields on owner and non-owner cores."""
    from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.deploy import (  # noqa: PLC0415
        pipeline_field_sizes,
    )

    k = binding.k_binding
    assert k is not None and k.pipeline
    frames = [row for row in binding.frames if row["stage"] == "k"]
    assert frames and {row["field"] for row in frames}.isdisjoint({"norm", "cube"})
    grouped = {}
    for row in frames:
        grouped.setdefault(row["owner"], []).append(row)
    saw_owner = saw_other = False
    for rank, member in enumerate(k.members):
        planned = pipeline_field_sizes(k_inputs, member=member, owner=k.owner, rows=k.rows)
        rows = grouped[member]
        assert [row["field"] for row in rows] == [name for name, _size in planned]
        child, core, device = k.placement[member]
        window = binding.worker.device_memory(worker_id=child).get_base_addr(coreid=core)
        for row, (name, size) in zip(rows, planned, strict=True):
            endpoint = k.fields[rank, name]
            assert row["bytes"] == size == endpoint.nbytes
            assert endpoint.address.base - window.base == row["offset"]
            assert (endpoint.child, endpoint.core, endpoint.device_id) == (child, core, device)
            assert (row["device_id"], row["core"]) == (endpoint.device_id, endpoint.core)
        saw_owner = saw_owner or member == k.owner
        saw_other = saw_other or member != k.owner
    assert saw_owner and saw_other


def run_case(
    case,
    work,
    *,
    chip_level=0,
    profile=None,
    repetitions=2,
    pto_isa_root=None,
    k_postprocess="single_pe_sram",
    remap=False,
    device_ids=(0, 1, 2, 3),
):
    if repetitions < 2:
        raise ValueError("LI reuse acceptance requires at least two rounds in one Worker")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(profile or os.environ["DSV41_PROFILE"]).read_text())
    previous_lib_dir = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    built = indexer_build.add_qw(
        with_k=True, k_postprocess=k_postprocess, build_dir=work / "build", pto_isa_root=pto_isa_root
    )
    qa_program = (
        qa_norm.build(build_dir=work / "producer-qa", pto_isa_root=pto_isa_root) if case == "li_chain_bound" else None
    )
    fixture_callable = (
        program.build_fixture(build_dir=work / "producer-copy", pto_isa_root=pto_isa_root) if qa_program else None
    )
    evidence = []
    try:
        with Worker(
            level=3,
            platform="wsesim",
            runtime="host_build_graph",
            transport="local",
            device_ids=device_ids,
            num_sub_workers=0,
        ) as worker:
            worker.init()

            qa_offset = 0

            def run(inputs):
                nonlocal qa_offset
                producer = None
                producer_handles = None
                deployed = dict(inputs)
                if case == "li_chain_bound":
                    fixture_rows = tuple(tuple((i + 3) % 20 for i in range(20)) for _ in range(4))
                    producer = bound_producers.prepare(
                        worker,
                        inputs,
                        device_ids=device_ids,
                        placement=fixture_rows if remap else None,
                        global_offset=qa_offset,
                    )
                    qa_offset = producer.qa.next_global_offset
                    q = dict(inputs["q_inputs"])
                    q["sources"] = q["sources"].copy()
                    size = q["plan"].exchanges()[0].source_bytes
                    q["sources"][:, 64 : 64 + size] = 0xA5
                    q["qr_source"] = producer.qr_source
                    deployed.update(
                        q_inputs=q,
                        weight_source=producer.weight_source,
                        k_source=producer.k_source,
                        weight_inputs=[
                            dict(part, x=np.full_like(part["x"], 0x3F80)) for part in inputs["weight_inputs"]
                        ],
                        k_inputs=dict(inputs["k_inputs"], x=np.full_like(inputs["k_inputs"]["x"], 0x3F80)),
                    )
                    producer_handles = producer.register(worker, qa_program, fixture_callable)
                q_rows = tuple(tuple((19 - i + child) % 20 for i in range(20)) for child in range(4))
                k_rows = ((7, 1, 5, 0, 2, 4, 6, 3), (), (), ())
                binding = deploy(
                    worker,
                    deployed,
                    built=built,
                    resident_cores=80,
                    q_placement=q_rows if remap else None,
                    k_placement=k_rows if remap else None,
                    build_dir=work / "input-transfers",
                    pto_isa_root=pto_isa_root,
                    device_ids=device_ids,
                )
                if remap:
                    assert tuple(loc[1] for loc in binding.k_binding.placement.values()) == k_rows[0]
                    for rank, (child, core, _) in enumerate(binding.q_binding.placement):
                        assert core == q_rows[child][rank // 4]
                _check_k_layout(binding, deployed["k_inputs"])
                registration = binding.register(built, build_dir=work / "k-transfers", pto_isa_root=pto_isa_root)
                config = CallConfig()
                config.enable_chip_swimlane = chip_level
                config.output_prefix = str(work / f"round-{len(evidence)}" / "capture")
                Path(config.output_prefix).parent.mkdir(parents=True, exist_ok=True)

                def launch(orch, _args, _config):
                    dependencies = producer.launch(orch, producer_handles, config) if producer else {}
                    return binding.launch_into(orch, registration, config, **dependencies)

                completion = worker.submit(launch)
                completion.wait(timeout=1800)
                check_projection(
                    Path(config.output_prefix), device_ids, resident=producer is not None, with_k=True, li=True
                )
                outputs = _read_outputs(worker, binding, producer)
                assert len(binding.q_binding.gathers) == 2
                record = dict(
                    round=len(evidence),
                    owners=list(binding.owners),
                    query_count=inputs["q_inputs"]["plan"].query_count,
                    frames=binding.frames,
                    producer_frames=producer.frames if producer else (),
                    next_global_offset=binding.next_global_offset,
                    gather_count=len(binding.q_binding.gathers),
                    registrations=len(registration.owned),
                    registration_ledger=registration.ledger,
                    all_outputs=list(outputs),
                    ready_consumed_reuse=(
                        "actual producer TaskHandle -> Q -> Weights -> K -> "
                        "RunHandle.wait -> unregister -> next prepare"
                    ),
                )
                registration.retire(completion)
                if producer_handles:
                    qa_handle, fixture_handle = producer_handles
                    worker.unregister(fixture_handle)
                    worker.unregister(qa_handle)
                    for child, addresses in enumerate(producer.qa["allocations"]):
                        worker.device_memory(worker_id=child).free_local(addresses)
                record["registrations_retired"] = True
                evidence.append(record)
                return outputs

            for _ in range(repetitions):
                application.example(case, run, compare)
        (work / "binding-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return dict(case=case, rounds=len(evidence), exact=True, actual_qa_predecessor=case == "li_chain_bound")
    finally:
        RuntimeBuilder._LIB_DIR = previous_lib_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=application.cases, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--pto-isa-root", type=Path)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            run_case(
                args.case, args.work, profile=args.profile, repetitions=args.repetitions, pto_isa_root=args.pto_isa_root
            )
        )
    )
