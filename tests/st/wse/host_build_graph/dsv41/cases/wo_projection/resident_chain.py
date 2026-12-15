# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-size finite resident WO-input -> WO-projection -> HC-FFN case.

Device outputs remain the downstream inputs. Host observations only feed the
independent original CPU references and never return to the device as inputs.
"""

import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...common.tensor_transfer import Endpoint
from ...operators.hc_ffn import program as hc_program
from ...operators.hc_ffn.kernels.orchestration import layout as HC
from ...operators.wo_input import program as input_program
from ...operators.wo_input.kernels.orchestration import layout as WI
from ...operators.wo_projection import program as wo_program
from ...operators.wo_projection.kernels.orchestration import layout as WO
from ..common.inputs import Tensor
from ..common.native_validation import read
from ..hc_ffn import golden as hc_golden
from ..hc_ffn.runner import _routes as hc_routes
from ..wo_input import golden as input_golden
from ..wo_input.runner import _routes as input_routes
from . import golden as wo_golden
from .runner import _routes as wo_routes

CASE = "finite_resident_chain"
# One disjoint live SRAM interval per stage on every participating Core.
ARENAS = {"wo_input": 0, "wo_projection": 256 * 1024, "hc_ffn": 2 * 1024 * 1024}


def _collect(deployment, completion, fields):
    result = {}
    outputs = deployment.resident_outputs(completion)
    for name, (dtype, shape) in fields.items():
        result[name] = np.stack(
            [read(deployment.worker, endpoint, dtype, shape) for endpoint in outputs[name]["endpoints"]]
        )
    return result


def _transport(worker, transfers, gather=None):
    evidence = {}
    if transfers:
        evidence["transfers"] = transfers.verify(worker)
    if gather:
        evidence["gather"] = gather.verify(worker)
    return evidence


def _finite_inputs(repetition):
    original = input_golden.make_inputs("fixed_batch")
    attention = np.nan_to_num(original["attention"].data.copy(), nan=0.0, posinf=1.0, neginf=-1.0)
    if repetition:
        attention = -attention
    assert attention.shape == (8, 2, 32, 512) and np.isfinite(attention).all()
    original["attention"] = Tensor(original["attention"].axes, attention, original["attention"].dtype)
    return original


def _hc_check(actual, reference_inputs):
    expected = hc_golden.hc_ffn(**reference_inputs)
    observations = {}
    for name, source in (("post_z", "post_z"), ("xffn", "norm")):
        value = actual[name].transpose(1, 0, 2).reshape(expected[source].shape)
        observations[name] = value, expected[source], hc_golden.RULES[name]
    replicas = actual["ffn_coeff"]
    assert replicas.shape == (80, 8, 24)
    for rank, replica in enumerate(replicas):
        observations.update(
            {
                f"{name}_core_{rank}": values
                for name, values in hc_golden.coefficients(replica, expected["coefficients"]).items()
            }
        )
        np.testing.assert_array_equal(replica, replicas[0])
    errors, elements = hc_golden.report(CASE, observations)
    assert not errors, "\n".join(errors)
    return {"elements": elements, "status": "PASS"}


def run_resident_chain(work, *, platform="wsesim", capture=False, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        pto = None
        programs = {}
        for name, module in (("wo_input", input_program), ("wo_projection", wo_program), ("hc_ffn", hc_program)):
            programs[name] = module.build(platform, build_dir=work / "build" / name, pto_isa_root=pto).register(worker)
        worker.init()
        assert ARENAS["wo_input"] + WI.ARENA <= ARENAS["wo_projection"]
        assert ARENAS["wo_projection"] + WO.ARENA <= ARENAS["hc_ffn"]
        weights = wo_golden.make_inputs("native_grouped_projection")
        hc_fixture = hc_golden.make_inputs("fixed_batch")
        evidence = []
        for repetition in range(2):
            configs = {}
            for name in programs:
                config = CallConfig()
                config.enable_chip_swimlane = 2 if capture else 0
                config.output_prefix = str(work / f"capture-{repetition}-{name}")
                configs[name] = config
            original = _finite_inputs(repetition)
            first = input_program.prepare(
                worker,
                original,
                arena_offset=ARENAS["wo_input"],
                global_offset=0,
                build_dir=work / "communication-build",
                pto_isa_root=pto,
                device_ids=device_ids,
            )
            first_run = first.launch(programs["wo_input"], config=configs["wo_input"])
            resident = first.resident_outputs(first_run)
            assert len(resident["codes"]["endpoints"]) == len(resident["scales"]["endpoints"]) == 64
            # The first round exercises an already completed RunHandle. The
            # second binds immediately after submit and must fence an active run
            # before any child query or initialization write.
            if repetition == 0:
                first_run.wait(timeout=600)
            second = wo_program.prepare(
                worker,
                dict(weights, codes=resident["codes"], scales=resident["scales"]),
                arena_offset=ARENAS["wo_projection"],
                global_offset=first.next_global_offset,
                build_dir=work / "communication-build",
                pto_isa_root=pto,
                device_ids=device_ids,
            )
            first_run.wait(timeout=600)
            packed = _collect(first, first_run, {"codes": ("u1", (8, 4096)), "scales": ("u1", (8, 128))})
            expected_packed = input_golden.reference(original)
            for name in ("codes", "scales"):
                np.testing.assert_array_equal(packed[name], expected_packed[name])
                for group in range(8):
                    for rank in range(group * 8, group * 8 + 8):
                        np.testing.assert_array_equal(packed[name][rank], packed[name][group * 8])
            input_evidence = dict(
                transport=_transport(worker, first.transfers, first.gather),
                collective=input_routes(first),
                exact_owners=64,
            )
            second_run = second.launch(programs["wo_projection"], config=configs["wo_projection"])
            attention_binding = second.resident_outputs(second_run)["attention_out"]
            assert len(attention_binding["endpoints"]) == 80
            if repetition == 0:
                second_run.wait(timeout=600)
            third = hc_program.prepare(
                worker,
                dict(hc_fixture, attention=attention_binding),
                arena_offset=ARENAS["hc_ffn"],
                global_offset=second.next_global_offset,
                build_dir=work / "communication-build",
                pto_isa_root=pto,
                device_ids=device_ids,
            )
            second_run.wait(timeout=600)
            projected = _collect(second, second_run, {"attention_out": ("bf16", (8, 64))})["attention_out"]
            # CPU references recurse from original inputs; device endpoints remain the consumer inputs.
            reference_wo = dict(
                weights,
                codes=expected_packed["codes"][::8].transpose(1, 0, 2).reshape(8, 64, 512),
                scales=expected_packed["scales"][::8].transpose(1, 0, 2).reshape(8, 64, 16),
            )
            logical_attention = projected.transpose(1, 0, 2).reshape(8, 5120)
            expected_attention = wo_golden.compute(**wo_golden.logical_inputs(reference_wo))
            precision = wo_golden.compare_output(logical_attention, expected_attention)
            assert precision["passed"], precision
            wo_evidence = dict(
                transport=_transport(worker, second.transfers, second.gather),
                collective=wo_routes(second),
                precision=precision,
                owners=80,
            )
            assert wo_evidence["transport"]["transfers"]["local_sram_pe_spans"] > 0
            assert wo_evidence["transport"]["transfers"]["foreign_gm_pe_spans"] > 0
            third_run = third.launch(programs["hc_ffn"], config=configs["hc_ffn"])
            third_run.wait(timeout=600)
            assert second.dependencies == third.dependencies == ()
            output = _collect(
                third,
                third_run,
                {"post_z": ("bf16", (32, 64)), "xffn": ("bf16", (8, 64)), "ffn_coeff": ("<f4", (8, 24))},
            )
            reference_hc = dict(hc_golden.logical_inputs(hc_fixture), attention=expected_attention)
            hc_precision = _hc_check(output, reference_hc)
            statistics = []
            for rank, (child, core) in enumerate(third.placement):
                endpoint = Endpoint(third.addresses[rank] + HC.STATISTICS, 1024, child, core, third.device_ids[child])
                statistics.append(read(worker, endpoint, "u1", (1024,)))
            for replica in statistics[1:]:
                np.testing.assert_array_equal(replica, statistics[0])
            hc_evidence = dict(
                transport=_transport(worker, third.transfers),
                collective=hc_routes(third),
                precision=hc_precision,
                statistics_replicas=80,
            )
            # The next repetition reuses SRAM and the full shared-GM interval
            # only after the final real consumer has completed.
            evidence.append(
                dict(
                    repetition=repetition,
                    status="PASS",
                    wo_input=input_evidence,
                    wo_projection=wo_evidence,
                    hc_ffn=hc_evidence,
                    arenas=ARENAS,
                    gm_intervals=[
                        [0, first.next_global_offset],
                        [first.next_global_offset, second.next_global_offset],
                        [second.next_global_offset, third.next_global_offset],
                    ],
                    completion_order=[
                        "wo_input before WO Host binding",
                        "WO before HC Host binding",
                        "HC before arena reuse",
                    ],
                )
            )
            (work / "resident-chain.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return dict(case=CASE, status="PASS", repetitions=2, evidence=evidence)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
