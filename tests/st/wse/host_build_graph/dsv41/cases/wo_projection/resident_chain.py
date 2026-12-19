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

from ...common.exchange.native import upload
from ...common.fixed_global_regions import native_span
from ...common.host_binding import encode_bf16, invocation_args, tensor_endpoint
from ...operators.hc_ffn import program as hc_program
from ...operators.hc_ffn.kernels.orchestration import layout as HC
from ...operators.wo_input import program as input_program
from ...operators.wo_projection import program as wo_program
from ..common.inputs import Tensor
from ..common.native_validation import read
from ..hc_ffn import golden as hc_golden
from ..wo_input import golden as input_golden
from . import golden as wo_golden
from .runner import _check_reduce_scatter

CASE = "finite_resident_chain"


def _collect(worker, module, deployment, fields):
    outputs = module.output_bindings(worker, deployment)
    return {
        name: np.stack([read(worker, endpoint, dtype, shape) for endpoint in outputs[name]])
        for name, (dtype, shape) in fields.items()
    }


def _finish(worker, run, registrations):
    try:
        run.wait(timeout=600)
    finally:
        for registration in reversed(registrations):
            worker.unregister(registration)


def _arenas(worker, first, second, third):
    result = {}
    for name, binding in (("wo_input", first), ("wo_projection", second)):
        result[name] = tuple(
            (child, core, address.base, address.nbytes)
            for child, row in enumerate(binding["windows"])
            for core, address in zip(binding["cores"][child][: len(row)], row, strict=True)
        )
    frames = []
    for (child, core), tensor in zip(third["placement"], third["rank_frames"], strict=True):
        endpoint = tensor_endpoint(
            tensor,
            worker.device_memory(worker_id=child),
            child=child,
            core=core,
            device_id=third["device_ids"][child],
        )
        frames.append((child, core, endpoint.address.base, endpoint.nbytes))
    result["hc_ffn"] = tuple(frames)
    names = tuple(result)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            for child, core, address, size in result[name]:
                for target_child, target_core, target, extent in result[other]:
                    if (child, core) == (target_child, target_core):
                        assert address + size <= target or target + extent <= address, (name, other, child, core)
    return result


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


def run_resident_chain(  # noqa: PLR0912 -- covers completed and pending producer views across reused stages.
    work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3), remapped=False
):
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
            programs[name] = module.build(platform, build_dir=work / "build" / name, pto_isa_root=pto)
        for name, expected in (("wo_input", {26: 19}), ("wo_projection", {101: 11, 219: 30})):
            chip = programs[name]
            assert {chip.child_func_id(i): chip.child(i).sig_count for i in range(chip.child_count)} == expected
        assert {index: core.sig_count for index, core in programs["hc_ffn"].children} == {234: 12, 219: 30}
        worker.init()
        weights = wo_golden.make_inputs("native_grouped_projection")
        hc_fixture = hc_golden.make_inputs("fixed_batch")
        evidence = []
        first = second = third = None
        arena_history = None

        def placement(count, shift):
            if not remapped:
                return None
            return tuple(tuple((7 * i + shift + child) % 30 for i in range(count)) for child in range(4))

        for repetition in range(2):
            configs = {}
            for name in programs:
                config = CallConfig()
                config.enable_chip_swimlane = chip_level
                config.output_prefix = str(work / f"capture-{repetition}-{name}")
                configs[name] = config
            original = _finite_inputs(repetition)
            if first is None:
                first = input_program.prepare(
                    worker, original, global_offset=0, device_ids=device_ids, placement=placement(30, 1)
                )
            else:
                source = first["inputs"][0]["attention"][0]
                base, extent = native_span(source)
                payload = encode_bf16(original["attention"].data)
                assert len(payload) == extent
                home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
                upload(worker, home + (base - home.base), payload)
            resident = input_program.resident_outputs(first)
            assert len(resident["codes"]["endpoints"]) == len(resident["scales"]["endpoints"]) == 64
            if second is None:
                second = wo_program.prepare(
                    worker,
                    dict(weights, codes=resident["codes"], scales=resident["scales"]),
                    placement=placement(20, 5),
                    global_offset=first["next_global_offset"],
                    device_ids=device_ids,
                )
            expected_sources = tuple(
                endpoint for name in ("codes", "scales") for endpoint in resident[name]["endpoints"]
            )
            for source, endpoint in zip(second["pending"]["sources"], expected_sources, strict=True):
                assert native_span(source) == (endpoint.address.base, endpoint.nbytes)
            attention_binding = wo_program.resident_outputs(second)["attention_out"]
            assert len(attention_binding["endpoints"]) == 80
            if third is None:
                third = hc_program.prepare(
                    worker,
                    dict(hc_fixture, attention=attention_binding),
                    placement=placement(20, 11),
                    global_offset=second["next_global_offset"],
                    device_ids=device_ids,
                )
            for source, endpoint in zip(third["sources"], attention_binding["endpoints"], strict=True):
                assert native_span(source) == (endpoint.address.base, endpoint.nbytes)
            for deployment, count, shift in ((first, 30, 1), (second, 20, 5), (third, 20, 11)):
                expected = placement(count, shift) or (tuple(range(count)),) * 4
                for child, row in enumerate(expected):
                    assert tuple(core for c, core in deployment["placement"] if c == child) == row
            calls = {
                "wo_input": input_program.arguments(first, group_id=6),
                "wo_projection": wo_program.arguments(second, group_id=7),
                "hc_ffn": [hc_program.arguments(third, child, group_id=0) for child in range(4)],
            }
            registrations = (
                worker.register(programs["wo_input"]),
                worker.register(programs["wo_projection"]),
                programs["hc_ffn"].register(worker),
            )

            submitted_groups = []

            def root(orch, _args, _config):
                ready = ()
                stages = ("wo_input", "wo_projection", "hc_ffn")
                for name, handle in zip(stages, registrations, strict=True):
                    arguments = [invocation_args(blueprint, ready) for blueprint in calls[name]]
                    complete = orch.submit_next_level_group(handle, arguments, configs[name], workers=[0, 1, 2, 3])
                    submitted_groups.append(dict(stage=name, workers=[0, 1, 2, 3], incoming_groups=len(ready)))
                    ready = (complete,)

            _finish(worker, worker.submit(root), registrations)
            packed = _collect(worker, input_program, first, {"codes": ("u1", (8, 4096)), "scales": ("u1", (8, 128))})
            expected_packed = input_golden.reference(original)
            for name in ("codes", "scales"):
                np.testing.assert_array_equal(packed[name], expected_packed[name])
                for group in range(8):
                    for rank in range(group * 8, group * 8 + 8):
                        np.testing.assert_array_equal(packed[name][rank], packed[name][group * 8])
            input_evidence = dict(exact_owners=64)
            projected = _collect(worker, wo_program, second, {"attention_out": ("bf16", (8, 64))})["attention_out"]
            _check_reduce_scatter(worker, second, projected)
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
            wo_evidence = dict(precision=precision, owners=80)
            output = _collect(
                worker,
                hc_program,
                third,
                {"post_z": ("bf16", (32, 64)), "xffn": ("bf16", (8, 64)), "ffn_coeff": ("<f4", (8, 24))},
            )
            reference_hc = dict(hc_golden.logical_inputs(hc_fixture), attention=expected_attention)
            hc_precision = _hc_check(output, reference_hc)
            actual_arenas = _arenas(worker, first, second, third)
            if arena_history is not None:
                assert actual_arenas == arena_history
            arena_history = actual_arenas
            statistics = []
            for (child, core), tensor in zip(third["placement"], third["rank_frames"], strict=True):
                frame = tensor_endpoint(
                    tensor,
                    worker.device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=device_ids[child],
                )
                statistics.append(read(worker, frame.slice(HC.STATISTICS, 1024), "u1", (1024,)))
            for replica in statistics[1:]:
                np.testing.assert_array_equal(replica, statistics[0])
            hc_evidence = dict(precision=hc_precision, statistics_replicas=80)
            # The next repetition reuses SRAM and the full shared-GM interval
            # only after the final real consumer has completed.
            evidence.append(
                dict(
                    repetition=repetition,
                    status="PASS",
                    submitted_groups=submitted_groups,
                    wo_input=input_evidence,
                    wo_projection=wo_evidence,
                    hc_ffn=hc_evidence,
                    arenas=actual_arenas,
                    gm_intervals=[
                        [0, first["next_global_offset"]],
                        [first["next_global_offset"], second["next_global_offset"]],
                        [second["next_global_offset"], third["next_global_offset"]],
                    ],
                    completion_order=[
                        "WO task depends on WO-input task in one Host graph",
                        "HC task depends on WO task in the same graph",
                        "one outer completion before observation and arena reuse",
                    ],
                )
            )
            (work / "resident-chain.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return dict(case=CASE, status="PASS", repetitions=2, evidence=evidence)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
