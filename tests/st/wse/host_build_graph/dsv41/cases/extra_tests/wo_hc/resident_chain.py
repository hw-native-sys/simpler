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
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, TaskArgs
from simpler.task_interface import TensorArgType as T
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ....operators.hc_ffn import program as hc_program
from ....operators.wo_input import program as input_program
from ....operators.wo_projection import program as wo_program
from ...common.golden.numerics import bf16
from ...common.test_support.inputs import CORES, Tensor, physical_core_id, region_owner
from ...common.test_support.native_validation import native_span, read, tensor_endpoint
from ...operators.hc_ffn import golden as hc_golden
from ...operators.hc_ffn import inputs as hc_samples
from ...operators.wo_input import golden as input_golden
from ...operators.wo_input import inputs as input_samples
from ...operators.wo_projection import golden as wo_golden
from ...operators.wo_projection import inputs as wo_samples

CASE = "finite_resident_chain"

# ── Execution ─────────────────────────


def check_completed_chain(worker, devices, work, *, platform, different_cores=False):
    """Exercise separate Run lifetimes with owner order different from physical order."""

    def launch(module, stage, name):
        directory = work / name
        if module is input_program:
            handle = worker.register(
                module.build_fields(platform, build_dir=directory, attention_count=len(stage["attention"]))
            )
        elif module is wo_program:
            handle = worker.register(module.build_fields(platform, build_dir=directory))
        else:
            handle = module.register_device(module.build_fields(platform, build_dir=directory), stage)
        try:
            launch = module.launch if module is wo_program else module.launch_device
            stage["batch"].wait(launch(worker, handle, stage), timeout=600)
        finally:
            worker.unregister(handle)

    original = _finite_inputs(1)
    weights = wo_samples.make_inputs("native_grouped_projection")
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    placement = (*cores[60:], *cores[:60])
    first = input_program.prepare_fields(
        worker, original, device_ids=devices, placement=None if different_cores else placement
    )
    # Each wait completes before the next batch borrows the producer endpoints.
    launch(input_program, first, "pack")
    if different_cores:
        placement = (119, *cores[1:-1], 0)
        assert any(ep.core == 0 for ep in input_program.output_bindings(worker, first)["codes"])
    second = wo_program.prepare_fields(worker, weights, device_ids=devices, pending=first, placement=placement)
    launch(wo_program, second, "projection")
    if different_cores:
        assert any(ep.core == 119 for ep in wo_program.output_bindings(worker, second)["attention_out"])
    packed = input_golden.reference(original)
    for name, width in (("codes", 4096), ("scales", 128)):
        for rank, endpoint in enumerate(first["outputs"][name]):
            np.testing.assert_array_equal(read(worker, endpoint, "u1", (8, width)), packed[name][rank])
    ref = dict(
        weights,
        codes=packed["codes"][::8].transpose(1, 0, 2).reshape(8, 64, 512),
        scales=packed["scales"][::8].transpose(1, 0, 2).reshape(8, 64, 16),
    )
    expected = wo_golden.compute(**wo_golden.logical_inputs(ref))
    hc = hc_samples.make_inputs("fixed_batch")
    third = hc_program.prepare_fields(worker, dict(hc, projection=second), device_ids=devices)
    launch(hc_program, third, "post")
    actual = _collect(worker, wo_program, second, {"attention_out": ("bf16", (8, 64))})["attention_out"]
    _check_reduce_scatter(worker, second, actual)
    assert wo_golden.compare_output(actual.transpose(1, 0, 2).reshape(8, 5120), expected)["passed"]
    result = _collect(
        worker,
        hc_program,
        third,
        {"post_z": ("bf16", (32, 64)), "xffn": ("bf16", (8, 64)), "ffn_coeff": ("<f4", (8, 24))},
    )
    _hc_check(result, dict(hc_golden.logical_inputs(hc), attention=expected))
    # Keep both producers alive through the final readback and release the chain together.
    third["batch"].close()
    assert not worker._fixed_allocations


def run_resident_chain(  # noqa: PLR0912 -- covers completed and pending producer views across reused stages.
    work, *, platform="wsesim", chip_level=0, device_ids=(0,), remapped=False
):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    worker = Worker(WorkerSpec(2, device_id=device_ids[0]), platform=platform, runtime="host_build_graph")
    try:
        children = [
            (26, input_program.build_field_core(platform, build_dir=work / "pack")),
            (101, wo_program.build_field_core(platform, build_dir=work / "wo")),
            *hc_program.build_fields(platform, build_dir=work / "hc").children,
        ]
        # Check the resident fixture contract before worker initialization or any submission.
        assert {i: [core.sig(j) for j in range(core.sig_count)] for i, core in children} == {
            26: [D.INOUT] * 2 + [D.IN] * 9 + [D.SCALAR] * 14,
            101: [D.INOUT] + [D.IN] * 2 + [D.INOUT] * 5 + [D.SCALAR] * 8,
            234: [D.IN, D.INOUT] + [D.IN] * 3 + [D.INOUT] * 3 + [D.SCALAR] * 9,
        }
        worker.init()
        weights = wo_samples.make_inputs("native_grouped_projection")
        hc_fixture = hc_samples.make_inputs("fixed_batch")
        evidence = []
        first = second = third = None
        arena_history = None

        cores = tuple(physical_core_id(owner) for owner in range(CORES))

        def placement(shift):
            if not remapped:
                return None
            return tuple(
                cores[region_owner(panel, (7 * local + shift + panel) % 30)]
                for panel in range(4)
                for local in range(30)
            )

        for repetition in range(2):
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / f"capture-{repetition}")
            original = _finite_inputs(repetition)
            with SramBinding(worker) as batch:
                first = input_program.prepare_fields(
                    worker, original, batch=batch, device_ids=device_ids, placement=placement(1)
                )
                second = wo_program.prepare_fields(
                    worker,
                    weights,
                    pending=first,
                    batch=batch,
                    device_ids=device_ids,
                    placement=placement(5),
                    group_id=7,
                )
                attention_binding = wo_program.resident_outputs(second)["attention_out"]
                third = hc_program.prepare_fields(
                    worker,
                    dict(hc_fixture, projection=second),
                    batch=batch,
                    device_ids=device_ids,
                    placement=placement(11),
                )
            assert sorted(r for r in second["projections"] if r is not None) == list(range(64))
            for slot, rank in enumerate(second["projections"]):
                if rank is None:
                    assert second["operands"][slot] is None
                    continue
                for i, name in enumerate(("codes", "scales")):
                    endpoint = first["outputs"][name][rank]
                    assert native_span(second["operands"][slot][i]) == (endpoint.address.base, endpoint.nbytes)
            for source, endpoint in zip(third["sources"], attention_binding["endpoints"], strict=True):
                assert native_span(source) == (endpoint.address.base, endpoint.nbytes)
            transfer_bytes = sum(
                first["outputs"][name][rank].nbytes
                for slot, rank in enumerate(second["projections"])
                if rank is not None
                for name in ("codes", "scales")
                if second["placement"][slot][1] != first["outputs"][name][rank].core
            )
            assert bool(transfer_bytes) == remapped == second["exchange"]
            for deployment, count, shift in ((first, 30, 1), (second, 20, 5), (third, 20, 11)):
                layout = placement(shift) or cores
                expected = {
                    core for panel in range(4) for core in layout[region_owner(panel, 0) : region_owner(panel, count)]
                }
                assert {core for _, core in deployment["placement"]} == expected
            config.enable_dep_gen = True
            _chain(worker, platform, work, children, batch, config, first, second, third)
            graph = json.loads((work / f"capture-{repetition}" / "deps.json").read_bytes())
            assert [task["kernel_ids"][0] for task in graph["tasks"]] == [26, 101, 234]
            pack_id, wo_id, hc_id = (int(task["task_id"]) for task in graph["tasks"])
            assert {(int(edge["pred"]), int(edge["succ"]), edge["source"]) for edge in graph["edges"]} == {
                (pack_id, wo_id, "tensormap"),
                (wo_id, hc_id, "tensormap"),
            }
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
            assert len(third["placement"]) == 80 and len(set(third["placement"])) == 80
            assert set(third["workspace"]) == set(third["placement"])
            statistics = []
            for child, core in third["placement"]:
                view = third["workspace"][child, core]
                frame = tensor_endpoint(
                    view.tensor,
                    worker.device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=device_ids[child],
                )
                statistics.append(read(worker, frame.slice(64, 1024), "u1", (1024,)))
            for replica in statistics[1:]:
                np.testing.assert_array_equal(replica, statistics[0])
            hc_evidence = dict(precision=hc_precision, statistics_replicas=80)
            batch.close()
            assert not worker._fixed_allocations
            evidence.append(
                dict(
                    repetition=repetition,
                    status="PASS",
                    wo_input=input_evidence,
                    wo_projection=wo_evidence,
                    hc_ffn=hc_evidence,
                    arenas=actual_arenas,
                    activation_transfer_bytes=transfer_bytes,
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


# ── Private Implementation ────────────


def _chain(worker, platform, work, children, batch, config, first, second, third):
    # Keep producer outputs in their owning stage. The graph links consumer views directly.
    args = TaskArgs()
    signature = []
    stages = (
        (input_program.arguments(first, group_id=6), range(192)),
        (second["root_args"][0], (*range(160), *range(162, 352, 3))),
        (third["root_args"][0], (i for i in range(640) if not (160 <= i < 400 and (i - 160) % 3 == 1))),
    )
    for stage, slots in stages:
        for i in slots:
            tag = stage.tag(i)
            args.add_tensor(stage.tensor(i), tag)
            signature.append({T.INPUT: D.IN, T.INOUT: D.INOUT, T.OUTPUT_EXISTING: D.OUT}[tag])
    for stage, _ in stages:
        for i in range(stage.scalar_count()):
            args.add_scalar(stage.scalar(i))
    signature.extend([D.SCALAR] * args.scalar_count())
    directory = work / "chain"
    directory.mkdir(exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(Path(__file__).with_name("orchestration.cpp")), build_dir=directory
    )
    program = ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )
    handle = worker.register(program)
    try:
        batch.wait(batch.launch(handle, args, config), timeout=600)
    finally:
        worker.unregister(handle)


def _arenas(worker, first, second, third):
    result = {
        "wo_input": tuple(
            (0, core, address.base, address.nbytes)
            for core, address in zip(first["cores"], first["windows"], strict=True)
        ),
        "wo_projection": tuple(
            (child, core, address.base, address.nbytes)
            for (child, core), address in zip(second["placement"], second["windows"], strict=True)
        ),
    }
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


def _collect(worker, module, deployment, fields):
    outputs = module.output_bindings(worker, deployment)
    return {
        name: np.stack([read(worker, endpoint, dtype, shape) for endpoint in outputs[name]])
        for name, (dtype, shape) in fields.items()
    }


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _check_reduce_scatter(worker, deployment, shards):
    """Check the complete FP32 producer order against the actual partials."""
    assert np.isfinite(shards).all(), "WO output was not refreshed"
    assert shards.shape == (80, 8, 64)
    total = np.zeros((8, 5120), dtype="<f4")
    for rank in range(64):
        slot = deployment["projections"].index(rank)
        source = deployment["windows"][slot]
        payload = _read(worker, source, total.nbytes)
        partial = np.frombuffer(payload, dtype="<f4").reshape(total.shape)
        assert np.isfinite(partial).all(), f"WO partial {rank} was not refreshed"
        total += partial
    expected = bf16(total).reshape(8, 80, 64).transpose(1, 0, 2)
    np.testing.assert_array_equal(shards, expected)


def _finite_inputs(repetition):
    original = input_samples.make_inputs("fixed_batch")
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
