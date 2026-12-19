# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full native L0 execution and original complete output observation."""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simpler.orchestrator import Orchestrator
from simpler.task_interface import (
    CallConfig,
    _flush_host_log,
    _native_host_log_directory,
    _native_set_host_log_directory,
)
from simpler.worker import RunHandle, Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.kernels.orchestration.deploy import front_outputs
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

from ...common.dispatch_counts import capture_counts, single_dispatch
from ...engram.runner import verify_handoff
from . import golden
from .test_graph_dependencies import assert_front_branch_independence


def _check_attention_sources(front, attention):
    for child in range(4):
        for name in ("query", "window"):
            expected = tuple(tensor for row in front["outputs"][name]["windows"] for tensor in row)
            actual = attention["inputs"][child][name]
            assert len(actual) == len(expected) == 120
            for source, bound in zip(expected, actual, strict=True):
                assert bound.buffer == source.buffer and bound.byte_offset == source.byte_offset
                assert (bound.shapes, bound.strides, bound.dtype) == (source.shapes, source.strides, source.dtype)


def _save_intermediates(worker, binding, work):
    """Observe actual shared-path outputs to locate the first numerical divergence."""
    arrays = {}
    for name, endpoints in front_outputs(binding, binding.stages["front"]).items():
        if name not in ("query", "projected_query", "qr_input", "norm", "coefficients"):
            continue
        owners = sorted(endpoints)
        arrays[f"front_{name}_owners"] = np.array(owners)
        arrays[f"front_{name}"] = np.stack(
            [read(worker, endpoints[owner], "bf16" if name != "coefficients" else "<f4", (-1,)) for owner in owners]
        )
    for module, stage, shapes in (
        (wo_input, "wo_input", {"codes": ("u1", (8, 4096)), "scales": ("u1", (8, 128))}),
        (wo_projection, "wo_projection", {"attention_out": ("bf16", (8, 64))}),
        (hc_ffn, "hc_ffn", {"post_z": ("bf16", (32, 64)), "xffn": ("bf16", (8, 64)), "ffn_coeff": ("<f4", (8, 24))}),
    ):
        for name, endpoints in module.output_bindings(worker, binding.stages[stage]).items():
            dtype, shape = shapes[name]
            arrays[f"{stage}_{name}"] = np.stack([read(worker, endpoint, dtype, shape) for endpoint in endpoints])
    endpoints = binding.stages["swa"].output_endpoints
    arrays["swa"] = np.stack([read(worker, endpoint, "bf16", (32, 512)) for endpoint in endpoints]).reshape(8, 64, 512)
    np.savez_compressed(work / "intermediates.npz", **arrays)


def run_case(case, work, *, chip_level=0, stage_placements=None, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    log_target = work / "host-logs"
    log_target.mkdir(exist_ok=True)
    if not _native_host_log_directory():
        _native_set_host_log_directory(str(log_target))
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    assert profile["config_sha256"] == digest(L25_CONFIG)
    assert profile["hardware"]["core_count"] == 30 and profile["hardware"]["pe_per_core"] == 4
    for path, sha in profile["binaries"].items():
        assert digest(path) == sha
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        inputs = golden.make_inputs(case)
        expected = golden.reference(inputs)
        built = program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.enable_dep_gen = True
        config.output_prefix = str(work / "capture")
        with (
            patch.object(worker, "submit", wraps=worker.submit) as submissions,
            patch.object(
                Orchestrator, "submit_next_level_group", autospec=True, side_effect=Orchestrator.submit_next_level_group
            ) as grouped,
            patch.object(
                Orchestrator, "submit_next_level", autospec=True, side_effect=Orchestrator.submit_next_level
            ) as singles,
            patch.object(RunHandle, "wait", autospec=True, side_effect=RunHandle.wait) as waits,
        ):
            binding = program.deploy(
                worker,
                inputs,
                built=built,
                stage_placements=stage_placements,
                build_dir=work / "build",
                config=config,
                pto_isa_root=None,
                device_ids=device_ids,
            )
        assert binding.bindings.records
        counts = capture_counts(work)
        counts.update(host_submissions=submissions.call_count, completion_waits=waits.call_count)
        assert counts["runs"] == len(binding.runs)
        assert counts["next_level"] == grouped.call_count + singles.call_count
        if inputs.options["layer"] == 0:
            assert single_dispatch(counts, device_ids), counts
        specs = {
            name: dict(
                owners=list(range(len(endpoints))),
                endpoints=endpoints,
                storage_dtype="bf16" if name == "engram_y" or name.endswith("_result") else value.dtype.str,
            )
            for name, value in expected.items()
            for endpoints in (tuple(binding.outputs[name]),)
        }
        actual = collect(worker, binding, expected, specs=specs)
        checks = golden.check(actual, expected)
        _save_intermediates(worker, binding, work)
        (work / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        np.savez_compressed(work / "actual.npz", **actual)
        np.savez_compressed(work / "expected.npz", **expected)
        stages = binding.stages
        _check_attention_sources(stages["front"], stages["swa"])
        for name, rows in (stage_placements or {}).items():
            stage = stages[name]
            slots = [divmod(owner, 30) for owner in stage["owners"]] if name in ("gate", "ffn") else stage["placement"]
            for child, row in enumerate(rows):
                assert tuple(core for c, core in slots if c == child) == row
        functional = {}
        for name in ("gate", "ffn"):
            routing = np.frombuffer(
                stages[name]["routing"].host_view(), "<u8", count=120, offset=8 if name == "ffn" else 0
            ).copy()
            assert tuple(map(int, routing)) == tuple(stages[name]["owners"])
            assert set(map(int, routing)) == set(range(120))
            roots = [binding.device_ids[int(routing[r]) // 30] for r in (0, 30, 60, 90)]
            assert len(set(roots)) == 4
        if "engram_y" in expected:
            functional["engram"] = verify_handoff(worker, binding, inputs)
        evidence = dict(
            layer=inputs.options["layer"],
            case=case,
            checks=checks,
            functional=functional,
            output_names=sorted(actual),
            next_global_offset=binding.next_global_offset,
            single_dispatch=single_dispatch(counts, device_ids),
            device_ids=list(device_ids),
            stage_placements=stage_placements,
            **counts,
            chip_swimlane_level=int(config.enable_chip_swimlane),
            capture_requested=bool(config.enable_chip_swimlane),
            runtime_config=profile["config"],
            runtime_sha256=profile["config_sha256"],
        )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        graph_checks = {
            str(path.relative_to(work)): assert_front_branch_independence(path)
            for path in sorted((work / "capture").rglob("deps.json"))
        }
        assert len(graph_checks) == 4, "one actual dependency graph is required per Device"
        (work / "graph-checks.json").write_text(json.dumps(graph_checks, indent=2) + "\n")
        failures = {name: value for name, value in checks.items() if not value["passed"]}
        if failures:
            raise AssertionError(json.dumps(failures, indent=2))
        return evidence
    finally:
        worker.close()
        _flush_host_log()
        log_directory = _native_host_log_directory()
        if log_directory and Path(log_directory).resolve() != log_target.resolve():
            shutil.copytree(log_directory, log_target, dirs_exist_ok=True)
        RuntimeBuilder._LIB_DIR = previous
