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
from simpler import WorkerSpec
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
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import check, collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

from ....common.topology import FA_GROUPS
from ...common import measurement
from ...common.dispatch_counts import capture_counts, host_counts, single_dispatch
from ...common.graph_dependencies import assert_front_branch_independence
from ...engram.runner import verify_handoff
from ...ffn import audit as ffn_audit
from ...gate import audit as gate_audit
from ...hc_ffn import audit as hc_audit
from ...mla_prolog import audit as front_audit
from ...sparse_attn import audit as swa_audit
from ...wo_input import audit as input_audit
from ...wo_projection import audit as projection_audit
from .. import context


def audit_launch(binding, arguments):
    """Decode the grouped root arguments using the compiled child manifests."""
    stages = binding.stages
    records = binding.bindings.records
    front, attention = stages["front"], stages["swa"]
    for rank, group in enumerate(FA_GROUPS):
        for lane, owner in enumerate(group):
            child, core = divmod(owner, 30)
            q, w = attention["plans"][rank // 2, rank % 2, lane][:2]
            assert q is front["outputs"]["query"]["operands"][child][core]
            assert w is front["outputs"]["window"]["operands"][child][core]
    assert records["swa"] == records["front"]
    front_audit.verify_tables(front)
    return dict(
        front=front_audit.audit(front, arguments, records["front"]),
        swa=swa_audit.check(attention, arguments),
        wo_input=input_audit.audit(stages["wo_input"], arguments, records["wo_input"]),
        wo_projection=projection_audit.check(
            binding.worker, stages["wo_projection"], arguments, producer=stages["wo_input"], records=records["wo"]
        ),
        hc_ffn=hc_audit.audit(stages["hc_ffn"], arguments, records["hc_ffn"]),
        gate=gate_audit.audit(stages["gate"], arguments, records["gate"]),
        ffn=ffn_audit.audit(stages["ffn"], arguments, records["ffn"]),
    )


def _save_intermediates(worker, binding, work):
    """Observe actual shared-path outputs to locate the first numerical divergence."""
    arrays = {}
    for name, endpoints in binding.stages["front"].outputs.items():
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
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        inputs = context.make_inputs(0, case)
        expected = context.reference(inputs)
        built = program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.enable_dep_gen = True
        config.output_prefix = str(work / "capture")
        basic = inputs.options["layer"] == 0
        with (
            measurement.collect(work),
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
        host = host_counts(work / "measurement.json")
        assert host["host_submissions"] == submissions.call_count
        assert host["completion_waits"] == waits.call_count
        assert host["grouped"] == grouped.call_count == 1
        assert host["singles"] == singles.call_count == 0
        assert host["h2d_calls"] > 0 and host["h2d_bytes"] > 0
        assert host["gm_h2d_bytes"] == host["gm_tensor_views"] == 0
        assert not host["unmatched_addresses"]
        cores = host["sram_per_core"]
        assert set(cores) == {f"{device}/{core}" for device in device_ids for core in range(30)}
        assert all(0 < core["high_water"] <= core["capacity"] for core in cores.values())
        assert single_dispatch(counts, device_ids), counts
        assert counts["copy"] == counts["directory"] == counts["bind"] == counts["unclassified"] == 0
        active = int("engram" in binding.bindings.records)
        senders = 40 if binding.stages["wo_projection"]["exchange"] else 0
        assert (counts["tasks"], counts["blocks"]) == (64 + 4 * active, 1360 + 80 * active + senders), counts
        if active:
            assert counts["by_kernel"]["104"] == dict(role="compute", tasks=4, blocks=80)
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
        checks = check(actual, expected)
        assert len(checks) == (110 if basic else 111)
        _save_intermediates(worker, binding, work)
        (work / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        np.savez_compressed(work / "actual.npz", **actual)
        np.savez_compressed(work / "expected.npz", **expected)
        stages = binding.stages
        audit = audit_launch(binding, grouped.call_args.args[2])
        (work / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        for name, rows in (stage_placements or {}).items():
            stage = stages[name]
            slots = [divmod(owner, 30) for owner in stage["owners"]] if name in ("gate", "ffn") else stage["placement"]
            for child, row in enumerate(rows):
                assert tuple(core for c, core in slots if c == child) == row
        functional = dict(attention_sources=True, gate_ffn_devices=True)
        for name in ("gate", "ffn"):
            routing = stages[name]["owners"]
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
            single_dispatch=single_dispatch(counts, device_ids),
            device_ids=list(device_ids),
            stage_placements=stage_placements,
            **counts,
            chip_swimlane_level=int(config.enable_chip_swimlane),
            capture_requested=bool(config.enable_chip_swimlane),
            runtime_config=profile["config"],
            runtime_sha256=profile["config_sha256"],
        )
        if isinstance(binding, program.MixedBinding):
            evidence["next_global_offset"] = binding.next_global_offset
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        check_graphs(work, engram=bool(active))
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


def check_graphs(work, *, engram=False):
    graph_checks = {
        str(path.relative_to(work)): assert_front_branch_independence(path)
        for path in sorted((work / "capture").rglob("deps.json"))
    }
    assert len(graph_checks) == 4, "one actual dependency graph is required per Device"
    for name in graph_checks:
        doc = json.loads((work / name).read_bytes())
        indexes = {kid: str(t["task_id"]) for t in doc["tasks"] for kid in t["kernel_ids"] if kid > 0}
        assert (104 in indexes) == engram
        if engram:
            edges = [(str(edge["pred"]), str(edge["succ"])) for edge in doc["edges"] if edge["source"] == "explicit"]
            assert edges.count((indexes[104], indexes[201])) == 1
    (work / "graph-checks.json").write_text(json.dumps(graph_checks, indent=2) + "\n")
