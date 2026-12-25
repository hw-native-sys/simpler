# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Complete original layer cases and actual output export for successors."""

import json
import os
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import (
    audit_layer_arguments,
    collect,
    tail_fields,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect as measure_host
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_layer
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    LI_GROUPS,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, FA_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program

from ...common.native_validation import verify_full_scan
from .. import context
from . import golden


def fields(binding, expected):
    """List every original terminal owner, preserving its golden owner order."""
    specs = tail_fields(binding, expected)
    for name in set(expected) - set(specs):
        dtype = expected[name].dtype.str
        if name == "selected_positions":
            owners = [group[0] for group in LI_GROUPS]
            endpoints = tuple(binding.outputs[name][r] for r in owners)
        elif name == "c2_state":
            owners = list(range(8))
            endpoints = tuple(binding.outputs[name]["endpoints"][r] for r in owners)
        elif name in ("split_k", "split_s", "combined_k"):
            owners = list(range(8))
            endpoints = tuple(binding.outputs["index_cache"][name]["endpoints"][r] for r in owners)
        elif name in ("compressed_pages", "combined_pages"):
            cache = (
                binding.outputs["main_cache"]["pages"]
                if name == "compressed_pages"
                else (binding.outputs["index_cache"]["combined_pages"])
            )
            owners, endpoints = [0], (cache["endpoints"][0],)
        elif name == "compressed_pool":
            pool = binding.outputs["main_cache"]["pool"]
            owners = [2**32 - 1]
            endpoints = (Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0]),)
        else:
            raise ValueError(f"unmapped source terminal output: {name}")
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


@contextmanager
def _measure_stage_uploads(work):
    phases = (
        (program, "prepare_front", "front"),
        (program.cache_producers, "prepare", "cache_producers"),
        (program.index_qw, "prepare", "index_projection"),
        (program.edge, "prepare_attention", "scan_attention"),
        (program, "prepare_tail", "output_ffn"),
    )
    staged = {}
    with measure_host(work, edge=True) as events, ExitStack() as trace:

        def record(method, stage):
            def call(*args, **kwargs):
                first = len(events.initializers)
                result = method(*args, **kwargs)
                staged[stage] = events.initializers[first:]
                return result

            return call

        for module, name, stage in phases:
            trace.enter_context(patch.object(module, name, record(getattr(module, name), stage)))
        yield

        def signature(row):
            return tuple(row[key] for key in ("core", "offset", "nbytes", "owner", "sha256"))

        actual = Counter(signature(row) for row in events if row["op"] == "h2d" and row["memory"] == "sram")
        planned = Counter(signature(row) for rows in staged.values() for row in rows)
        assert set(staged) == {stage for _, _, stage in phases}
        assert all(staged.values())
        assert planned == actual == Counter(map(signature, events.initializers))
        (work / "stage-uploads.json").write_text(
            json.dumps(
                {
                    stage: dict(calls=len(rows), bytes=sum(row["nbytes"] for row in rows))
                    for stage, rows in staged.items()
                },
                indent=2,
            )
            + "\n"
        )


def run_case(case, work, *, platform, device_id, chip_level=0, remap=False, publish_delay_iters=0):
    """Run one layer and export its verified outputs when a run root is set."""
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(2, case)
    if publish_delay_iters:
        inputs.options["publish_delay_iters"] = publish_delay_iters
    expected = context.reference(inputs)
    config = CallConfig()
    config.enable_dep_gen = True
    config.enable_chip_swimlane = 2 if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1" else chip_level
    capture_root = os.environ.get("DSV41_REVIEW_CAPTURE")
    name = f"{case}-remapped" if remap else case
    prefix = Path(capture_root) / name if capture_root else work / "capture"
    config.output_prefix = str(prefix)
    built = program.build(build_dir=work / "build")
    cores = tuple(physical_core_id(o) for o in range(CORES))
    remapped = (143, *cores[1:])
    stage_placements = dict(q=remapped, attention=remapped, gate=remapped) if remap else None
    with Worker(level=2, platform=platform, runtime="host_build_graph", device_id=device_id) as worker:
        worker.init()
        with (
            _measure_stage_uploads(work) if remap else nullcontext(),
            patch.object(worker, "submit", wraps=worker.submit) as submit,
        ):
            binding = program.deploy(
                worker,
                inputs,
                built=built,
                build_dir=work / "build",
                config=config,
                stage_placements=stage_placements,
            )
        try:
            submit.assert_called_once()
            assert binding.stages["key"].arguments.scalar(8) == publish_delay_iters
            audit_layer_arguments(binding, submit.call_args.args[1])
            assert len(binding.runs) == 1 and binding.completion.finalized
            specs = fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            checks = golden.check(actual, expected)
            assert all(check["passed"] for check in checks.values()), {
                name: check for name, check in checks.items() if not check["passed"]
            }
            capture = prefix.with_name(prefix.name + "-layer")
            calendar = json.loads((capture / "calendar.json").read_text())
            used = {core for core, row in enumerate(calendar["cores"]) if row}
            assert used == (set(cores) | {143} if remap else set(cores))
            graph = json.loads((capture / "deps.json").read_text())
            layout = remapped if remap else cores
            stages = {}
            for kernel, expected_cores in (
                (138, set(layout)),
                (134, {layout[owner] for group in FA_GROUPS for owner in group}),
            ):
                (stage,) = (task for task in graph["tasks"] if task["kernel_ids"][0] == kernel)
                assert stage["block_num"] == len(expected_cores)
                stages[kernel] = stage["task_id"]
                assert {
                    core
                    for core, row in enumerate(calendar["cores"])
                    if any(str(job["task"]) == stage["task_id"] for job in row)
                } == expected_cores
            assert (stages[138], stages[134]) in {(edge["pred"], edge["succ"]) for edge in graph["edges"]}
            sync_checked = check_layer(binding, inputs.options["layer"])
            evidence = dict(
                layer=inputs.options["layer"],
                case=case,
                checks=checks,
                functional=dict(
                    indexer=verify_indexer(binding),
                    retrieval=verify_full_scan(worker, binding.stages["retrieval"]),
                ),
                output_names=sorted(actual),
                runs=len(binding.runs),
                sync_checked=sync_checked,
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            if (base := os.environ.get("DSV41_RUN_ROOT")) and not remap:
                profile, topology = direct_profile(worker, device_id)
                checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
                manifest = export_layer(
                    binding,
                    Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", Path(base) / "layers" / case / "run")),
                    layer=inputs.options["layer"],
                    case=case,
                    fields=specs,
                    expected=expected,
                    profile=profile,
                    topology=topology,
                    target=target_fingerprint(checkout),
                    provenance=inputs.incoming.get("provenance", ()),
                )
                evidence.update(native_run_id=manifest["run_id"], topology=topology)
            (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            return evidence
        finally:
            binding.batch.close()


def _successor(expected):
    from ...common.golden.generated_inputs import generated  # noqa: PLC0415
    from ..l3_c2_reuse import golden as successor_golden  # noqa: PLC0415

    # Only the independent L2 reference enters the L3 reference.
    inputs = golden.make_inputs("l2_c2_full")
    inputs.options.update(layer=3, rotated_cache_by_layer={"3": str(generated("window-3"))})
    headers = expected["selected_positions"].view("<i4").reshape(8, 513)
    inputs.incoming = dict(
        table=expected["compressed_pages"].view("<u4").reshape(-1),
        pool=expected["compressed_pool"][0],
        ids=[row[1 : 1 + row[0]] for row in headers],
    )
    target = successor_golden.reference(inputs)
    return inputs, target


def run_pair(work, *, platform, device_id, chip_level=0):
    from ....layers.l3_c2_reuse import program as successor  # noqa: PLC0415
    from ....multilayers.l2_l3 import program as pair  # noqa: PLC0415
    from ..l3_c2_reuse import golden as successor_golden  # noqa: PLC0415

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(2, "l2_c2_full")
    expected = context.reference(inputs)
    reader, target = _successor(expected)
    root = work / "build"
    built = {2: program.build(build_dir=root / "l2"), 3: successor.build(build_dir=root / "l3")}
    config = CallConfig()
    config.output_prefix = str(work / "capture")
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    with Worker(level=2, platform=platform, runtime="host_build_graph", device_id=device_id) as worker:
        worker.init()
        profile, topology = direct_profile(worker, device_id)

        def accept(producer):
            return export_layer(
                producer,
                work / "producer",
                layer=2,
                case="l2_c2_full",
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )

        chain = pair.deploy(
            worker,
            {2: inputs, 3: reader},
            built=built,
            build_dir=root,
            device_ids=(device_id,),
            config=config,
            accept=accept,
        )
        try:
            producer, result = chain.layers.values()
            assert producer.batch is result.batch is chain.batch
            assert len(producer.runs) == len(result.runs) == 1
            actual = collect(worker, result, target, specs=tail_fields(result, target))
            checks = successor_golden.check(actual, target)
            assert checks and all(test["passed"] for test in checks.values())
        finally:
            chain.close()
        assert not worker._fixed_allocations
        program.edge.check_pool(worker, vars(inputs))
