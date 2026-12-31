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
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    _bounds,
    _members,
    _ordered,
    _paged_graph,
    check_index_publication,
    check_wo_calls,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    FA_GROUPS,
    expert_owners,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    collect,
    verify_retained,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span, read, same_span
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import collect as measure_host
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.strict_chain.test_strict_chain import (
    check_context,
    verify_run,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval.golden import verify_scan
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

# ── Execution ─────────────────────────

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _replace_tensor(root, index, value):
    copy = TaskArgs()
    for slot in range(root.tensor_count()):
        copy.add_tensor(value if slot == index else root.tensor(slot), root.tag(slot))
    return copy


def _check_full_entry(binding, root, inputs, placement, remap):
    query, kv = program._projection(placement)
    large = inputs.options["index_start"] != 1
    engram = inputs.engram is not None

    def validate(args, size):
        return program._validate_ranges(binding, args, large, engram, query, kv, size)

    # Use the submitted signature. HCQA.work is unrelated to the GM pool.
    # The remapped request has eight remote page readers. A full Top-512 uses four FA lanes per half.
    count = 200 if large else 96 if remap else 94
    scan = (2422 if large else 2063) + int(remap or placement.start == 1023)
    assert (root.tensor_count(), root.scalar_count()) == (scan + count + 104 * engram + 2 * remap, 0)
    pages = scan - (32 if large else 8)
    assert validate(root, count) == binding.roots
    # Model columns are read-only. Every workspace has its own writable allocation.
    for i in range(120):
        assert root.tag(80 + i) == TensorArgType.INOUT
        assert root.tag(1521 + i) == TensorArgType.INPUT
        assert root.tensor(80 + i).buffer.identity != root.tensor(1521 + i).buffer.identity
    # K216 keeps its original physical destination. Remapped K134 receives bytes on Core 143.
    meta = scan - (32 if large else 8) - 176
    assert meta == (2214 if large else 1879) + int(remap or placement.start == 1023)
    for first, scalar, shape, size, align, tag in (
        (200, DataType.BFLOAT16, (32, 512), 32768, 64, TensorArgType.OUTPUT_EXISTING),
        (meta, DataType.UINT64, (8,), 64, 8, TensorArgType.INPUT),
        (meta + 80, DataType.FLOAT32, (128,), 512, 4, TensorArgType.INPUT),
    ):
        for slot in range(first, first + 80):
            field = root.tensor(slot)
            address, length = native_span(field)
            assert length == size and address % align == 0 and root.tag(slot) == tag
            assert DataType(field.dtype) == (DataType.UINT8 if remap else scalar)
            assert tuple(field.shapes) == ((size,) if remap else shape)
        if remap:
            field = root.tensor(first)
            strides = (512, 1) if first == 200 else (1,)
            typed = Tensor(field.buffer, field.byte_offset, shape, strides, scalar)
            with pytest.raises(ValueError, match="UINT8"):
                validate(_replace_tensor(root, first, typed), count)
    if remap:
        memory = binding.worker.device_memory()
        for slot, core in ((200, 0), (meta, 143), (meta + 80, 143), (2160, 143)):
            home = memory.get_base_addr(coreid=core)
            start, length = native_span(root.tensor(slot))
            assert 0 <= start - home.base <= home.nbytes - length
        assert root.tag(2160) == TensorArgType.INOUT and root.tag(2161) == TensorArgType.INPUT
        assert root.tensor(2160).buffer.identity != root.tensor(2161).buffer.identity
    with pytest.raises(ValueError, match="pool"):
        validate(_replace_tensor(root, 360, root.tensor(401)), count)
    with pytest.raises(ValueError, match="Scan"):
        validate(root, count + 104)

    # An INT32 view has the same byte span as the approved U8 pages or selection.
    for slot in (pages, scan, scan + count - 80):
        field = root.tensor(slot)
        words = Tensor(field.buffer, field.byte_offset, (field.shapes[0] // 4,), (1,), DataType.INT32)
        with pytest.raises(ValueError, match="UINT8"):
            validate(_replace_tensor(root, slot, words), count)


def fields(binding, expected):
    """Observe only the roots sealed after the terminal wait."""
    prepared = binding.stages["scan_attention"]
    terms = prepared.terminals
    terms.verify_all(binding, prepared)
    assert terms.fields.keys() == expected.keys()
    return {
        name: dict(owners=field.owners, endpoints=field.endpoints, storage_dtype=field.dtype)
        for name, field in terms.fields.items()
    }


def _roles(binding, inputs, placement, remap):
    dense = tuple(36 * (r % 4) + r // 4 for r in range(80))
    cores = tuple(physical_core_id(o) for o in range(CORES))
    q = (0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17)
    kv = (21, 22, 24, 25, 27, 28, 26, 29, 20, 23)
    query = tuple(36 * r + c for c in q for r in range(4))
    post = binding.stages["index"]["scan_q"]
    receivers = tuple(
        core
        for sites, rows in zip(placement.sites, placement.rows, strict=True)
        for (_, core), count in zip(sites, rows, strict=True)
        if count
    )
    assert tuple(post[k].core for k in sorted(post)) == receivers
    orders = {
        201: dense,
        229: cores,
        18: tuple(36 * r + c for c in kv for r in range(4)),
        20: tuple(36 * r + c for r in range(4) for c in kv[:8]),
        61: dense,
        131: dense,
        1: dense,
        14: dense,
        226: tuple(36 * r + c for r in range(4) for c in (*q, 2, 5, 11, 14)),
        17: query,
        "qb": query,
        216: cores,
        221: cores,
        "post": (*receivers, *sorted(set(query) - set(receivers))),
        132: tuple(range(8)),
        138: tuple(c for row in placement.sites for _, c in row),
        134: tuple(physical_core_id(o) for group in FA_GROUPS for o in group),
        26: tuple(36 * r + c for r in range(4) for c in q),
        101: dense,
        234: dense,
        238: expert_owners(),
        244: expert_owners(),
    }
    if inputs.engram is not None:
        orders[104] = dense
    # Core 143 takes the first Scan, FA and Gate role. The last blocks are pure senders.
    if remap:
        orders[134] = (143, *orders[134][1:], 0)
        orders[26] = (*orders[26], 143)
        orders[238] = (143, *orders[238][1:], 0)
    groups = {}

    def add(kernel, group, rounds, members=None):
        groups[kernel, group] = (_members(binding.device_ids, orders[kernel] if members is None else members), rounds)

    for k, g, n in (
        (201, 3, 1),
        (1, 3, 1),
        (229, 4, 2),
        (18, 7, 1),
        (61, 3, 7),
        (132, 0, 1),
        (131, 3, 1),
        (226, 3, 2),
        (216, 4, 3),
        (221, 4, 7),
        (138, 24, 2),
        (234, 5, 2),
        (244, 4, 26),
    ):
        add(k, g, n)
    # The pure sender participates in the task but stays outside the compute group.
    add(134, 2, 1, orders[134][:80])
    add(238, 4, 12, orders[238][:120])
    add(238, 5, 3, (143, *dense[1:]) if remap else dense)
    if 104 in orders:
        add(104, 3, 3)
    long_context = inputs.options["index_start"] != 1
    for t in range(8):
        add(138, 8 + t, 4 if long_context or remap else 2, orders[138][15 * t : 15 * (t + 1)])
        add(
            134,
            16 + t,
            2,
            [orders[134][t * 10 + 5 * h + lane] for h in range(2) for lane in range(1, 5 if long_context else 2)],
        )
    for h in range(16):
        add(134, 32 + h, 19, orders[134][5 * h : 5 * (h + 1)])
    if remap:
        add(26, 0, 3, orders[26][:64])
    else:
        for r in range(4):
            add(26, r, 1, orders[26][16 * r : 16 * (r + 1)])
    return orders, groups


def _check_dispatch(binding, inputs, path, placements=None):
    layer = inputs.options["layer"]
    placement, _, _ = program.plan_layout(vars(inputs), placements)
    expected, groups = _roles(binding, inputs, placement, bool(placements))
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    if not folders and (path / "calendar.json").is_file():
        folders = [path]
    (folder,) = folders
    (device,) = binding.device_ids
    tasks = _paged_graph(layer, folder, expected)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return None
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1 and kernels and rounds, issues
    actual = Counter()
    records = defaultdict(list)
    for begin, end in kernels.values():
        assert begin["device_id"] == device
        task, cores = tasks[str(begin["task_id"])]
        assert cores[begin["block_idx"]] == begin["core_id"]
        if task == 101:
            records[task].append((begin, end))
            continue
        assert endpoint(begin) == endpoint(end)
        actual[task, begin["core_id"], begin["pe_id"]] += 1
        records[task].append((begin, end))
    (wo_task,) = (tid for tid, (kernel, _) in tasks.items() if kernel == 101)
    check_wo_calls(records[101], rounds, device, expected[101], wo_task, group=(6, 2))
    assert actual == Counter(
        (task, core, pe) for task, cores in tasks.values() if task != 101 for core in cores for pe in range(4)
    )
    if inputs.options.get("publish_delay_iters"):
        cache = binding.stages["cache"]
        key = SimpleNamespace(
            device_ids=binding.device_ids, cores=tuple(range(8)), outputs=cache, targets=cache["targets"]
        )
        check_index_publication(kernels, rounds, tasks, key, expected[229])
    epochs = defaultdict(set)
    for barrier in rounds:
        assert barrier["complete"]
        arrivals = barrier["arrivals"]
        labels = {tasks[str(event["task_id"])][0] for event in arrivals.values()}
        assert len(labels) == 1
        if labels == {101}:
            continue
        if groups is not None and arrivals[0]["kind"] == "group":
            sample = arrivals[0]
            label = labels.pop(), sample["group_id"]
            assert label in groups, label
            assert {endpoint(event) for event in arrivals.values()} == groups[label][0], label
            assert sample["epoch"] not in epochs[label]
            epochs[label].add(sample["epoch"])
            for rank, arrival in arrivals.items():
                release = barrier["releases"][rank]
                assert endpoint(arrival) == endpoint(release) and arrival["task_id"] == release["task_id"]
    if groups is not None:
        assert epochs.keys() == groups.keys(), (epochs.keys(), groups.keys())
        for label, found in epochs.items():
            assert len(found) == groups[label][1] == max(found) - min(found) + 1, (label, found)
    _ordered([(task, _bounds(records[task])) for task in (138, 134, 26)])
    return _bounds(kernels.values())


def _check_cache(binding, inputs, placement):
    cache = binding.stages["cache"]

    def raw(ep):
        return read(binding.worker, ep, "u1", (ep.nbytes,)).tobytes()

    records = raw(cache["records"])
    assert len(records) == 272
    for x, latent in zip(cache["X"], cache["latent"], strict=True):
        assert x.address.identity == latent.address.identity and x.address.base == latent.address.base
        assert latent.nbytes == 512 and x.nbytes == 16384 and raw(x.slice(512, 15872)) == bytes(15872)
    count = 0
    for row, targets in enumerate(cache["targets"]):
        bank, off = divmod(inputs.options["index_start"] // 2 + row, 128)
        split = int(cache["split_table"][bank]) * 128 + off
        block, within = divmod(int(cache["combined_table"][bank]) * 128 + off, 8)
        for replica in range(8):
            for j, (name, start, src, width) in enumerate(
                (
                    ("split_k", 64 * split, 0, 64),
                    ("split_s", 4 * split, 64, 4),
                    ("combined_k", 544 * block + 64 * within, 0, 64),
                    ("combined_k", 544 * block + 512 + 4 * within, 64, 4),
                )
            ):
                ep = cache[name][replica].slice(start, width)
                assert (ep.child, ep.core) == (0, replica)
                assert same_span(ep, targets[4 * replica + j])
                assert raw(ep) == records[68 * row + src : 68 * row + src + width]
                count += 1
    assert count == 128
    for token, root in enumerate(binding.stages["scan"]["selected_positions"]):
        reference = raw(root)
        for header in binding.headers[10 * token : 10 * token + 10]:
            assert raw(header) == reference
    return dict(indexer=dict(cache_targets=count), retrieval=verify_scan(binding.worker, binding, placement))


def _read_engram_layer(worker, binding, expected, specs):
    """Engram and expert results both store BF16 with an FP32 reference."""
    assert binding.worker is worker
    verify_retained(specs)
    observed = {}
    for name, value in expected.items():
        spec = specs[name]
        dtype = "bf16" if name == "engram_y" or name.endswith("_result") else value.dtype.str
        if dtype == "bf16":
            assert value.dtype.str == "<f4"
        assert spec["storage_dtype"] == dtype and len(spec["endpoints"]) == len(value)
        source = binding.stages["scan_attention"].terminals.fields[name]
        source.verify(name, spec["owners"], spec["endpoints"], value.shape[1:], dtype)
        observed[name] = np.stack([read(worker, ep, dtype, value.shape[1:]) for ep in source.endpoints])
    return observed


@contextmanager
def _measure_stage_uploads(work):
    phases = (
        (program.mla_program, "bind_mla_fields", "front"),
        (program.compressor, "bind_c2_fields", "cache_producers"),
        (program.index, "bind_index_fields", "index_projection"),
        (program.retrieval, "bind_scan_fields", "scan"),
        (program.attention, "bind_fa_fields", "attention"),
        (program.ffn, "prepare_tail", "output_ffn"),
    )
    staged = {}
    with measure_host(work, edge=True) as events, ExitStack() as trace:

        def record(method, stage):
            def call(*args, **kwargs):
                first = len(events.initializers)
                result = method(*args, **kwargs)
                staged.setdefault(stage, []).extend(events.initializers[first:])
                return result

            return call

        for module, name, stage in phases:
            trace.enter_context(patch.object(module, name, record(getattr(module, name), stage)))
        trace.enter_context(patch.object(program, "_allocate_columns", record(program._allocate_columns, "columns")))
        yield

        def signature(row):
            return tuple(row[key] for key in ("core", "offset", "nbytes", "owner", "sha256"))

        actual = Counter(signature(row) for row in events if row["op"] == "h2d" and row["memory"] == "sram")
        planned = Counter(signature(row) for rows in staged.values() for row in rows)
        assert set(staged) == {"columns", *(stage for _, _, stage in phases)}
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


def run_case(case, work, *, platform, device_id, chip_level=0, publish_delay_iters=0, remap=False):
    """Run one layer and export its verified outputs when a run root is set."""
    work.mkdir(parents=True, exist_ok=True)
    inputs = make_inputs(case)
    if case == "l2_c2_full_128k":
        check_context(inputs)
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
    built = program.build_full(build_dir=work / "build", with_engram=inputs.engram is not None)
    cores = tuple(physical_core_id(o) for o in range(CORES))
    remapped = (143, *cores[1:])
    placements = dict(q=remapped, attention=remapped, gate=remapped) if remap else None
    placement, _, _ = program.plan_layout(vars(inputs), placements)
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        with (
            _measure_stage_uploads(work) if remap else nullcontext(),
            patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        ):
            binding = program.deploy_full(
                worker,
                inputs,
                built=built,
                build_dir=work / "build",
                config=config,
                stage_placements=placements,
            )
        try:
            submit.assert_called_once()
            _check_full_entry(binding, submit.call_args.args[1], inputs, placement, remap)
            assert program.arguments(submit.call_args.args[1]) == binding.scan_producer.signature
            assert len(binding.runs) == 1 and binding.completion.finalized
            specs = fields(binding, expected)
            actual = (
                _read_engram_layer(worker, binding, expected, specs)
                if inputs.engram is not None
                else collect(worker, binding, expected, specs=specs)
            )
            checks = golden.check(actual, expected)
            if remap:
                original_checks = golden.check(actual, golden.reference(inputs))
                (work / "original-golden.json").write_text(json.dumps(original_checks, indent=2) + "\n")
                assert all(check["passed"] for check in original_checks.values()), {
                    name: check for name, check in original_checks.items() if not check["passed"]
                }
            assert all(check["passed"] for check in checks.values()), {
                name: check for name, check in checks.items() if not check["passed"]
            }
            capture = prefix.with_name(prefix.name + "-layer")
            sync_checked = bool(_check_dispatch(binding, inputs, capture, placements))
            evidence = dict(
                layer=inputs.options["layer"],
                case=case,
                checks=checks,
                functional=_check_cache(binding, inputs, placement),
                output_names=sorted(actual),
                runs=len(binding.runs),
                sync_checked=sync_checked,
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            if (base := os.environ.get("DSV41_RUN_ROOT")) and inputs.engram is None and not remap:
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


@pytest.mark.parametrize("context_name", ["short", "128k"])
def test_whole_layer(context_name, tmp_path, st_platform, st_device_ids, monkeypatch, request):
    root = Path(os.environ.get("DSV41_LAYER_WORK", tmp_path)) / "standalone" / context_name
    name = "l2_c2_full"
    monkeypatch.setenv("DSV41_FIXTURES", str(root / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(root / "layers" / name / "run"))
    level = requested_chip_level(request)
    evidence = run_case(
        name if context_name == "short" else name + "_128k",
        root / name,
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=level,
    )
    verify_run(root, 2, context_name, True, evidence, level)
