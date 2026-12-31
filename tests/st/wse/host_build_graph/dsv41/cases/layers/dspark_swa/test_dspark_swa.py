# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Draft K7 history, attention and HC numerical and synchronization checks."""

import json
import os
import uuid
from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, RunPreparationRefused, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import graph_dependencies as task_barrier
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    DEFAULT_CORE_IDS,
    FA_GROUPS,
    cores_for,
    interleaved_owner,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.golden import draft_moe, reference
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.inputs import make_params
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn.golden import measure
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import select_from_logits
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_cache.test_window_cache import (
    check_window_shards,
    check_window_sums,
)
from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa import program as swa
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.lm_head.program import encode_bf16, read_bytes

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _check(actual, expected, params, n):
    slots = params["slots"]
    mask = np.any(actual["window"] != params["initial"], axis=1)
    np.testing.assert_array_equal(np.flatnonzero(mask), np.sort(np.r_[slots[8 : 8 + n], slots[16:]]))
    np.testing.assert_array_equal(actual["window"], expected["window"])
    np.testing.assert_array_equal(actual["history"], expected["history"][slots[: 8 + n]])
    for key in ("swa", "post_z", "xffn", "ffn_coeff"):
        for row, (a, b) in enumerate(zip(actual[key][:7], expected[key][:7], strict=True)):
            diff = np.linalg.norm(a.astype("f8") - b)
            norm = np.linalg.norm(b.astype("f8"))
            assert np.isfinite(a).all() and diff <= 0.008 * norm, (key, row, diff, norm)
    np.testing.assert_array_equal(actual["swa"][7], 0)


def _upload(worker, layer, x, pre, c):
    # Only the three request columns are writable between confirmed waits.
    for i, endpoints in enumerate(zip(layer["x"], layer["mix"], layer["c"], strict=True)):
        cols = slice(i * 64, (i + 1) * 64)
        for ep, payload in zip(
            endpoints, (encode_bf16(x[..., cols]), pre.tobytes(), encode_bf16(c[:, cols])), strict=True
        ):
            assert len(payload) == ep.nbytes
            host = worker.create_buffer(ep.nbytes)
            try:
                host.host_view()[:] = payload
                worker.copy_to(ep.address, host)
            finally:
                worker.release_buffer(host)


def _prepare(worker, cores, n, params, kernels, path):
    memory = worker.device_memory()
    swa.require_worker(worker)
    with SramBinding(worker) as batch:
        padding = memory.alloc_local((cores[20],), shape=(512,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, padding)
        columns, b = swa.prepare_attention(batch, n, params, cores)
        chip = swa.build_attention(columns, n, kernels=kernels, build_dir=path)
        registration = swa.DraftRegistration(worker, chip)
        batch.callback(registration.retire)
        tags = Counter(columns.args.tag(i) for i in range(columns.args.tensor_count()))
        assert tags == {TensorArgType.OUTPUT_EXISTING: 688, TensorArgType.INOUT: 1312, TensorArgType.INPUT: 648}
    return b, batch, registration, columns.args


def _check_history(worker, b, n, replay, expected):
    assert len(b["history_slots"]) == 8 + n

    def offset(ep):
        return ep.address.base - worker.device_memory().get_base_addr(coreid=ep.core).base

    assert len({offset(ep) for ep in b["hist_dst"]}) > 1
    for ep in b["history_workspace"][80:]:
        np.testing.assert_array_equal(np.frombuffer(read_bytes(worker, ep.address, 8), "<u4"), [2048 * replay] * 2)
    for ep in b["window"]:
        np.testing.assert_array_equal(
            np.frombuffer(read_bytes(worker, ep.address, ep.nbytes), "u1").reshape(256, 544), expected["window"]
        )


def test_draft_attention(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    rng = np.random.default_rng(456)
    x = bf16(rng.standard_normal((8, 4, 5120)))
    pre = rng.uniform(0.15, 0.85, (8, 4)).astype("f4")
    c = bf16(rng.standard_normal((8, 5120)))
    kernels = swa.attention_children(build_dir=tmp_path / "kernels")
    assert len(kernels) == len({k for k, _ in kernels}) and {229, 231} <= {k for k, _ in kernels}
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for layer, n in enumerate((4, 1, 8)):
            cores = list(DEFAULT_CORE_IDS)
            if layer == 0:
                cores[0], cores[20] = cores[20], cores[0]
            params = make_params(layer)
            expected = reference(x, pre, c, n, params)
            folder = tmp_path / f"layer{layer}"
            b, batch, registration, args = _prepare(worker, tuple(cores), n, params, kernels, folder)
            try:

                def run(name, query, candidate):
                    path = folder / name
                    config = CallConfig()
                    config.output_prefix = str(path)
                    config.enable_dep_gen = True
                    swa.require_worker(worker)
                    _upload(worker, b, query, pre, candidate)
                    batch.wait(batch.launch(registration.handle, args, config), timeout=1200)
                    return swa.collect_attention(worker, b, diagnostics=True)

                padded = c.copy()
                padded[n:] = 0
                actual = run("query", x, padded)
                _check(actual, expected, params, n)
                _check_history(worker, b, n, 1, expected)
                path = folder / "query"
                graph = json.loads((path / "deps.json").read_bytes())
                events, headers, issues = read_records(
                    path, folders=[path], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
                )
                stamps, rounds = associate(events, issues)
                assert not issues and len(headers) == 1, issues
                check_attention_tasks(graph, stamps, rounds, st_device_ids[0], valid_rows=n, placement=cores)
                if layer == 0:
                    changed = x.copy()
                    changed[7] *= -4
                    replay = run("pad", changed, c)
                    _check_history(worker, b, n, 2, expected)
                    for key in ("swa", "post_z", "xffn", "ffn_coeff"):
                        np.testing.assert_array_equal(replay[key][:7], actual[key][:7])
                    changed[6] *= -1
                    late = run("late", changed, c)
                    _check_history(worker, b, n, 3, dict(window=late["window"]))
                    np.testing.assert_array_equal(late["history"], actual["history"])
                    np.testing.assert_array_equal(late["swa"][7], 0)
                    assert not np.array_equal(late["swa"][0], actual["swa"][0])
            except BaseException:
                registration.finish(batch, failed=True)
                raise
            registration.finish(batch)


def check_attention_tasks(graph, kernels, rounds, device, *, valid_rows, placement=DEFAULT_CORE_IDS):
    """Use task instances to distinguish history/query KV and repeated layers in one Run."""
    order = (231, 18, 20, 221, 201, 229, 1, 14, 18, 20, 221, 226, 17, 216, 134, 26, 101, 234)
    tasks = graph["tasks"]
    ids = [str(t["task_id"]) for t in tasks]
    roles = [t["kernel_ids"][0] for t in tasks]
    starts = [i for i, k in enumerate(roles) if k == 231]
    assert len(starts) in (1, 3)
    intervals = defaultdict(list)
    for begin, end in kernels.values():
        assert endpoint(begin) == endpoint(end)
        intervals[str(begin["task_id"])].append((begin, end))
    by_task = defaultdict(list)
    for barrier in rounds:
        assert barrier["complete"]
        by_task[str(barrier["arrivals"][0]["task_id"])].append(barrier)
    edges = {(str(e["pred"]), str(e["succ"])) for e in graph["edges"]}

    def ordered(*chain):
        assert set(pairwise(chain)) <= edges, (chain, edges)
        task_barrier._ordered([(tid, task_barrier._bounds(intervals[tid])) for tid in chain])

    dense = tuple(placement[interleaved_owner(i)] for i in range(80))
    kv = tuple(placement[interleaved_owner(i)] for i in range(80, 120))
    groups = {
        201: (1, dense, 2),  # Retire the preceding launch and publish the counter reset.
        229: (4, placement, 2),
        18: (7, kv, 1),
        1: (1, dense, 1),
        226: (1, dense, 2),
        216: (4, placement, 3),
        221: (4, placement, 7),
        26: (0, dense[:64], 1),
        101: (5, dense, 2),
        234: (6, dense, 2),
    }
    for start in starts:
        assert tuple(roles[start : start + len(order)]) == order
        stage = ids[start : start + len(order)]
        for chain in ((0, 1, 2, 3, 10, 14), (4, 5, 8, 9, 10), (4, 6, 7, 11, 12, 13, 14), (14, 15, 16, 17)):
            ordered(*(stage[i] for i in chain))
        check_window_sums(graph, stage[1], stage[2], valid_rows)
        check_window_sums(graph, stage[8], stage[9], 7)
        check_window_shards(graph, stage[2], stage[3], valid_rows)
        check_window_shards(graph, stage[9], stage[10], 7)
        assert (stage[3], stage[4]) not in edges
        assert (stage[10], stage[13]) not in edges and (stage[13], stage[10]) not in edges
        if len(starts) == 3:
            ordered(ids[roles.index(236)], stage[0])
            ordered(ids[start - 1], stage[4])
            ordered(stage[-1], ids[start + len(order)])
        for i, (role, tid) in enumerate(zip(order, stage, strict=True)):
            runs = intervals[tid]
            assert len(runs) == 4 * tasks[start + i]["block_num"] == len({endpoint(a) for a, _ in runs})
            if role == 231:
                assert all(a["core_id"] == placement[interleaved_owner(a["block_idx"])] for a, _ in runs)
            selected = []
            for barrier in by_task[tid]:
                arrivals = tuple(barrier["arrivals"].values())
                first = arrivals[0]
                assert {str(a["task_id"]) for a in arrivals} == {tid}
                members = {endpoint(a) for a in arrivals}
                if first["kind"] == "block":
                    assert members == task_barrier._members((device,), (first["core_id"],))
                if first["kind"] != "group":
                    continue
                if role == 134:
                    assert first["group_id"] in {2, *range(32, 48)}
                else:
                    assert first["group_id"] == groups[role][0]
                    assert members == task_barrier._members((device,), groups[role][1])
                selected.append(barrier)
            if role == 134:
                cores = tuple(tuple(placement[owner] for owner in team) for team in FA_GROUPS)
                task_barrier._check_paged_attention(selected, (device,), cores)
            elif role in groups:
                assert len(selected) == groups[role][2], (tid, role, len(selected))


def check_moe(folder, device, *, cores=None):
    graph = json.loads((folder / "deps.json").read_bytes())
    assert len(graph["tasks"]) == 3
    rows, headers, issues = read_records(
        folder, folders=[folder], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1, issues
    check_moe_tasks(graph, kernels, rounds, device, cores=cores)


def _data_edges(graph, gate, ffn, combine, hc):
    # Depgen numbers tensor arguments across blocks. Check every view, including
    # the twenty ranks which only participate in Down and the collective.
    expected = {}
    for rank in range(80):
        if hc is not None:
            expected[hc, gate, rank * 8] = 1024
            expected[hc, combine, rank * 9 + 5] = 4096
            expected[hc, combine, rank * 9 + 6] = 768
        expected[gate, ffn, rank * 7] = 40
        expected[gate, ffn, rank * 7 + 1] = 42240 if rank < 60 else 64
        expected[gate, combine, rank * 9] = 192
        expected[gate, combine, rank * 9 + 1] = 40
        expected[ffn, combine, rank * 9 + 2] = 2048
    for edge in graph["edges"]:
        pred, succ = str(edge["pred"]), str(edge["succ"])
        if pred not in (hc, gate, ffn) or succ not in (gate, ffn, combine):
            continue
        assert edge["source"] == "tensormap" and edge["overlap"] == "covered"
        size = expected.pop((pred, succ, edge["arg"]))
        if pred == hc:
            dtype, shape = {
                1024: ("BFLOAT16", [8, 64]),
                4096: ("BFLOAT16", [8, 4, 64]),
                768: ("FLOAT32", [8, 24]),
            }[size]
        else:
            dtype, shape = "UINT8", [size]
        assert edge["consumer_dtype"] == dtype
        assert edge["producer_shape"] == edge["consumer_shape"] == shape
        assert edge["producer_start_offset"] == edge["consumer_start_offset"]
    assert not expected, expected


def check_moe_tasks(graph, kernels, rounds, device, *, cores=None):
    """Check task instances separately when K238/K244/K136 recur across Draft layers."""
    cores = cores_for(80, None) if cores is None else tuple(cores)
    assert len(cores) == len(set(cores)) == 80
    counts = {238: 5, 244: 4, 136: 1}
    ids = {}
    tasks = sorted(graph["tasks"], key=lambda t: int(t["task_id"]))
    for task in tasks:
        selected = set(task["kernel_ids"]).intersection(counts)
        if selected:
            assert task["scope"] == "auto" and task["block_num"] == 80
            (kernel,) = selected
            ids[str(task["task_id"])] = kernel
    assert len(ids) in (3, 9) and list(ids.values()) == list(counts) * (len(ids) // 3)
    records = defaultdict(list)
    for begin, end in kernels.values():
        task = str(begin["task_id"])
        if task in ids:
            assert begin["core_id"] == cores[begin["block_idx"]]
            records[task].append((begin, end))
    for task in ids:
        assert len(records[task]) == 320
        assert {endpoint(b) for b, _ in records[task]} == task_barrier._members((device,), cores)
    hc = [str(t["task_id"]) for t in tasks if 234 in t["kernel_ids"]]
    if len(graph["tasks"]) != 3:
        assert len(hc) == len(ids) // 3
    ordered = list(ids)
    for start in range(0, len(ordered), 3):
        layer = ordered[start : start + 3]
        _data_edges(graph, *layer, hc[start // 3] if hc else None)
        task_barrier._ordered([(task, task_barrier._bounds(records[task])) for task in layer])
    actual = Counter()
    for barrier in rounds:
        first = barrier["arrivals"][0]
        task = str(first["task_id"])
        if task not in ids:
            continue
        assert barrier["complete"] and first["kind"] == "block"
        rank = first["block_idx"]
        members = {endpoint(event) for event in barrier["arrivals"].values()}
        assert members == task_barrier._members((device,), (cores[rank],))
        actual[task, rank] += 1
    assert actual == Counter({(t, r): counts[k] for t, k in ids.items() for r in range(80)})


def test_draft_ranking():
    logits = np.zeros((1, 128), "f4")
    logits[0, 127] = 1
    bias = np.zeros(128, "f4")
    bias[[9, 17]] = 7
    choices, weights = select_from_logits(logits, bias)
    np.testing.assert_array_equal(choices, [[9, 17, 127]])
    a, b = np.sqrt(np.logaddexp(0, [0, 1]))
    np.testing.assert_allclose(weights, 1.5 * np.array([[a, a, b]]) / (2 * a + b))


def _check_draft(actual, inputs, expected):
    np.testing.assert_array_equal(actual["choices"], expected["choices"])
    np.testing.assert_allclose(actual["weights"], expected["weights"], atol=1e-5)
    np.testing.assert_allclose(actual["weights"][:7].sum(axis=-1), 1.5, atol=1e-6)
    np.testing.assert_array_equal(actual["pre_mix"], expected["pre_mix"])
    for name in ("local", "shared"):
        assert actual[name].shape == expected[name].shape
        if not len(expected[name]):
            continue
        for i, kind in enumerate(("codes", "scales")):
            np.testing.assert_array_equal(actual[name + "_input"][i], expected[name + "_input"][i])
            check = measure(actual[name + "_hidden"][i], expected[name + "_hidden"][i], kind)
            assert check["passed"], check
        check = measure(actual[name], expected[name], "result")
        assert check["passed"], check
    np.testing.assert_array_equal(actual["x"][7], 0)
    for x, ref in zip(actual["x"][:7], expected["x"][:7], strict=True):
        assert np.linalg.norm(x - ref) <= 0.008 * np.linalg.norm(ref)
    expected_map = np.full(8, -1, "i4")
    expected_map[expected["local_tokens"]] = np.arange(len(expected["local_tokens"])) + len(inputs["external"][0])
    np.testing.assert_array_equal(actual["rows"], expected_map)

    # Stream zero has no residual and unit post weight. Its BF16 result exposes both rounding points.
    routed = np.zeros((7, 5120), "f4")
    for t in range(7):
        for expert, scale in zip(actual["choices"][t], actual["weights"][t], strict=True):
            if expert == inputs["local_expert"]:
                values = actual["local"][expected_map[t]]
            else:
                (index,) = np.flatnonzero(inputs["remote_ids"][t] == expert)
                values = inputs["remote"][t, index]
            routed[t] += scale * values
    combined = bf16(bf16(routed) + actual["shared"])
    assert np.any(combined != bf16(routed + actual["shared"]))
    np.testing.assert_array_equal(actual["x"][:7, 0], combined)


def _check_empty_replay(worker, program, post_z, xffn, coeff, inputs, previous):
    swa.require_worker(worker)
    with SramBinding(worker) as batch:
        binding = swa.prepare_moe(batch, post_z, xffn, coeff, ffn.prepare_draft_inputs(batch, inputs))
        args = swa.moe_arguments(binding)
        registration = swa.DraftRegistration(worker, program)
        batch.callback(registration.retire)

    def values(field, rank):
        ep = binding[field][rank]
        return read_bytes(worker, ep.address, ep.nbytes)

    try:
        # Truncation of the final FFN workspace or EP return must precede even Gate table initialization.
        for slot, size in ((5, 64), (11, 3 * 1024 + 95)):
            groups = list(binding["root"])
            groups[slot] = (*groups[slot][:-1], groups[slot][-1].slice(0, size))
            bad = swa.moe_arguments(dict(binding, root=groups))
            with pytest.raises(RunPreparationRefused, match="dispatch_id=0"):
                worker.submit(registration.handle, bad, CallConfig()).wait(timeout=300)
            assert not any(values("gate_workspace", 0))
        for _ in range(2):
            batch.wait(batch.launch(registration.handle, args), timeout=300)
            recovered = swa.collect_moe(worker, binding)
            for name in ("x", "pre_mix", "choices", "weights"):
                np.testing.assert_array_equal(recovered[name], previous[name])

        # The empty routed panel borders shared data. Check the complete zero spans,
        # the adjoining shared tail, and the pre_mix copy beside each X output.
        for rank in range(80):
            assert values("pre_mix", rank) == previous["pre_mix"].tobytes()
            packed = values("packed", rank)
            if 24 <= rank < 60:
                assert not any(packed[7 * 5120 : 8 * 5120]) and not any(packed[-160:])
            else:
                assert not any(packed)
            hidden = values("hidden", rank)
            size = 8 * (2304 + 72)
            assert not any(hidden[:size]) and not any(hidden[size + 7 * 2304 : size + 8 * 2304])
            assert not any(hidden[-72:]) and not any(values("down", rank)[:1024])
    except BaseException:
        registration.finish(batch, failed=True)
        raise
    registration.finish(batch)


def test_draft_moe(st_platform, st_device_ids, tmp_path, monkeypatch):
    rng = np.random.default_rng(414)
    post_z = bf16(rng.normal(size=(8, 4, 5120)))
    xffn = bf16(rng.normal(size=(8, 5120)))
    coeff = rng.normal(size=(8, 24)).astype("f4")
    coeff[:, 4] = 1
    coeff[:, 8::4] = 0
    xffn[:, 0] = [-1, 1, -1, 1, -1, 1, -1, 10]
    weights = np.zeros((128, 5120), "f4")
    weights[75, 0] = 1
    bias = np.zeros(128, "f4")
    bias[[127, 9]] = 5
    mixed = dict(local_expert=75, gate_params=(weights, bias))
    # Without a ranking bias the 21 selected IDs span all four score partitions.
    unbiased = (bf16(rng.normal(0, 0.003, (128, 5120))), np.zeros(128, "f4"))
    empty = dict(request=False, local_expert=89, gate_params=unbiased)
    swapped = list(DEFAULT_CORE_IDS)
    swapped[0], swapped[30] = swapped[30], swapped[0]
    spare = list(DEFAULT_CORE_IDS)
    spare[0], spare[119] = spare[119], spare[0]
    spare[30], spare[89] = spare[89], spare[30]
    cases = [({}, 8, None), (mixed, 4, None), (mixed, 4, swapped), (mixed, 4, spare), (empty, 0, None)]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        program = ffn.build_draft_moe(build_dir=tmp_path)
        shared = baseline = None
        for index, (options, count, placement) in enumerate(cases):
            inputs, expected = draft_moe(post_z, xffn, coeff, seed=415, **options)
            assert len(expected["local"]) == count
            folder = tmp_path / f"dispatch-{index}-{count}"
            with monkeypatch.context() as capture:
                capture.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
                if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
                    capture.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
                    capture.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
                config = CallConfig()
                config.enable_dep_gen = True
                config.output_prefix = str(folder)
                actual = swa.run_moe(
                    worker,
                    program,
                    post_z,
                    xffn,
                    coeff,
                    inputs=inputs,
                    observe=True,
                    config=config,
                    placement=placement,
                )
                mapping = DEFAULT_CORE_IDS if placement is None else placement
                cores = tuple(mapping[interleaved_owner(r)] for r in range(80))
                check_moe(folder, st_device_ids[0], cores=cores)
                assert not worker._fixed_allocations
            _check_draft(actual, inputs, expected)
            if shared is None:
                shared = actual["shared"]
            np.testing.assert_array_equal(actual["shared"], shared)
            if options is empty:
                np.testing.assert_array_equal(np.unique(actual["choices"][:7] // 32), np.arange(4))
            if options is mixed:
                np.testing.assert_array_equal(actual["choices"][:7, :2], np.tile([9, 127], (7, 1)))
                np.testing.assert_array_equal(actual["choices"][:7, 2], [0, 75, 0, 75, 0, 75, 0])
                if placement is not None:
                    assert baseline is not None
                    for name in ("x", "pre_mix", "choices", "weights"):
                        np.testing.assert_array_equal(actual[name], baseline[name])
                    continue
                baseline = actual
                pad = xffn.copy()
                pad[7] = -100
                changed = swa.run_moe(worker, program, post_z, pad, coeff, inputs=inputs)
                for name in ("x", "pre_mix", "choices", "weights"):
                    np.testing.assert_array_equal(changed[name], actual[name])

        missing = dict(inputs, remote_ids=inputs["remote_ids"].copy())
        missing["remote_ids"][0, 0] = -1
        with pytest.raises(ValueError, match="Gate selection"):
            swa.run_moe(worker, program, post_z, xffn, coeff, inputs=missing)
        assert not worker._fixed_allocations
        invalid = dict(inputs, external=(np.zeros((2, 5120), "u1"), np.zeros((2, 160), "u1")))
        with pytest.raises(ValueError, match="capacity"):
            swa.run_moe(worker, program, post_z, xffn, coeff, inputs=invalid)
        assert not worker._fixed_allocations
        _check_empty_replay(worker, program, post_z, xffn, coeff, inputs, actual)
        assert not worker._fixed_allocations
