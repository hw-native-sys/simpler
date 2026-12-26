# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU coverage for the two-card low-latency replay and its offline reports."""

import json
import traceback
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler import worker as worker_mod
from simpler.worker import RunHandle, Worker

from tests.st.a5.host_build_graph.deepseek_v41_full_model import main as full_model
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import measure
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import test_ds4_1_lowlat_2card as lowlat


@pytest.mark.parametrize("rounds, level, deps", [(1, 2, True), (2, 0, False)])
def test_replay_diagnostics_follow_round_count(rounds, level, deps):
    flags = {"--rounds": rounds, "--enable-chip-swimlane": 2, "--enable-dep-gen": True}
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name, default: flags.get(name, default)))
    options = lowlat.replay_options(request)
    assert options == {"rounds": rounds, "enable_chip_swimlane": level, "enable_dep_gen": deps}


def test_requested_graph_must_exist_and_match_on_both_ranks(tmp_path):
    _, _, edges = lowlat.schedule()
    paths = [tmp_path / "round0" / f"rank{i}" / "d0" / "deps.json" for i in range(2)]
    for path in paths:
        path.parent.mkdir(parents=True)
    graph = json.dumps({"edges": [{"pred": str(a), "succ": str(b)} for a, b in edges]})
    paths[0].write_text(graph)
    with pytest.raises(FileNotFoundError, match="rank1/d0/deps.json"):
        lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=True)
    assert not list(tmp_path.rglob("handoffs.json"))
    paths[1].write_text('{"edges": []}')
    with pytest.raises(AssertionError, match="rank1/d0/deps.json"):
        lowlat.audit(tmp_path, chip_swimlane=0, dep_gen=True)
    paths[1].write_text(graph)
    lowlat.audit(tmp_path, chip_swimlane=0, dep_gen=True)


@pytest.mark.parametrize("counts", [{"gated_invocations": 1}, {"invocations": 2}])
def test_incompatible_capture_preserves_previous_report(tmp_path, counts):
    (tmp_path / "run.json").write_text(json.dumps({"devices": [6, 3], "level": 2, **counts}))
    summaries = [tmp_path / "results.json", *(path / "handoffs.json" for path in lowlat.rank_directories(tmp_path))]
    for path in summaries:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"previous": true}')
    with pytest.raises(ValueError, match="same Simpler revision"):
        measure.report(tmp_path)
    for path in summaries:
        assert path.read_text() == '{"previous": true}'


def test_failed_report_removes_stale_rank_outputs_before_trace_checks(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"devices": [6, 3], "invocations": 1, "level": 2}))
    (tmp_path / "results.json").write_text("{}")
    for rank in range(2):
        directory = tmp_path / "round0" / f"rank{rank}" / "d0"
        directory.mkdir(parents=True)
        (directory / "handoffs.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="deps.json"):
        measure.report(tmp_path)
    assert not (tmp_path / "results.json").exists()
    assert not list(tmp_path.rglob("handoffs.json"))


def test_l2_publishes_both_ranks_only_after_validation(tmp_path, monkeypatch):
    directories = [tmp_path / "round0" / f"rank{i}" / "d0" for i in range(2)]
    for directory in directories:
        directory.mkdir(parents=True)

    def read_summary(directory, records, edges):
        assert not list(tmp_path.rglob("handoffs.json"))
        return json.loads((directory / "summary.json").read_text())

    monkeypatch.setattr(lowlat, "check_l2", read_summary)
    (directories[0] / "summary.json").write_text('{"projection_first_start_mean_us": 1}')
    with pytest.raises(FileNotFoundError, match="rank1/d0/summary.json"):
        lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=False)
    assert not list(tmp_path.rglob("handoffs.json"))
    (directories[1] / "summary.json").write_text('{"projection_first_start_mean_us": 2}')
    lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=False)
    for directory in directories:
        expected = json.loads((directory / "summary.json").read_text())
        assert json.loads((directory / "handoffs.json").read_text()) == expected


def test_offline_report_requires_both_ranks_and_excludes_warmup(tmp_path, monkeypatch):
    def zip39(*iterables):
        return zip(*iterables)

    monkeypatch.setattr(full_model, "zip", zip39, raising=False)
    (tmp_path / "run.json").write_text(json.dumps({"devices": [6, 3], "invocations": 3, "level": 0}))
    spans = []
    for rank, device in enumerate((6, 3)):
        for i, duration in enumerate(([999, 12, 31], [888, 16, 20])[rank], 1):
            base = f"[STRACE] v=1 pid={rank + 1} tid=1 inv={i} hid=0"
            spans += [
                f"{base} depth=0 name=chip.run ts=1 dur=2000000",
                f"{base} depth=2 name=chip.run.runner_run.device_wall ts=1 dur=1000000 dev_id={device}",
                f"{base} depth=2 name=chip.run.runner_run.aicore_wall ts=1 dur={duration * 1000}",
            ]
    log = tmp_path / "host.1.log"
    log.write_text("\n".join(spans[:-3]))
    with pytest.raises(ValueError, match="Expected 3 complete timed dispatches on device 3"):
        measure.report(tmp_path)
    assert not (tmp_path / "results.json").exists()
    log.write_text("\n".join(spans))
    measure.report(tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["devices"] == [6, 3]
    assert result["aicore_wall_us"] == {
        "per_rank": [[12, 31], [16, 20]],
        "slowest_rank_each_round": [16, 31],
        "mean_slowest_rank": 23.5,
    }


def test_lowlat_model_binds_every_task_to_the_expected_cores():
    table, records, _ = lowlat.schedule()
    assert table.shape == (1159, 207)
    kernels = json.loads((lowlat.HERE / "kernel_config.json").read_text())["incores"]
    by_id = {kernel["func_id"]: kernel for kernel in kernels}
    used = set()
    executions = {"aic": 0, "aiv": 0}
    for record in records:
        kind = record["kind"]
        for core, active in (("aic", kind != "V"), ("aiv", kind != "C")):
            index = int(record[core])
            if not active:
                assert index == -1
                continue
            kernel = by_id[index]
            assert kernel["core_type"] == core
            assert len(kernel["signature"]) == len(record["tensors"].split())
            if core == "aic" or kind == "V":
                assert kernel["name"].removesuffix("_aic") == record["name"]
            used.add(index)
            roles = 2 if core == "aiv" and kind == "MIX" else 1
            executions[core] += int(record["blocks"]) * roles
    assert executions == {"aic": 9603, "aiv": 27807}
    assert used == set(by_id)
    assert len(used) == len(kernels) == 202
    for kernel in kernels:
        for source in [kernel["source"], *kernel.get("vpto_sources", ())]:
            assert (lowlat.HERE / source).is_file()


def test_bf16_checks_cover_the_windows_written_by_the_publishers():
    layout = lowlat.model.LAYOUT
    _, records, _ = lowlat.schedule()
    published = {
        tuple(layout["views"][int(record["tensors"].split()[0])])
        for record in records
        if record["name"] in ("engram_publish", "lm_head_publish")
    }
    checked = set()
    for name in lowlat.BF16_WINDOWS:
        bank, offset, dtype, shape = layout["buffers"][name]
        checked.add((bank, offset, dtype, *shape))
    assert published == checked


def valid_state():
    model = lowlat.model
    state = model.initial_state()
    model.tensor(state, "embedding")[0] = 0x3F80
    model.tensor(state, "hc_partials")[0, :24] = 1.25
    model.tensor(state, "active_experts").fill(6)
    model.tensor(state, "accepted_counts").fill(2)
    model.tensor(state, "num_sampled").fill(2)
    sampled = model.tensor(state, "target_sampled_ids")
    sampled[0, :2] = [3, 1]
    accepted_ids = model.tensor(state, "accepted_ids")[0]
    accepted_ids[:] = [3, 7, -1, -1, -1, -1]
    sampled[1, 0] = 7
    model.tensor(state, "committed").fill(1)
    model.tensor(state, "state_meta")[0, 2:4] += 2
    tokens = model.tensor(state, "state_tokens")
    tokens[0] = [7, 0, 0, 0, 0, 0]
    model.tensor(state, "last_sampled").fill(7)
    model.tensor(state, "confidences").fill(0.5)
    return state


@pytest.mark.parametrize(
    "invalid",
    [
        "embedding",
        "hc_partials",
        "committed",
        "active_experts",
        "num_sampled",
        "prefix",
        "sample",
        "accepted_prefix",
        "accepted_range",
        "padding",
        "negative_id",
        "past_vocab",
    ],
)
def test_lowlat_checks_compute_even_when_the_schedule_completes(invalid):
    model = lowlat.model
    state = valid_state()
    sampled = model.tensor(state, "target_sampled_ids")
    accepted_ids = model.tensor(state, "accepted_ids")[0]
    tokens = model.tensor(state, "state_tokens")
    model.check_state(state, rank=0, ranks=1)
    if invalid == "prefix":
        sampled[0, 1] = 0
    elif invalid == "sample":
        sampled[1, 0] = 8
    elif invalid == "accepted_prefix":
        accepted_ids[0] = 5
    elif invalid == "accepted_range":
        sampled[0, 0] = accepted_ids[0] = model.VOCAB
    elif invalid == "padding":
        accepted_ids[2] = 0
    elif invalid in ("negative_id", "past_vocab"):
        # All copies agree with each other, but the token is outside the vocabulary.
        token = -1 if invalid == "negative_id" else model.VOCAB
        model.tensor(state, "last_sampled").fill(token)
        tokens[0, 0] = sampled[1, 0] = accepted_ids[1] = token
    else:
        model.tensor(state, invalid).fill(0)
    with pytest.raises(AssertionError):
        model.check_state(state, rank=0, ranks=1)


@pytest.mark.parametrize("fail_upload,release_on_close", [(False, False), (True, False), (True, True)])
def test_model_lifetime_covers_every_rank(monkeypatch, fail_upload, release_on_close):
    # A failed copy on the second rank must also release the first rank's resident model.
    model = lowlat.model
    monkeypatch.setattr(model, "STORAGE_BYTES", 16)
    monkeypatch.setattr(model, "initialize", lambda *_: None)
    staging = SimpleNamespace(host_view=lambda: memoryview(bytearray(16)))
    memories = [Mock(), Mock()]
    worker = Mock()
    worker.create_buffer.return_value = staging
    worker.device_memory.side_effect = lambda worker_id: memories[worker_id]
    if fail_upload:
        worker.copy_to.side_effect = [None, RuntimeError("upload failed")]
    outcome = pytest.raises(RuntimeError, match="upload failed") if fail_upload else nullcontext()
    with outcome, model.stage_model(worker, 2, release_on_close=release_on_close) as models:
        assert len(models) == 2
        for memory in memories:
            memory.free.assert_not_called()
    worker.release_buffer.assert_called_once_with(staging)
    for memory in memories:
        memory.free.assert_called_once_with(memory.malloc.return_value)


@pytest.mark.parametrize(
    "name,rank,ranks",
    [("engram_kv_window", 0, 1), ("sampling_logits_window", 1, 2), ("markov_logits_window", 0, 2)],
)
def test_missing_bf16_payload_fails_even_with_all_notifications(name, rank, ranks):
    initial = [lowlat.window(i, 1000000) for i in range(ranks)]
    received = initial[rank].copy()
    snapshots = received[lowlat.SNAPSHOT : lowlat.PACKETS].reshape(4, 8)
    snapshots[0] = 88
    snapshots[1] = 2
    snapshots[:2, rank] = 0
    snapshots[2:] = 1
    peer = (rank + 1) % ranks
    packets = lowlat.packets(received)
    packets[:, :, 1] = lowlat.packets(initial[peer])[:, :, 0]
    packets[:-2, rank, 1] = 0
    packets[-2:, rank, 1] = packets[-2:, rank, 0]
    received[lowlat.CONTROL_WORDS :] = 0
    lowlat.check_window(received, initial, rank)

    # Leave the last tile of source seven untouched by the BF16 transfer.
    before = lowlat.model.tensor(initial[rank].view(np.uint8), name)
    after = lowlat.model.tensor(received.view(np.uint8), name)
    after[-1, -160:] = before[-1, -160:]
    with pytest.raises(AssertionError, match=name):
        lowlat.check_window(received, initial, rank)


@pytest.mark.parametrize("kind,lanes", [("C", [0]), ("V", [2]), ("MIX", [0, 1, 2])])
def test_l2_verifies_each_block_role(kind, lanes):
    row = {"kind": kind, "blocks": "2"}
    events = [{"block_index": block, "cluster_lane": lane} for block in range(2) for lane in lanes]
    lowlat.check_block_roles(row, events)
    with pytest.raises(AssertionError):
        lowlat.check_block_roles(row, events[:-1])
    # The same number of records can hide a missing lane or a repeated block.
    with pytest.raises(AssertionError):
        lowlat.check_block_roles(row, events[:-1] + [events[-2]])
    events[-1]["cluster_lane"] = 1 if kind == "C" else 0
    with pytest.raises(AssertionError):
        lowlat.check_block_roles(row, events)


def _mock_replay_worker(monkeypatch, worker):
    def create(spec, *, platform, runtime, disable_pgo):
        assert spec == WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in (0, 1)])
        assert (platform, runtime, disable_pgo) == ("a5", lowlat.RUNTIME, True)
        return worker

    monkeypatch.setattr(lowlat, "Worker", create)


@pytest.mark.parametrize("close_fails", [False, True])
def test_timed_out_replay_drains_before_model_cleanup(monkeypatch, close_fails):
    worker = Mock()
    _mock_replay_worker(monkeypatch, worker)
    monkeypatch.setattr(lowlat.TestDS41Lowlat, "load_callable", lambda: None)
    monkeypatch.setattr(lowlat.model, "STORAGE_BYTES", 16)
    monkeypatch.setattr(lowlat.model, "initialize", lambda *_: None)

    def buffer(size):
        raw = bytearray(size)
        return SimpleNamespace(shm=SimpleNamespace(buf=raw), host_view=lambda: memoryview(raw), tensor=Mock())

    worker.create_buffer.side_effect = buffer
    memory = worker.device_memory.return_value
    memory.free.side_effect = RuntimeError("still in flight")
    # The first wait times out. Only the drain in close observes completion.
    launch = RunHandle(worker, run_id=1, keepalive=(memory.malloc.return_value,))
    worker.submit.side_effect = [Mock(), launch]
    worker._wait_run_handle.side_effect = [False, True]
    worker._finalize_run_handle.return_value = None

    def close():
        if close_fails:
            raise RuntimeError("drain failed")
        launch.wait(timeout=1)

    worker.close.side_effect = close
    with pytest.raises(TimeoutError, match="RunHandle.wait") as caught:
        lowlat.replay([0, 1], {"rounds": 1, "enable_chip_swimlane": 0, "enable_dep_gen": False})
    memory.free.assert_not_called()
    worker.close.assert_called_once()
    if close_fails:
        assert str(caught.value.__cause__) == "drain failed"
    else:
        assert launch.done
        worker._finalize_run_handle.assert_called_once()


def test_model_reuses_one_staging_chunk_for_both_ranks(monkeypatch):
    model = lowlat.model
    monkeypatch.setattr(model, "STORAGE_BYTES", 28)
    monkeypatch.setattr(model, "STAGING_BYTES", 12)

    def initialize(raw, start):
        raw[:] = bytes(range(start, start + len(raw)))

    monkeypatch.setattr(model, "initialize", initialize)
    scratch = bytearray(12)
    worker = Mock()
    worker.create_buffer.return_value.host_view.side_effect = lambda: memoryview(scratch)
    copies = [bytearray(), bytearray()]
    devices = [Mock(), Mock()]
    worker.device_memory.return_value.malloc.side_effect = devices

    def copy(device, staging, *, dst_offset, nbytes):
        target = copies[devices.index(device)]
        assert staging is worker.create_buffer.return_value
        assert len(target) == dst_offset
        target.extend(scratch[:nbytes])

    worker.copy_to.side_effect = copy
    with model.stage_model(worker, 2):
        assert copies == [bytes(range(28))] * 2
    worker.create_buffer.assert_called_once_with(12)
    worker.release_buffer.assert_called_once_with(worker.create_buffer.return_value)


def test_partial_cache_row_at_upload_boundary():
    model = lowlat.model
    _, offset, _, shape = model.LAYOUT["buffers"]["compressed_cache_pool"]
    # The first 256 bytes hold compressed data and the last 64 hold BF16 scales.
    chunk = bytearray(128)
    model.initialize(chunk, offset + shape[-1] - 96)
    assert chunk == b"\x21" * 32 + np.full(32, 0x3F80, dtype=np.uint16).tobytes() + b"\x21" * 32


@pytest.mark.parametrize("fault", ["accepted_id", "missing_bf16"])
def test_validation_traceback_allows_worker_teardown(monkeypatch, fault):
    # Use real Worker-owned shared buffers and a Host child. Only device execution is simulated.
    host = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    worker = Mock()
    worker.init = host.init
    worker.close = host.close
    buffers = []

    def create_buffer(size):
        buffer = host.create_buffer(size)
        assert host._sub_pids
        buffers.append(buffer)
        return buffer

    state = valid_state()
    lowlat.model.tensor(state, "embedding")[0] = 0x3E00
    lowlat.model.tensor(state, "hc_partials")[0, :24] = 0.15625
    if fault == "accepted_id":
        lowlat.model.tensor(state, "accepted_ids")[0, 0] += 1

    def copy_from(buffer, _device):
        initial = [lowlat.window(rank, 1000000) for rank in range(2)]
        received = np.frombuffer(buffer.shm.buf, dtype=np.int32)
        received[: lowlat.CONTROL_WORDS] = lowlat.expected_control(initial, 0)
        received[lowlat.CONTROL_WORDS :] = 0
        lowlat.model.tensor(received.view(np.uint8), "engram_kv_window")[-1, -160:] = 0x3F80

    worker.create_buffer = create_buffer
    worker.copy_from = copy_from
    worker.live_domains = {"lowlat": [SimpleNamespace(buffers={"packets": object()})]}
    _mock_replay_worker(monkeypatch, worker)
    monkeypatch.setattr(lowlat.TestDS41Lowlat, "load_callable", lambda: None)
    monkeypatch.setattr(lowlat.model, "stage_model", lambda *a, **kw: nullcontext([None, None]))
    monkeypatch.setattr(lowlat.model, "initial_state", lambda: state)
    with host:
        with pytest.raises(AssertionError) as caught:
            lowlat.replay([0, 1], {"rounds": 1, "enable_chip_swimlane": 0, "enable_dep_gen": False})
        try:
            frames = traceback.extract_tb(caught.value.__traceback__)
            check = "check_state" if fault == "accepted_id" else "check_window"
            assert check in {frame.name for frame in frames}
            assert caught.value.__cause__ is None
            assert not host._sub_pids
            assert buffers and all(buffer.closed and buffer.unlinked for buffer in buffers)
        finally:
            traceback.clear_frames(caught.value.__traceback__)


@pytest.mark.parametrize("completes_on_retry", [True, False])
def test_replay_retries_a_timed_out_close_once(monkeypatch, completes_on_retry):
    # Exercise the real close and RunHandle logic with deterministic native fence results.
    host = Worker(WorkerSpec(3))
    native = host._worker = Mock()
    orch = host._orch = Mock()
    launch = RunHandle(host, run_id=1, keepalive=())
    host._accepted_run_handles.add(launch)
    clock = 0.0
    monkeypatch.setattr(worker_mod, "_monotonic", lambda: clock)
    completed = iter([False, False, completes_on_retry])

    def wait(_run_id, timeout):
        nonlocal clock
        clock += timeout
        return next(completed)

    orch._wait_run_for.side_effect = wait
    worker = Mock()
    worker.close = host.close
    _mock_replay_worker(monkeypatch, worker)
    monkeypatch.setattr(lowlat.TestDS41Lowlat, "load_callable", lambda: None)
    monkeypatch.setattr(lowlat.model, "stage_model", lambda *a, **kw: nullcontext([None, None]))
    monkeypatch.setattr(lowlat, "run", lambda *_: launch.wait(timeout=30))
    try:
        with pytest.raises(TimeoutError, match="RunHandle.wait") as caught:
            lowlat.replay([0, 1], {"rounds": 1, "enable_chip_swimlane": 0, "enable_dep_gen": False})
        assert orch._wait_run_for.call_count == 3
        if completes_on_retry:
            assert caught.value.__cause__ is None
            native.close.assert_called_once()
            orch._release_run.assert_called_once_with(1)
        else:
            assert "cleanup unconfirmed" in str(caught.value.__cause__)
            native.close.assert_not_called()
            assert launch in host._accepted_run_handles
    finally:
        orch._wait_run_for.side_effect = None
        orch._wait_run_for.return_value = True
        host.close()
