# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host PD command ordering and client disconnect regression."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReplyPending
from simpler.buffer_export import BufferExport

from examples.workers.l4.pd_host import existing, local_domain, main, subworker
from examples.workers.l4.pd_host.existing import _KvOwner
from examples.workers.l4.pd_host.main import _RequestProtocolError, _Run
from examples.workers.l4.pd_host.ranks import RankRun
from examples.workers.l4.pd_host.subworker import window_record


def test_fabric_retirement_attempts_other_ranks_after_one_failure():
    worker = Mock()
    worker.release_comm_domain_window.side_effect = [RuntimeError("rank zero pending"), None]
    run = _Run(worker, {}, None, None, None)
    run.exports = [object(), object()]
    with pytest.raises(RuntimeError, match="rank zero pending"):
        run.release_windows()
    assert worker.release_comm_domain_window.call_count == 2


def test_l4_retains_recovery_identity_when_descriptor_publication_fails(monkeypatch, tmp_path):
    descriptor = tmp_path / "unwritable"
    descriptor.mkdir()
    exported = BufferExport(descriptor=b"live identity", token=10, device_id=0, shareable_handle=2, mapping_bytes=64)
    owner = _KvOwner(descriptor)
    orch = Mock()
    orch.export_child_buffer.return_value = exported
    worker = Mock()
    run = _Run(worker, {"existing_kv_descriptors": tmp_path, "init_receipts": tmp_path}, None, None, None)
    run.nodes = [{}]

    def prepare(_rank, operation, *, descriptor, receipt):
        assert Path(descriptor) == tmp_path / "rank-0.json"
        assert operation == "prepare"
        owner.prepare(orch, receipt)

    monkeypatch.setattr(run, "existing_task", prepare)
    with pytest.raises(main._TransferInitializationError):
        run.prepare_windows()
    run.pending_kv_retirement.add(0)
    run.retry_kv_retirement()
    worker.retire_remote_device_export.assert_called_once_with(0, exported)


@pytest.mark.parametrize("level", [3, 4])
def test_window_close_retries_a_reported_transient_failure(monkeypatch, level):
    worker = Mock()
    domain, lease = Mock(), object()
    close = Mock(side_effect=[main._TransferInitializationError("unmap retry needed"), None])
    if level == 4:
        run = _Run(worker, {}, None, None, None)
        run.exports = [lease]
        monkeypatch.setattr(run, "initialize_transfer", close)
        run.retire_transfers([0])
    else:
        local_domain._retire_windows(worker, domain, [lease], {0}, close)
        domain.release.assert_called_once()
    assert close.call_count == 2
    worker.release_comm_domain_window.assert_called_once_with(lease)


def test_retirement_snapshot_cannot_skip_an_unknown_write_removed_past_the_iterator(tmp_path):
    run = RankRun(None, {}, None, None, None)
    run.exports = [object() for _ in range(4)]
    scanned, removed = Event(), Event()

    class Completed:
        endpoints = (0, 2)

        @property
        def state(self):
            scanned.set()
            assert removed.wait(2)
            return "completed"

    completed = Completed()
    run.pending = [completed, SimpleNamespace(endpoints=(1, 3), state="uncertain")]

    def prune_completed():
        assert scanned.wait(2)
        run.pending.remove(completed)
        removed.set()

    run.initialize_transfer, run.release_windows = Mock(), Mock()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pruning = executor.submit(prune_completed)
        run.retire_transfers(range(4))
        pruning.result()
    assert [call.args[0] for call in run.initialize_transfer.call_args_list] == [0, 2]
    run.release_windows.assert_called_once_with({0, 2})


def test_multi_rank_pd_uses_one_compute_instance_and_one_transfer_process_per_device():
    config = {
        "ranks_per_instance": 2,
        "prefill": [{"host": "host-a", "device": rank} for rank in (0, 1)],
        "decode": [{"host": "host-b", "device": rank} for rank in (0, 1)],
    }
    children = main._deployment(config)["children"]
    assert [node["device_ids"] for node in children[:2]] == [[0, 1], [0, 1]]
    communication = list(main._communication_workers(config).values())
    assert communication == [2, 3, 4, 5]
    assert [children[index] for index in communication] == [
        {"role": "subworker", "host": host} for host in ("host-a", "host-a", "host-b", "host-b")
    ]
    run = _Run(None, config, None, None, None)
    assert [run.owner(rank) for rank in range(4)] == [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize("outcome", ["success", "rejected", "unknown", "empty-unknown"])
def test_rank_write_receipt_preserves_independent_outcomes(monkeypatch, tmp_path, outcome):
    # Replace the native transfer boundary. Mapping and control validation execute normally.
    link = Mock()
    if outcome == "unknown":
        link.batch_put.side_effect = RuntimeError("native write completion is unknown")
    elif outcome == "empty-unknown":
        link.batch_put.side_effect = RuntimeError()
    transfer = object.__new__(subworker._Transfer)
    transfer.uncertain_write = False
    transfer.mapping = SimpleNamespace(base=0x1000)
    transfer.extent = 128
    transfer.routes = {1: (link, 0x2000, 128)}
    monkeypatch.setattr(subworker, "_session", transfer)
    result = tmp_path / "result.json"
    args = subworker.command_args(
        "put",
        rank=1,
        segments=[[16, 32, 256 if outcome == "rejected" else 64]],
        trace=[1, 0],
        result_receipt=str(result),
    )
    subworker.transfer_task(args)
    receipt = json.loads(result.read_text(encoding="utf-8"))
    assert receipt["uncertain"] == (outcome in ("unknown", "empty-unknown"))
    assert (receipt["error"] is None) == (outcome == "success")
    assert transfer.uncertain_write == (outcome in ("unknown", "empty-unknown"))
    if outcome == "rejected":
        link.batch_put.assert_not_called()
    else:
        link.batch_put.assert_called_once_with([(0x1010, 0x2020, 64)])
    assert main._terminal_write_result(Mock(done=True), result) == receipt


def test_retirement_uses_the_descriptor_when_the_prepare_receipt_was_lost(tmp_path):
    worker = Mock()
    run = _Run(worker, {"existing_kv_descriptors": tmp_path}, None, None, None)
    exported = BufferExport(descriptor=b"published", token=8, device_id=0, shareable_handle=2, mapping_bytes=64)
    (tmp_path / "rank-0.json").write_text(json.dumps(window_record(exported)))
    run.pending_kv_retirement.add(0)
    run.retry_kv_retirement()
    worker.retire_remote_device_export.assert_called_once_with(0, exported)
    assert not run.pending_kv_retirement


@pytest.mark.parametrize("replied", [True, False])
def test_existing_kv_retries_late_cleanup_without_freeing_unconfirmed_storage(replied):
    owner = _KvOwner(None)
    exported, buffer = object(), object()
    owner.exported, owner.buffer = exported, buffer
    pending = _DeviceLeaseReplyPending("original lease reply pending")
    orch = Mock()
    orch.release_child_export.side_effect = [pending, pending, None if replied else pending]
    if replied:
        owner.release(orch)
        orch.free.assert_called_once_with(buffer)
        assert owner.exported is None and owner.buffer is None
    else:
        with pytest.raises(_DeviceLeaseReplyPending):
            owner.release(orch)
        orch.free.assert_not_called()
        assert owner.exported is exported and owner.buffer is buffer
    assert [call.args for call in orch.release_child_export.call_args_list] == [(exported,)] * 3


def test_existing_kv_also_retries_temporary_send_pressure(monkeypatch):
    owner = _KvOwner(None)
    owner.exported = object()
    orch = Mock()
    saturated = _DeviceLeaseControlNotSent("lease send queue is full")
    orch.release_child_export.side_effect = [saturated, saturated, saturated, None]
    sleep = Mock()
    monkeypatch.setattr(main, "sleep", sleep)
    monkeypatch.setattr(main, "monotonic", lambda: 0.0)
    owner.release(orch)
    assert sleep.call_count == 3
    assert owner.exported is None


@pytest.mark.parametrize("failure", ["reply", "missing", "task"])
def test_l4_attempts_other_kv_owners_if_one_retirement_is_pending(monkeypatch, tmp_path, failure):
    run = _Run(None, {"existing_kv_descriptors": tmp_path, "init_receipts": tmp_path}, None, None, None)
    run.kv_owners = [0, 1]
    attempts = []

    def release(rank, operation, *, receipt):
        assert operation == "release"
        attempts.append(rank)
        if rank == 0 and failure == "missing":
            return
        if rank == 0 and failure == "task":
            raise RuntimeError("release task failed")
        result = {"error": "reply pending" if rank == 0 else None, "window": {}}
        Path(receipt).write_text(json.dumps(result), encoding="utf-8")

    monkeypatch.setattr(run, "existing_task", release)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        run.release_windows()
    assert attempts == [0, 1]


@pytest.mark.parametrize("replied", [True, False])
def test_l4_retries_only_closed_windows_outside_the_run(monkeypatch, tmp_path, replied):
    worker = Mock()
    pending = _DeviceLeaseReplyPending("reply pending")
    worker.retire_remote_device_export.side_effect = [pending, pending, pending, None if replied else pending]
    monkeypatch.setattr(main, "monotonic", Mock(side_effect=[0, 10, 20, 30, 41]))
    run = _Run(worker, {"existing_kv_descriptors": tmp_path, "init_receipts": tmp_path}, None, None, None)
    run.kv_owners = [0, 1]
    exported = BufferExport(descriptor=b"known window", token=10, device_id=0, shareable_handle=2, mapping_bytes=64)
    run.kv_records[0] = window_record(exported)

    def close(rank, operation):
        assert operation == "close"
        if rank == 1:
            raise RuntimeError("window still mapped")

    monkeypatch.setattr(run, "initialize_transfer", close)
    monkeypatch.setattr(run, "existing_task", Mock(side_effect=RuntimeError("L3 rejected the task")))
    with pytest.raises(RuntimeError, match="window still mapped"):
        run.retire_transfers([0, 1])
    if replied:
        run.retry_kv_retirement()
        assert not run.pending_kv_retirement
    else:
        with pytest.raises(_DeviceLeaseReplyPending):
            run.retry_kv_retirement()
        assert run.pending_kv_retirement == {0}
    assert [call.args for call in worker.retire_remote_device_export.call_args_list] == [(0, exported)] * 4


def test_same_l3_retirement_drains_the_pending_rank_before_retrying_its_peer(monkeypatch):
    clock = [0]
    monkeypatch.setattr(main, "monotonic", lambda: clock[0])
    node = {"host": "host-a", "device": 0}
    worker = Mock()
    run = _Run(
        worker, {"prefill": [node, {**node, "device": 1}], "decode": [], "ranks_per_instance": 2}, None, None, None
    )
    run.pending_kv_retirement = {0, 1}
    pending_token = 2
    tokens = []
    for rank in (0, 1):
        exported = BufferExport(
            descriptor=bytes([rank]), token=rank + 1, device_id=rank, shareable_handle=10 + rank, mapping_bytes=64
        )
        run.kv_records[rank] = window_record(exported)

    def retire(owner, exported):
        nonlocal pending_token
        assert owner == 0
        tokens.append(exported.token)
        if len(tokens) >= 3:
            clock[0] = 42
        if pending_token and exported.token != pending_token:
            raise _DeviceLeaseControlNotSent("the other rank's reply must be reconciled first")
        if tokens == [1, 2]:
            clock[0] = 30
            raise _DeviceLeaseReplyPending("delayed reply")
        pending_token = 0

    worker.retire_remote_device_export.side_effect = retire
    run.retry_kv_retirement()
    assert tokens == [1, 2, 2, 1]
    assert not run.pending_kv_retirement


@pytest.mark.parametrize("phase", ["setup", "connection", "unconfirmed"])
def test_l4_pd_retires_only_after_known_transfer_results(monkeypatch, phase):
    node = {"host": "127.0.0.1", "port": 1, "physical_device": 0, "ip": "127.0.0.1"}
    run = RankRun(None, {"prefill": [node], "decode": [node]}, None, None, None)
    close_attempts = []
    release = Mock()
    monkeypatch.setattr(run, "prepare_windows", lambda: [object(), object()])
    monkeypatch.setattr(run, "release_windows", release)

    def initialize(worker_id, operation, **_fields):
        if operation == "listen" and phase == "setup":
            raise FileNotFoundError("missing setup receipt")
        if operation == "close":
            close_attempts.append(worker_id)

    def route(_pairs):
        if phase == "unconfirmed":
            run.pending.append(SimpleNamespace(state="uncertain", endpoints=(0, 1)))
        raise _RequestProtocolError("client disconnected")

    monkeypatch.setattr(run, "initialize_transfer", initialize)
    monkeypatch.setattr(run, "route_requests", route)
    expected = FileNotFoundError if phase == "setup" else _RequestProtocolError
    with pytest.raises(expected):
        run(None, None, None)
    if phase == "unconfirmed":
        assert not close_attempts
        release.assert_called_once_with(set())
    else:
        assert close_attempts == [0, 1]
        release.assert_called_once_with({0, 1})


@pytest.mark.parametrize("failure", ["readback", "initialize", "write"])
def test_local_pd_preserves_the_primary_error_and_retires_only_safe_leases(monkeypatch, tmp_path, failure):
    worker = Mock()
    orch = Mock()
    domain = orch.allocate_domain.return_value
    leases = [object(), object()]
    worker.export_comm_domain_window.side_effect = leases
    worker.run.side_effect = lambda callback, **_kwargs: callback(orch, None, None)
    monkeypatch.setattr(local_domain, "ChipCallable", Mock())
    monkeypatch.setattr(local_domain, "window_record", lambda _lease: {})
    monkeypatch.setattr(local_domain, "command_args", lambda operation, **fields: (operation, fields))
    closed = []

    def submit(_handle, args, *, worker):
        operation, fields = args
        if operation == "put" and failure == "write":
            raise RuntimeError("write outcome unknown")
        if "init_receipt" in fields:
            error = None
            if operation == "listen" and failure == "initialize":
                error = "listen failed"
            if operation == "close":
                closed.append(worker)
                if worker == 2 and failure == "initialize":
                    error = "unmap failed"
            Path(fields["init_receipt"]).write_text(json.dumps(error), encoding="utf-8")

    def requests(_worker, _cfg, _chip, _domain, send):
        send(0, "put")
        raise AssertionError("bad device readback")

    orch.submit_sub.side_effect = submit
    monkeypatch.setattr(local_domain, "_run_requests", requests)
    artifact = tmp_path / "chip.bin"
    artifact.write_bytes(b"test")
    nodes = [{"host": "test", "port": 1, "ip": "test", "physical_device": rank} for rank in (0, 1)]
    if failure == "readback":
        with pytest.raises(AssertionError, match="bad device readback"):
            local_domain._run_local_domain(worker, artifact, nodes)
        assert closed == [2, 3]
        assert [call.args[0] for call in worker.release_comm_domain_window.call_args_list] == leases
        domain.release.assert_called_once()
    elif failure == "initialize":
        with pytest.raises(RuntimeError, match="listen failed") as error:
            local_domain._run_local_domain(worker, artifact, nodes)
        assert "unmap failed" in str(error.value.__cause__)
        assert closed == [2, 2, 2, 3]
        worker.release_comm_domain_window.assert_called_once_with(leases[1])
        domain.release.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="write outcome unknown"):
            local_domain._run_local_domain(worker, artifact, nodes)
        assert not closed
        worker.release_comm_domain_window.assert_not_called()
        domain.release.assert_not_called()


def test_controller_acknowledges_normal_kv_release(tmp_path, monkeypatch):
    worker = Mock()
    artifact = tmp_path / "chip.bin"
    artifact.write_bytes(b"chip")
    node = {"host": "host", "device": 0}
    config = {
        "artifact": artifact,
        "existing_kv_descriptors": tmp_path,
        "request_socket": "external-client",
        "prefill": [node],
        "decode": [node],
    }
    exported = BufferExport(b"descriptor", 10, 0, 7, 4096)
    monkeypatch.setattr(main, "ChipCallable", Mock())
    monkeypatch.setattr(main, "buffer_export_from_record", lambda _: exported)
    observed = []

    def execute(run, **_kwargs):
        run.kv_owners = [0]
        run.kv_records[0] = {}
        run.existing_task = lambda _rank, _op, *, receipt: Path(receipt).write_text('{"error": null, "window": {}}')
        run.release_windows()
        assert run.pending_kv_retirement == {0}
        observed.append(run)

    worker.run.side_effect = execute
    main.controller(worker, config)
    worker.register.assert_called_with(subworker.transfer_task, workers=[2, 3])
    worker.retire_remote_device_export.assert_called_once_with(0, exported)
    assert not observed[0].pending_kv_retirement and not observed[0].kv_owners


@pytest.mark.parametrize("exported", [False, True])
def test_kv_retirement_distinguishes_no_export_from_lost_prepare_files(monkeypatch, tmp_path, exported):
    worker, orch = Mock(), Mock()
    lease = BufferExport(b"descriptor", 11, 0, 7, 4096)
    if exported:
        orch.export_child_buffer.return_value = lease
        (tmp_path / "rank-0.json").mkdir()
        (tmp_path / "receipt-1.json").mkdir()
    else:
        orch.alloc_child_tensor.side_effect = RuntimeError("allocation failed")
    monkeypatch.setattr(existing, "_states", {})
    monkeypatch.setattr(existing, "read_command", lambda args: args)
    run = _Run(worker, {"existing_kv_descriptors": tmp_path, "init_receipts": tmp_path}, None, None, None)
    run.nodes = [{}]

    def dispatch(rank, operation, **fields):
        existing.existing_task(orch, dict(operation=operation, local_worker_id=rank, **fields), None)

    monkeypatch.setattr(run, "existing_task", dispatch)
    with pytest.raises((OSError, main._TransferInitializationError)):
        run.prepare_windows()
    run.release_windows()
    run.retry_kv_retirement()
    if exported:
        worker.retire_remote_device_export.assert_called_once_with(0, lease)
    else:
        worker.retire_remote_device_export.assert_not_called()
    assert not existing._states and not run.pending_kv_retirement and not run.kv_owners


def test_local_listener_stays_registered_when_client_close_fails():
    worker, domain = Mock(), Mock()
    close = Mock(side_effect=RuntimeError("connected"))
    with pytest.raises(RuntimeError, match="connected"):
        local_domain._retire_windows(worker, domain, [object(), object()], {0, 1}, close)
    close.assert_called_once_with(0, "close")
    worker.release_comm_domain_window.assert_not_called()
    domain.release.assert_not_called()


@pytest.mark.parametrize("unknown", [False, True])
def test_only_listeners_with_disconnected_clients_retire(monkeypatch, unknown):
    node = {"host": "localhost", "port": 1, "ip": "127.0.0.1", "physical_device": 0}
    run = RankRun(None, {"prefill": [node] * 4, "decode": [node] * 2, "ranks_per_instance": 2}, None, None, None)
    run.exports = [object() for _ in range(6)]
    monkeypatch.setattr(run, "prepare_windows", lambda: run.exports)
    closed = []

    def initialize(worker_id, operation, **_fields):
        if operation == "close":
            if worker_id == 0:
                raise RuntimeError("still connected")
            closed.append(worker_id)

    def route(_pairs):
        if unknown:
            run.pending.append(SimpleNamespace(state="uncertain", endpoints=(0,)))

    monkeypatch.setattr(run, "initialize_transfer", initialize)
    monkeypatch.setattr(run, "route_requests", route)
    run.release_windows = Mock()
    if unknown:
        run(None, None, None)
    else:
        with pytest.raises(RuntimeError, match="still connected"):
            run(None, None, None)
    assert closed == [1, 2, 3, 5]
    run.release_windows.assert_called_once_with({1, 2, 3, 5})
