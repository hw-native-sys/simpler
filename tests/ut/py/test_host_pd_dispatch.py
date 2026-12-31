# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving commands own ordering; L4 only routes submissions and receipts."""

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from examples.workers.l4.pd_host.main import _Run


def _command(task_id, task_type="compute", target=0, **parameters):
    return {
        "request_id": "request-A",
        "task_id": task_id,
        "task_type": task_type,
        "target_instance": target,
        "parameters": parameters,
    }


def _fake_run(tmp_path):
    submitted, gate = [], Event()
    run: Any = SimpleNamespace(
        config={"request_socket": str(tmp_path / "serving.sock"), "ranks_per_instance": 2},
        nodes=[{}, {}, {}, {}],
        pending=[],
        lane_keys=(("compute", 0), ("compute", 1), ("transfer", 0), ("transfer", 1)),
        request_lines=_Run.request_lines,
    )

    def prepare(command):
        plans = []
        transfer = command["task_type"] == "transfer"
        for rank in command["parameters"].get("ranks", (0, 1)) if transfer else (None,):
            path = tmp_path / f"{command['task_id']}-{rank}.json"

            def submit(rank=rank, path=path):
                submitted.append(
                    (get_ident(), command["task_id"], command["task_type"], command["target_instance"], rank)
                )

                def wait(*, timeout):
                    if transfer and rank == 0 and command["parameters"].get("blocked"):
                        if not gate.wait(timeout):
                            return False
                    if command["parameters"].get("unknown"):
                        raise RuntimeError("native outcome unknown")
                    error = (
                        command["parameters"].get("error_text", "required transfer rejected")
                        if command["parameters"].get("reject")
                        else None
                    )
                    path.write_text(
                        json.dumps(
                            {"error": error, "uncertain": command["parameters"].get("outcome_uncertain", False)}
                        ),
                        encoding="utf-8",
                    )
                    if command["parameters"].get("lost_reply"):
                        raise RuntimeError("native task reply was lost after the durable result")
                    return True

                return SimpleNamespace(wait=wait)

            plans.append(
                SimpleNamespace(
                    lane=("transfer", rank) if transfer else ("compute", command["target_instance"]),
                    rank=rank,
                    result=path,
                    submit=submit,
                    endpoints=(rank, rank + 2) if rank is not None else (0, 1),
                )
            )
        return plans

    run.prepare_command = prepare
    return run, submitted, gate


def _connect(path, server):
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(10)
    deadline = time.monotonic() + 10
    while True:
        try:
            connection.connect(path)
            return connection
        except (FileNotFoundError, ConnectionRefusedError):
            if server.done():
                server.result()
            if time.monotonic() >= deadline:
                raise
            # Listener startup only; task completion uses blocking receipts.
            Event().wait(0.01)


def _send(stream, command):
    stream.write(json.dumps(command).encode() + b"\n")
    stream.flush()


def _read(stream):
    line = stream.readline()
    assert line, "L4 closed before returning the command receipt"
    return json.loads(line)


def test_l4_routes_decode_without_a_prefill_or_chunk_gate(tmp_path):
    run, submitted, gate = _fake_run(tmp_path)
    command = _command("decode-first", target=1, operation="add", slots=[6, 7, 9])
    with ThreadPoolExecutor(max_workers=1) as server:
        future = server.submit(_Run.route_requests, run, ())
        try:
            with _connect(run.config["request_socket"], future) as connection, connection.makefile("rwb") as stream:
                _send(stream, command)
                accepted, completed = _read(stream), _read(stream)
                assert accepted["status"] == "accepted"
                assert completed["status"] == "completed"
                for reply in (accepted, completed):
                    assert all(
                        reply[key] == command[key] for key in ("request_id", "task_id", "task_type", "target_instance")
                    )
            future.result(timeout=10)
            assert len(submitted) == 1 and submitted[0][3] == 1
        finally:
            gate.set()


def test_transfer_wait_does_not_block_next_compute_or_fast_rank(tmp_path):
    run, submitted, gate = _fake_run(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as server:
        future = server.submit(_Run.route_requests, run, ())
        try:
            with _connect(run.config["request_socket"], future) as connection, connection.makefile("rwb") as stream:
                _send(stream, _command("write-0", "transfer", blocked=True))
                assert _read(stream)["status"] == "accepted"
                _send(stream, _command("next-P", operation="add"))
                _send(stream, {**_command("other-write", "transfer", ranks=[1]), "request_id": "request-B"})
                observed = []
                while not (
                    any(reply["task_id"] == "next-P" and reply["status"] == "completed" for reply in observed)
                    and any(
                        reply["task_id"] == "write-0" and reply["status"] == "rank-complete" and reply["rank"] == 1
                        for reply in observed
                    )
                    and any(reply["task_id"] == "other-write" and reply["status"] == "completed" for reply in observed)
                ):
                    observed.append(_read(stream))
                assert not any(reply["task_id"] == "write-0" and reply["status"] == "completed" for reply in observed)
                assert len({entry[0] for entry in submitted}) == 1, "background observers submitted orchestration work"
                gate.set()
                while not any(reply["task_id"] == "write-0" and reply["status"] == "completed" for reply in observed):
                    observed.append(_read(stream))
                assert {reply["rank"] for reply in observed if reply["status"] == "rank-complete"} == {0, 1}
            future.result(timeout=10)
            assert not run.pending
        finally:
            gate.set()


def test_disconnect_drains_accepted_transfers_before_releasing_resources(tmp_path):
    from examples.workers.l4.pd_host.main import _RequestProtocolError  # noqa: PLC0415

    run, _submitted, gate = _fake_run(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as server:
        future = server.submit(_Run.route_requests, run, ())
        try:
            with _connect(run.config["request_socket"], future) as connection, connection.makefile("rwb") as stream:
                _send(stream, _command("disconnect-write", "transfer", blocked=True))
                assert _read(stream)["status"] == "accepted"
            with pytest.raises(TimeoutError):
                future.result(timeout=0.05)
            assert any(record.endpoints == (0, 2) for record in run.pending)
            gate.set()
            with pytest.raises(_RequestProtocolError):
                future.result(timeout=10)
            assert not run.pending
        finally:
            gate.set()


def test_unknown_tasks_hold_capacity_without_blocking_receipt_delivery(tmp_path):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, submitted, _gate = _fake_run(tmp_path)
    run.config["max_inflight_tasks"] = 1
    replies = []
    with CommandDispatcher(run, replies.append) as dispatcher:
        dispatcher.submit(_command("unknown", "transfer", unknown=True))
        for record in tuple(run.pending):
            record.finished.result(timeout=10)
        dispatcher.submit(_command("capacity", target=1))
    assert len(submitted) == 2
    assert replies[-1]["task_id"] == "capacity" and replies[-1]["status"] == "failed"
    assert replies[-1]["uncertain"] is False
    assert len(run.pending) == 2


def test_compute_callback_file_cannot_mask_outer_l3_failure(tmp_path):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, _submitted, _gate = _fake_run(tmp_path)
    replies = []
    with CommandDispatcher(run, replies.append) as dispatcher:
        dispatcher.submit(_command("compute-outer-failed", lost_reply=True))
    assert replies[-1]["status"] == "failed" and replies[-1]["uncertain"]
    assert len(run.pending) == 1


@pytest.mark.parametrize("uncertain", [False, True])
def test_empty_error_text_is_a_failed_transfer(tmp_path, uncertain):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, _submitted, _gate = _fake_run(tmp_path)
    replies = []
    with CommandDispatcher(run, replies.append) as dispatcher:
        dispatcher.submit(_command("empty-error", "transfer", reject=True, error_text="", outcome_uncertain=uncertain))
    assert replies[-1]["status"] == "failed"
    assert replies[-1]["uncertain"] == uncertain
    assert len(run.pending) == (2 if uncertain else 0)


def test_terminal_capacity_is_available_before_client_receives_completion(tmp_path):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, _submitted, _gate = _fake_run(tmp_path)
    run.config["max_inflight_tasks"] = 1
    delivered, release = Event(), Event()
    replies = []

    def publish(reply):
        replies.append(reply)
        if reply["task_id"] == "A" and reply["status"] == "completed":
            delivered.set()
            assert release.wait(10)

    with CommandDispatcher(run, publish) as dispatcher:
        try:
            dispatcher.submit(_command("A"))
            assert delivered.wait(10)
            with pytest.raises(ValueError, match="identity"):
                dispatcher.submit(_command("A"))
            dispatcher.submit(_command("B", target=1))
        finally:
            release.set()
    assert any(reply["task_id"] == "B" and reply["status"] == "accepted" for reply in replies)
    assert not any(reply["task_id"] == "B" and reply["status"] == "failed" for reply in replies)


def test_failed_bind_cannot_remove_another_listeners_socket(tmp_path):
    run, _submitted, _gate = _fake_run(tmp_path)
    other, _submitted, _gate = _fake_run(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as server:
        future = server.submit(_Run.route_requests, run, ())
        with _connect(run.config["request_socket"], future) as connection, connection.makefile("rwb") as stream:
            with pytest.raises(OSError):
                _Run.route_requests(other, ())
            assert Path(run.config["request_socket"]).exists()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.connect(run.config["request_socket"])
            _send(stream, _command("still-live"))
            assert _read(stream)["status"] == "accepted"
            assert _read(stream)["status"] == "completed"
        future.result(timeout=10)


def test_real_dispatch_plan_routes_compute_and_each_transfer_rank(tmp_path):
    from examples.workers.l4.pd_host.ranks import RankRun  # noqa: PLC0415
    from examples.workers.l4.pd_host.subworker import read_command  # noqa: PLC0415

    worker, orch = Mock(), Mock()
    run = RankRun(
        worker,
        {
            "prefill": [{"host": "P"}, {"host": "P"}],
            "decode": [{"host": "D"}, {"host": "D"}],
            "ranks_per_instance": 2,
            "existing_kv_descriptors": tmp_path,
            "init_receipts": tmp_path,
        },
        SimpleNamespace(digest=bytes(32)),
        object(),
        object(),
    )
    run.nodes, run.orch, run.cfg, run.routes = [{}, {}, {}, {}], orch, object(), {(0, 2)}
    parameters = {"opaque-model-arguments": [1, 2, 3]}
    command = {**_command("decode-first", target=1), "parameters": parameters}
    plans = run.prepare_command(command)
    assert len(plans) == 1
    plans[0].submit()
    call = orch.submit_next_level.call_args
    assert call.kwargs["worker"] == 1
    assert read_command(call.args[1])["parameters"] == parameters
    transfer = _command(
        "write",
        "transfer",
        destination_instance=1,
        ranks=[{"source_rank": rank, "destination_rank": rank, "segments": [[64, 128, 32]]} for rank in (0, 1)],
    )
    plans = run.prepare_command(transfer)
    assert [plan.rank for plan in plans] == [0, 1]
    for plan in plans:
        plan.submit()
    assert [call.kwargs["worker"] for call in orch.submit_sub.call_args_list] == [2, 3]
    assert [read_command(call.args[1])["rank"] for call in orch.submit_sub.call_args_list] == [2, 3]
    orch.reset_mock()
    worker.reset_mock()
    transfer["parameters"]["ranks"][1]["destination_rank"] = 0
    with pytest.raises(ValueError, match="same local rank"):
        run.prepare_command(transfer)
    orch.submit_sub.assert_not_called()


def test_l3_compute_submits_all_local_cards_before_waiting(tmp_path, monkeypatch):
    from examples.workers.l4.pd_host import main  # noqa: PLC0415

    submitted, waited = [], []

    def submit(_orch, _cfg, _handle, _buffer, _slots, *, worker):
        submitted.append(worker)

        def wait(**_kwargs):
            assert submitted == [0, 1]
            waited.append(worker)
            return True

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(main, "_submit_chip_add", submit)
    monkeypatch.setattr(main, "get_inner_handle", lambda _: object())
    result = tmp_path / "compute.json"
    command = {
        "parameters": {"operation": "add", "ranks": [{"rank": rank, "slots": [0, 2, 3]} for rank in (0, 1)]},
        "digest": "callable",
        "result_receipt": str(result),
    }
    main._execute_compute(None, None, command, lambda _: object(), Mock())
    assert waited == [0, 1]
    assert json.loads(result.read_text()) == {"error": None, "uncertain": False}
    submitted.clear()
    command["parameters"]["ranks"][1]["slots"] = [-1, 2, 3]
    main._execute_compute(None, None, command, lambda _: object(), Mock())
    assert not submitted
    receipt = json.loads(result.read_text())
    assert receipt["error"] and receipt["uncertain"] is False


def test_unknown_transfer_keeps_both_endpoints_after_failed_receipt(tmp_path):
    run, _submitted, gate = _fake_run(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as server:
        future = server.submit(_Run.route_requests, run, ())
        try:
            with _connect(run.config["request_socket"], future) as connection, connection.makefile("rwb") as stream:
                _send(stream, _command("unknown-write", "transfer", unknown=True))
                replies = [_read(stream)]
                while replies[-1]["status"] != "failed":
                    replies.append(_read(stream))
                assert replies[-1]["uncertain"]
            future.result(timeout=10)
            assert {rank for record in run.pending for rank in record.endpoints} == {0, 1, 2, 3}
        finally:
            gate.set()


@pytest.mark.parametrize("phase", ["native", "ledger"])
def test_partial_submission_drains_prefix_and_preserves_only_unknown_records(tmp_path, phase):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, submitted, _gate = _fake_run(tmp_path)
    prepare = run.prepare_command

    def interrupted(command):
        plans = prepare(command)
        if phase == "native":
            plans[1].submit = Mock(side_effect=RuntimeError("native admission outcome unknown"))
        return plans

    class Ledger(list):
        def append(self, value):
            super().append(value)
            if phase == "ledger" and len(self) == 2:
                raise KeyboardInterrupt()

    run.prepare_command, run.pending = interrupted, Ledger()
    replies = []
    if phase == "ledger":
        with pytest.raises(KeyboardInterrupt), CommandDispatcher(run, replies.append) as dispatcher:
            dispatcher.submit(_command("partial", "transfer"))
    else:
        with CommandDispatcher(run, replies.append) as dispatcher:
            dispatcher.submit(_command("partial", "transfer"))
    assert any(reply["status"] == "rank-complete" and reply["rank"] == 0 for reply in replies)
    assert sum(reply["status"] == "failed" for reply in replies) == 1
    assert not any(reply["status"] == "accepted" for reply in replies)
    assert len(submitted) == 1
    assert len(run.pending) == (1 if phase == "native" else 0)
    if run.pending:
        assert run.pending[0].endpoints == (1, 3)


def test_observer_admission_interruption_cannot_duplicate_rank_receipts(tmp_path):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, _submitted, _gate = _fake_run(tmp_path)
    replies = []
    with pytest.raises(KeyboardInterrupt), CommandDispatcher(run, replies.append) as dispatcher:
        pool = dispatcher.pools[("transfer", 0)]

        def admitted(callback, record):
            pool.submit(callback, record)
            raise KeyboardInterrupt()

        dispatcher.pools[("transfer", 0)] = SimpleNamespace(submit=admitted)
        dispatcher.submit(_command("unknown", "transfer", unknown=True))
    assert replies[0]["status"] == "accepted"
    for rank in (0, 1):
        assert sum(reply["status"] == "rank-uncertain" and reply["rank"] == rank for reply in replies) == 1
    assert len(run.pending) == 2


def test_notification_failure_does_not_change_confirmed_data_outcomes(tmp_path):
    from examples.workers.l4.pd_host.commands import CommandDispatcher  # noqa: PLC0415

    run, _submitted, _gate = _fake_run(tmp_path)

    def publish(reply):
        if reply["status"] == "rank-complete":
            raise OSError("client stopped reading")

    with pytest.raises(OSError, match="client stopped reading"), CommandDispatcher(run, publish) as dispatcher:
        dispatcher.submit(_command("known", "transfer", lost_reply=True))
    assert not run.pending


def test_observer_initialization_failure_happens_before_native_submission(tmp_path, monkeypatch):
    from examples.workers.l4.pd_host import commands  # noqa: PLC0415

    run, submitted, _gate = _fake_run(tmp_path)
    monkeypatch.setattr(commands, "ThreadPoolExecutor", Mock(side_effect=MemoryError("observer allocation failed")))
    with pytest.raises(MemoryError), commands.CommandDispatcher(run, Mock()):
        pytest.fail("observer allocation failure must precede command admission")
    assert not submitted and not run.pending


class _ServingStream:
    def __init__(self, rejected=None):
        self.rejected = rejected
        self.commands, self.replies, self.events = [], [], []

    def write(self, data):
        command = json.loads(data)
        self.commands.append(command)
        self.events.append(("send", command["task_id"]))
        headers = {key: command[key] for key in ("request_id", "task_id", "task_type", "target_instance")}
        self.replies.append({**headers, "status": "accepted"})
        rejected = command["task_id"] == self.rejected
        if command["task_type"] == "transfer":
            for entry in command["parameters"]["ranks"]:
                self.replies.append(
                    {
                        **headers,
                        "status": "rank-failed" if rejected else "rank-complete",
                        "rank": entry["source_rank"],
                        "error": "required write rejected" if rejected else None,
                        "uncertain": False,
                    }
                )
        self.replies.append(
            {
                **headers,
                "status": "failed" if rejected else "completed",
                "error": "required write rejected" if rejected else None,
                "uncertain": False,
            }
        )

    def flush(self):
        pass

    def readline(self):
        reply = self.replies.pop(0)
        self.events.append(("receive", reply["task_id"], reply["status"]))
        return json.dumps(reply).encode() + b"\n"


@pytest.mark.parametrize("failed_write", ["transfer-0", "transfer-1", "kv-check"])
def test_serving_client_does_not_submit_decode_after_a_required_write_fails(failed_write):
    from examples.workers.l4.pd_host.client import ServingClient, TaskFailed  # noqa: PLC0415

    stream = _ServingStream(rejected=failed_write)
    client = ServingClient({"prefill": [{}, {}], "decode": [{}, {}], "ranks_per_instance": 2}, stream)
    with pytest.raises(TaskFailed):
        client.request("request-A", 0, 1, seed=7)
    assert not any(command["task_id"].startswith("decode") for command in stream.commands)
    # A known failure was drained; a separate request can still use the same connection.
    stream.rejected = None
    client.request("request-B", 0, 1, seed=14)
    assert any(command["request_id"] == "request-B" and command["task_id"] == "decode-1" for command in stream.commands)


def test_serving_client_pipelines_next_prefill_before_reading_transfer_completion():
    from examples.workers.l4.pd_host.client import ServingClient  # noqa: PLC0415

    stream = _ServingStream()
    client = ServingClient({"prefill": [{}, {}], "decode": [{}, {}], "ranks_per_instance": 2}, stream)
    client.request("request-A", 0, 1, seed=7)
    assert stream.events.index(("send", "prefill-1")) < stream.events.index(("receive", "transfer-0", "completed"))


def test_client_correlates_out_of_order_task_receipts_and_rejects_wrong_identity():
    from examples.workers.l4.pd_host.client import ServingClient  # noqa: PLC0415

    stream = _ServingStream()
    client = ServingClient({"ranks_per_instance": 1}, stream)
    first = client.submit("A", "first", "compute", 0, {"operation": "add"})
    second = client.submit("B", "second", "compute", 1, {"operation": "add"})
    stream.replies = stream.replies[2:] + stream.replies[:2]
    assert client.wait(first)["task_id"] == "first"
    assert client.wait(second)["task_id"] == "second"
    third = client.submit("C", "third", "compute", 1, {})
    stream.replies[0]["target_instance"] = 0
    with pytest.raises(RuntimeError, match="identity"):
        client.wait(third)


@pytest.mark.parametrize("failure", ["empty-error", "uncertain", "rank-failed"])
def test_client_rejects_a_success_receipt_that_conflicts_with_write_outcomes(failure):
    from examples.workers.l4.pd_host.client import ServingClient  # noqa: PLC0415

    stream = _ServingStream()
    client = ServingClient({"ranks_per_instance": 1}, stream)
    key = client.submit("A", "write", "transfer", 0, {"ranks": [{"source_rank": 0}]})
    if failure == "rank-failed":
        stream.replies[1]["status"] = "rank-failed"
    else:
        stream.replies[-1]["error"] = "" if failure == "empty-error" else None
        stream.replies[-1]["uncertain"] = failure == "uncertain"
    with pytest.raises(RuntimeError, match="conflicts"):
        client.wait(key)


def test_invalid_fill_does_not_write_a_prefix(tmp_path):
    from examples.workers.l4.pd_host import main  # noqa: PLC0415

    result = tmp_path / "receipt"
    parameters = {"operation": "fill", "ranks": [{"rank": 0, "tiles": [[0, 1], [1, 10**400]]}]}
    command = {"parameters": parameters, "result_receipt": str(result)}
    copy = Mock()
    main._execute_compute(None, None, command, lambda _: object(), copy)
    copy.assert_not_called()
    receipt = json.loads(result.read_text())
    assert receipt["error"] and receipt["uncertain"] is False


@pytest.mark.parametrize("width", [0, -1, 2])
def test_invalid_client_topology_rejected_before_connect(monkeypatch, width):
    from examples.workers.l4.pd_host import client  # noqa: PLC0415

    connect = Mock(side_effect=AssertionError("opened a socket"))
    monkeypatch.setattr(client.socket, "socket", connect)
    config = {"ranks_per_instance": width, "prefill": [{}], "decode": [{}]}
    with pytest.raises(ValueError):
        client.run_client(config)
    connect.assert_not_called()
