# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event, Lock, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV
from simpler.task_interface import TaskCompletion
from simpler.worker import RemoteCallable, Worker

from examples.workers.l4.direct_mpi_tasks.main import observe, task_args, transfer


@pytest.mark.parametrize("mode", ["normal", "host", "disconnect", "failure", "crash", "bad-route"])
def test_independent_client_dispatches_compute_and_rank_tasks_in_one_mpi_run(tmp_path, mode):
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    nodes = ([] if mode == "host" else [{"device_ids": [0, 1]}]) + [{"role": "subworker"} for _ in range(2)]
    topology = {
        "controller_host": "127.0.0.1",
        "executor_ranks": [
            {"rank": index + 1, "worker_id": index, "host": "127.0.0.1", "platform": "a2a3sim", **node}
            for index, node in enumerate(nodes)
        ],
    }
    placement, address = tmp_path / "topology.json", str(tmp_path / "control.sock")
    placement.write_text(json.dumps(topology), encoding="utf-8")
    command = [sys.executable, "-m", "examples.workers.l4.direct_mpi_tasks.main"]
    output, draining = [], Event()

    def collect(stream):
        for line in stream:
            output.append(line)
            if line.strip() == "DRAINING_ACCEPTED_TASKS":
                draining.set()

    server = subprocess.Popen(
        [*command, "run", address, "--topology", str(placement), "--mpirun", launcher],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env={**os.environ, MPI_DIRECT_STARTUP_TOKEN_ENV: "stale-parent-token"},
    )
    reader = Thread(target=collect, args=(server.stdout,), daemon=True)
    reader.start()
    try:
        if mode in ("normal", "host"):
            client_command = [*command, "client", address, "--directory", str(tmp_path)]
            client_command += ["--host-only"] if mode == "host" else []
            client = subprocess.run(
                client_command,
                capture_output=True,
                text=True,
                timeout=75,
                check=False,
            )
            assert client.returncode == 0, client.stdout + client.stderr
            assert "INDEPENDENT_TASKS_COMPLETED_WHILE_RANK0_BLOCKED" in client.stdout
            replies = [json.loads(line) for line in client.stdout.splitlines() if line.startswith("{")]
            assert {reply["rank"] for reply in replies if reply["task_type"] == "transfer"} == {0, 1}
        else:
            gate = tmp_path / "release"
            os.mkfifo(gate)
            writer = (
                nullcontext(None)
                if mode in ("crash", "bad-route")
                else os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0)
            )
            with writer as release:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    deadline = monotonic() + 60
                    while True:
                        try:
                            connection.connect(address)
                            break
                        except (FileNotFoundError, ConnectionRefusedError):
                            assert monotonic() < deadline
                            sleep(0.05)
                    connection.settimeout(20)
                    with connection.makefile("rwb") as stream:
                        for rank in (0, 1):
                            kind = "compute" if mode == "bad-route" and rank == 1 else "transfer"
                            params: dict[str, object] = dict(result=str(tmp_path / str(rank)), value=rank)
                            if kind == "compute":
                                params["values"] = [2, 3]
                            else:
                                params["rank"] = 99 if mode == "bad-route" and rank == 0 else rank
                                params.update(gate=str(gate)) if rank == 0 else params.update(fail=mode == "failure")
                            target = 0 if kind == "compute" else (99 if mode == "bad-route" and rank == 0 else rank + 1)
                            identity = dict(request_id="A", task_id=rank, task_type=kind, target_instance=target)
                            stream.write(json.dumps(dict(identity, parameters=params)).encode() + b"\n")
                        stream.flush()
                        replies = []
                        while not any(
                            reply["task_id"] == 1 and reply["status"] in ("completed", "failed") for reply in replies
                        ):
                            replies.append(json.loads(stream.readline()))
                        terminal = replies[-1]
                        assert (terminal["request_id"], terminal["target_instance"]) == (
                            "A",
                            0 if mode == "bad-route" else 2,
                        )
                        expected_kind = "compute" if mode == "bad-route" else "transfer"
                        assert terminal["task_type"] == expected_kind
                        assert terminal.get("rank", 1) == 1
                        assert terminal["status"] == ("failed" if mode == "failure" else "completed")
                        if mode == "bad-route":
                            assert any(reply["task_id"] == 0 and reply["status"] == "failed" for reply in replies)
                            assert json.loads((tmp_path / "1").read_text()) == 5
                if release is not None:
                    try:
                        assert draining.wait(10), "client EOF did not enter the accepted-task drain"
                        assert not (tmp_path / "0").exists()
                    finally:
                        release.write(b"x")
        assert (server.wait(timeout=35) == 0) == (mode in ("normal", "host", "bad-route")), "".join(output)
        reader.join(5)
        expected = {"disconnect": {"0": 0, "1": 1}, "failure": {"0": 0}}.get(mode, {})
        assert all(json.loads((tmp_path / name).read_text()) == value for name, value in expected.items())
        reports = [
            json.loads(line)["mpi_direct_cleanup"] for line in output if line.startswith('{"mpi_direct_cleanup":')
        ]
        assert {report["rank"] for report in reports} == set(range(3 if mode == "host" else 6))
        assert all(report["cleanup"] == "succeeded" and not report["failures"] for report in reports)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=5)
        reader.join(5)
        (tmp_path / "server.log").write_text("".join(output), encoding="utf-8")


@pytest.mark.parametrize("failure", [False, True])
def test_observer_keeps_the_task_after_timeout_until_its_real_terminal(failure):
    release, published = Event(), Event()
    replies, identity = [], dict(request_id="A", task_id=7, task_type="transfer", target_instance=0)

    class Completion:
        first = True

        def wait(self, timeout=None):
            if self.first:
                self.first = False
                return False
            assert release.wait(3), "the observer stopped before the actual terminal"
            if failure:
                raise RuntimeError("write rejected")
            return True

    def publish(reply):
        replies.append(reply)
        published.set()

    with ThreadPoolExecutor() as pool:
        done, claim = Completion(), Lock()
        future = pool.submit(observe, done, identity, None, claim, publish)
        try:
            assert published.wait(2)
            assert replies == [{**identity, "status": "pending"}]
            assert not future.done()
        finally:
            release.set()
        future.result(3)
        observe(done, identity, None, claim, publish)
    assert len(replies) == 2
    assert replies[-1] == {
        **identity,
        "status": "failed" if failure else "completed",
        "error": "write rejected" if failure else None,
    }


def test_observer_reports_unknown_when_the_mpi_session_has_ended():
    replies = []
    observe(SimpleNamespace(wait=lambda **_: False), {"task_id": 8}, None, Lock(), replies.append, lambda: True)
    assert replies == [{"task_id": 8, "status": "unknown", "uncertain": True}]


@pytest.mark.parametrize("remote", [False, True])
def test_busy_local_subworker_keeps_its_next_task_ready(tmp_path, remote):
    if remote:
        pytest.importorskip("mpi4py")
        if not (shutil.which("mpirun") or shutil.which("mpiexec")):
            pytest.skip("MPI launcher unavailable")
    deployment = {"children": [{"role": "subworker"}, {"platform": "a2a3sim", "device_ids": [0]}]} if remote else None
    gate, entered = tmp_path / "gate", tmp_path / "entered"
    for path in (gate, entered):
        os.mkfifo(path)
    with (
        Worker(level=4, num_sub_workers=2, deployment=deployment) as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        handle = worker.register(transfer)
        remote_handle = (
            worker.register(RemoteCallable("examples.workers.l4.direct_mpi_tasks.main:transfer"), workers=[0])
            if remote
            else None
        )
        worker.init()

        def run(orch, _args, _config):
            def submit(target, name, value, fn=handle, **params):
                done = TaskCompletion()
                orch.submit_sub(
                    fn,
                    task_args(dict(result=str(tmp_path / name), value=value, **params)),
                    worker=target,
                    completion=done,
                )
                return done

            slow = submit(0, "slow", 3, gate=str(gate), entered=str(entered))
            try:
                assert select.select([started], [], [], 5)[0] and started.read(1) == b"x"
                following = submit(0, "following", 9, after=str(tmp_path / "slow"))
                fast = submit(1, "fast", 7)
                assert fast.wait(5) and json.loads((tmp_path / "fast").read_text()) == 7
                assert not slow.done
                if remote:
                    assert remote_handle is not None
                    assert submit(0, "remote", 11, fn=remote_handle).wait(5)
                    assert json.loads((tmp_path / "remote").read_text()) == 11
            finally:
                release.write(b"x")
            assert slow.wait(5) and following.wait(5)

        worker.run(run)
        assert json.loads((tmp_path / "following").read_text()) == 9
