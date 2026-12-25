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
from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from simpler import Worker, WorkerSpec
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV
from simpler.task_interface import TaskArgs, TaskCompletion

from examples.workers.l4.direct_mpi_tasks.main import observe, task_args, transfer


def _connect(connection, address):
    deadline = monotonic() + 60
    while True:
        try:
            connection.connect(address)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            assert monotonic() < deadline
            sleep(0.05)
    connection.settimeout(20)


@contextmanager
def _rank_zero_gate(directory, mode):
    gate, entered = directory / "release", directory / "entered"
    os.mkfifo(gate)
    if mode in ("crash", "bad-route"):
        yield {"gate": str(gate)}, None, None
        return
    os.mkfifo(entered)
    with (
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        yield {"gate": str(gate), "entered": str(entered)}, started, release


@pytest.mark.parametrize("mode", ["normal", "early-exit", "disconnect", "failure", "crash", "bad-route"])
def test_independent_client_dispatches_compute_and_rank_tasks_in_one_mpi_run(tmp_path, mode):
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    address = str(tmp_path / "control.sock")
    command = [sys.executable, "-m", "examples.workers.l4.direct_mpi_tasks.main"]
    output, draining = [], Event()

    def collect(stream):
        for line in stream:
            output.append(line)
            if line.strip() == "DRAINING_ACCEPTED_TASKS":
                draining.set()

    env = os.environ.copy()
    env.pop(MPI_DIRECT_STARTUP_TOKEN_ENV, None)
    server = subprocess.Popen(
        [*command, "run", address],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=env if mode == "normal" else {**env, MPI_DIRECT_STARTUP_TOKEN_ENV: "stale-parent-token"},
    )
    reader = Thread(target=collect, args=(server.stdout,), daemon=True)
    reader.start()
    try:
        if mode == "normal":
            client_command = [*command, "client", address, "--directory", str(tmp_path)]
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
        elif mode == "early-exit":
            gate, entered = tmp_path / "release", tmp_path / "entered"
            os.mkfifo(gate)
            os.mkfifo(entered)
            # No reader remains when the callback tries to signal entry.
            params = dict(rank=0, result=str(tmp_path / "0"), value=0, gate=str(gate), entered=str(entered))
            task = dict(request_id="A", task_id=0, task_type="transfer", target_instance=1, parameters=params)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                _connect(connection, address)
                connection.sendall(json.dumps(task).encode() + b"\n")
                with connection.makefile("rb") as stream:
                    assert json.loads(stream.readline())["status"] == "accepted"
            assert draining.wait(10)
        else:
            with _rank_zero_gate(tmp_path, mode) as (gate_params, started, release):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    _connect(connection, address)
                    with connection.makefile("rwb") as stream:
                        for rank in (0, 1):
                            kind = "compute" if mode == "bad-route" and rank == 1 else "transfer"
                            params: dict[str, object] = dict(result=str(tmp_path / str(rank)), value=rank)
                            if kind == "compute":
                                params["values"] = [2, 3]
                            else:
                                params["rank"] = 99 if mode == "bad-route" and rank == 0 else rank
                                params.update(gate_params if rank == 0 else {"fail": mode == "failure"})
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
                        # Draining can start before rank 0 opens its end of the release FIFO.
                        assert started is not None
                        assert select.select([started], [], [], 10)[0] and started.read(1) == b"x"
                        assert not (tmp_path / "0").exists()
                    finally:
                        release.write(b"x")
        status = server.wait(timeout=10 if mode == "early-exit" else 35)
        assert (status == 0) == (mode in ("normal", "bad-route")), "".join(output)
        if mode == "early-exit":
            assert not (tmp_path / "0").exists()
        reader.join(5)
        expected = {"disconnect": {"0": 0, "1": 1}, "failure": {"0": 0}}.get(mode, {})
        assert all(json.loads((tmp_path / name).read_text()) == value for name, value in expected.items())
        reports = [
            json.loads(line)["mpi_direct_cleanup"] for line in output if line.startswith('{"mpi_direct_cleanup":')
        ]
        assert {report["rank"] for report in reports} == set(range(6))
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


@pytest.mark.parametrize("level", [3, 4])
def test_explicit_subworker_ids_route_scoped_and_unrestricted_calls(tmp_path, level):
    def record_pid(args):
        (tmp_path / str(args.scalar(0))).write_text(str(os.getpid()))

    cpus = [WorkerSpec(kind="sub", worker_id=i) for i in (15, 0, 8)]
    with Worker(WorkerSpec(level, children=cpus), transport="mailbox") as worker:
        children = worker.topology.subworkers
        selected = worker.register(record_pid, children=children[:1])
        all_workers = worker.register(record_pid, kind="sub")
        worker.init()
        pair = worker.register(record_pid, children=children[1:])

        def graph(orch, _args, _config):
            def submit(handle, output, target=None):
                args = TaskArgs()
                args.add_scalar(output)
                orch.submit_sub(handle, args, worker=target)

            submit(selected, 0)
            submit(all_workers, 1, 15)
            submit(pair, 2, 0)
            submit(pair, 3, 8)
            with pytest.raises(ValueError, match="SubWorker"):
                submit(all_workers, 4, 1)
            with pytest.raises(ValueError, match="requires a worker"):
                submit(pair, 5, 15)

        worker.run(worker.register(graph, kind="orch"))
        pids = [(tmp_path / str(i)).read_text() for i in range(4)]
        assert pids[0] == pids[1]
        assert len(set(pids)) == 3
        worker.unregister(pair)


@pytest.mark.direct_mpi
def test_a5_mpi_host_failure_identifies_the_target(require_mpi):
    require_mpi(native=True, default_mpich=True)
    spec = WorkerSpec(
        4, children=[WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), WorkerSpec(kind="sub", worker_id=17)]
    )
    with Worker(spec, platform="a5sim", runtime="host_build_graph", transport="mpi") as worker:
        handle = worker.register(transfer, children=worker.topology.subworkers)
        worker.init()
        done = TaskCompletion()

        def run(orch, _args, _config):
            orch.submit_sub(handle, task_args({"fail": True}), worker=17, completion=done)
            done.wait(10)

        with pytest.raises(
            RuntimeError, match=r"(?s)worker_id=17 rank=\d+ host=\S+ sequence=\d+.*communication task failed"
        ):
            worker.run(worker.register(run, kind="orch"))
        assert done.done


@pytest.mark.parametrize("remote", [False, True])
def test_busy_local_subworker_keeps_its_next_task_ready(tmp_path, remote):
    if remote:
        pytest.importorskip("mpi4py")
        if not (shutil.which("mpirun") or shutil.which("mpiexec")):
            pytest.skip("MPI launcher unavailable")
    cpus = [WorkerSpec(kind="sub", worker_id=i) for i in (2, 3, 1)[: 3 if remote else 2]]
    first = 2
    gate, entered = tmp_path / "gate", tmp_path / "entered"
    for path in (gate, entered):
        os.mkfifo(path)
    with (
        Worker(WorkerSpec(4, children=cpus), platform="a2a3sim", transport="mpi" if remote else "mailbox") as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        children = worker.topology.subworkers
        handle = worker.register(transfer, kind="sub")
        with pytest.raises(ValueError):
            worker.register(transfer, children=[children[0], children[0]])
        selected = worker.register(transfer, children=children[:1])
        worker.init()
        fast_handle = worker.register(transfer, children=children[1:2])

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

            with pytest.raises(ValueError):
                submit(first + 1, "invalid", 1, fn=selected)
            slow = submit(first, "slow", 3, fn=selected, gate=str(gate), entered=str(entered))
            try:
                assert select.select([started], [], [], 5)[0] and started.read(1) == b"x"
                following = submit(first, "following", 9, after=str(tmp_path / "slow"))
                fast = submit(first + 1, "fast", 7, fn=fast_handle)
                assert fast.wait(5) and json.loads((tmp_path / "fast").read_text()) == 7
                assert not slow.done
                if remote:
                    assert submit(1, "remote", 11).wait(5)
                    assert json.loads((tmp_path / "remote").read_text()) == 11
            finally:
                release.write(b"x")
            assert slow.wait(5) and following.wait(5)

        worker.run(worker.register(run, kind="orch"))
        worker.unregister(fast_handle)
        worker.unregister(selected)
        worker.unregister(handle)
        assert json.loads((tmp_path / "following").read_text()) == 9
