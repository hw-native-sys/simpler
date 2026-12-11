# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent L3 and per-card Host tasks in one Direct MPI run."""

import argparse
import json
import os
import select
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from simpler.mpi_direct_supervisor import run_supervisor
from simpler.task_interface import TaskArgs, TaskCompletion
from simpler.worker import RemoteCallable

_MODULE = "examples.workers.l4.direct_mpi_tasks.main"
_IDENTITY = ("request_id", "task_id", "task_type", "target_instance")


def task_args(parameters):
    data = json.dumps(parameters).encode()
    args = TaskArgs()
    args.add_scalar(len(data))
    for offset in range(0, len(data), 8):
        args.add_scalar(int.from_bytes(data[offset : offset + 8], "little"))
    return args


def parameters(args):
    data = b"".join(args.scalar(index).to_bytes(8, "little") for index in range(1, args.scalar_count()))
    return json.loads(data[: args.scalar(0)])


def transfer(args):
    command = parameters(args)
    if command.get("gate"):
        with os.fdopen(os.open(command["gate"], os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as gate:
            if command.get("entered"):
                with open(command["entered"], "wb", buffering=0) as entered:
                    entered.write(b"x")
            if not select.select([gate], [], [], 20)[0] or gate.read(1) != b"x":
                raise TimeoutError("the client did not release the communication task")
    if command.get("fail"):
        raise RuntimeError("communication task failed")
    if command.get("after"):
        assert json.loads(Path(command["after"]).read_text()) == 3
    Path(command["result"]).write_text(json.dumps(command["value"]), encoding="utf-8")


def compute(_orch, args, _config):
    command = parameters(args)
    Path(command["result"]).write_text(json.dumps(sum(command["values"])), encoding="utf-8")


def observe(done, identity, submission_error, claim, publish, job_failed=lambda: False):
    if not claim.acquire(blocking=False):
        return
    error = submission_error
    try:
        pending = False
        while not done.wait(timeout=20):
            if job_failed():
                publish({**identity, "status": "unknown", "uncertain": True})
                return
            if not pending:
                publish({**identity, "status": "pending"})
                pending = True
    except Exception as failure:
        error = error or str(failure) or type(failure).__name__
    publish({**identity, "status": "failed" if error is not None else "completed", "error": error})


def controller(context):
    worker = context.create_worker(num_sub_workers=0)
    children = context.topology.children_of(0)
    targets = {
        kind: [spec.worker_id for spec in children if (spec.role == "subworker") == (kind == "transfer")]
        for kind in ("compute", "transfer")
    }
    handles = {
        kind: worker.register(
            RemoteCallable(f"{_MODULE}:{kind}"),
            workers=targets[kind],
        )
        for kind in targets
        if targets[kind]
    }
    worker.init()
    job_failed = worker._mpi_direct_session.job_failed or (lambda: False)
    path = Path(context.startup_parameters["socket"])
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, ExitStack() as observers:
        pools = {spec.worker_id: observers.enter_context(ThreadPoolExecutor(max_workers=1)) for spec in children}
        for pool in pools.values():
            pool.submit(lambda: None).result()
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(1)
            listener.settimeout(60)
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as stream:
                connection.settimeout(30)
                lock, seen, notifications = Lock(), set(), []

                def publish(reply):
                    try:
                        with lock:
                            connection.sendall(json.dumps(reply).encode() + b"\n")
                    except OSError as error:
                        notifications.append(error)
                        with suppress(OSError):
                            connection.shutdown(socket.SHUT_RDWR)

                def dispatch(orch, _args, config):
                    for line in stream:
                        command = json.loads(line)
                        if set(command) != {*_IDENTITY, "parameters"} or len(seen) >= 128:
                            raise ValueError("expected a task command; use at most 128 tasks per connection")
                        identity = {key: command[key] for key in _IDENTITY}
                        key = identity["request_id"], identity["task_id"]
                        if key in seen:
                            raise ValueError("duplicate task identity")
                        seen.add(key)
                        kind, target = identity["task_type"], identity["target_instance"]
                        try:
                            if kind not in handles or target not in targets[kind]:
                                raise ValueError("task type or target worker is unavailable")
                            if kind == "transfer":
                                identity["rank"] = command["parameters"]["rank"]
                            args, done, claim = task_args(command["parameters"]), TaskCompletion(), Lock()
                        except Exception as failure:
                            publish({**identity, "status": "failed", "error": str(failure) or type(failure).__name__})
                            continue
                        error = None
                        try:
                            if kind == "compute":
                                orch.submit_next_level(handles[kind], args, config, worker=target, completion=done)
                            else:
                                orch.submit_sub(handles[kind], args, worker=target, completion=done)
                        except Exception as failure:
                            error = str(failure) or type(failure).__name__
                        else:
                            publish({**identity, "status": "accepted"})
                        try:
                            pools[target].submit(observe, done, identity, error, claim, publish, job_failed)
                        except BaseException:
                            observe(done, identity, error, claim, publish, job_failed)
                            raise
                    # Drain before closing the receipt socket, including on client EOF.
                    print("DRAINING_ACCEPTED_TASKS", flush=True)
                    for pool in pools.values():
                        pool.shutdown(wait=True)

                try:
                    worker.run(dispatch)
                finally:
                    for pool in pools.values():
                        pool.shutdown(wait=True)
                if notifications:
                    raise notifications[0]
        finally:
            path.unlink(missing_ok=True)


def client(address, directory, host_only=False):
    directory = Path(directory)
    gate = directory / "release"
    started = directory / "entered"
    os.mkfifo(gate)
    os.mkfifo(started)
    with (
        os.fdopen(os.open(started, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as entered,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
    ):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            deadline = monotonic() + 60
            while True:
                try:
                    connection.connect(address)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if monotonic() >= deadline:
                        raise
                    sleep(0.05)
            connection.settimeout(30)
            with connection.makefile("rwb") as stream:
                commands, accepted, completed = {}, set(), set()

                def send(request, task, kind, **params):
                    command = {
                        "request_id": request,
                        "task_id": task,
                        "task_type": kind,
                        "target_instance": params["rank"] + (0 if host_only else 1) if kind == "transfer" else 0,
                        "parameters": {"result": str(directory / task), **params},
                    }
                    commands[task] = command
                    stream.write(json.dumps(command).encode() + b"\n")
                    stream.flush()

                def receive():
                    reply = json.loads(stream.readline())
                    command = commands[reply["task_id"]]
                    assert all(reply[key] == command[key] for key in _IDENTITY)
                    task, status = reply["task_id"], reply["status"]
                    if status == "accepted":
                        assert task not in accepted
                        accepted.add(task)
                    elif status != "pending":
                        assert status == "completed" and task in accepted and task not in completed, reply
                        completed.add(task)
                    print(json.dumps(reply), flush=True)

                send("A", "slow", "transfer", rank=0, value=3, gate=str(gate), entered=str(started))
                try:
                    while "slow" not in accepted:
                        receive()
                    assert select.select([entered], [], [], 20)[0] and entered.read(1) == b"x"
                    send("A", "following", "transfer", rank=0, value=9, after=str(directory / "slow"))
                    if not host_only:
                        send("A", "next-P", "compute", values=[2, 3])
                    send("B", "fast", "transfer", rank=1, value=7)
                    while not ({"fast"} if host_only else {"next-P", "fast"}).issubset(completed):
                        receive()
                    assert not {"slow", "following"}.intersection(completed)
                    print("INDEPENDENT_TASKS_COMPLETED_WHILE_RANK0_BLOCKED", flush=True)
                finally:
                    release.write(b"x")
                while len(completed) != len(commands):
                    receive()
                expected = {"slow": 3, "following": 9, "fast": 7, **({} if host_only else {"next-P": 5})}
                assert all(json.loads((directory / task).read_text()) == value for task, value in expected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "client"))
    parser.add_argument("socket")
    parser.add_argument("--topology")
    parser.add_argument("--directory")
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--python", default=os.sys.executable)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    if args.command == "client":
        client(args.socket, args.directory, args.host_only)
        return 0
    return run_supervisor(
        args.topology,
        f"{_MODULE}:controller",
        python_executable=args.python,
        mpirun_path=args.mpirun,
        startup_by_rank={0: {"parameters": {"socket": args.socket}}},
    )


if __name__ == "__main__":
    raise SystemExit(main())
