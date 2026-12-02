# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A failed MPI controller leaves no live execution rank."""

import os
import select
import signal
import socket
import struct
import subprocess
import sys
import time

from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._mpi_app import mpi_test_launcher


def _report_pid(args):
    args[0].buffer[:] = struct.pack("<I", os.getpid())


def abrupt_controller_exit():
    worker = Worker.current()
    record = [worker.create_buffer(4) for _ in range(3)]
    handle = worker.register(_report_pid)
    values = []
    for buffer in record:
        args = TaskArgs()
        args.add_tensor(buffer.tensor((4,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        values.append(args)
    worker.run(lambda orch, _args, _cfg: orch.submit_sub_group(handle, values))
    pids = [os.getpid()]
    for buffer in record:
        with buffer.host_view() as view:
            pids.append(struct.unpack("<I", view)[0])
        worker.release_buffer(buffer)
    assert len(set(pids)) == 4
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(20)
        conn.connect(sys.argv[1])
        conn.sendall(struct.pack("<4I", *pids))
        assert conn.recv(1) == b"K"
    os.kill(os.getpid(), signal.SIGKILL)


def test_all_mpi_executor_ranks_exit_when_their_controller_is_killed(tmp_path, monkeypatch):
    launcher = mpi_test_launcher(monkeypatch)
    address = str(tmp_path / "rank-list.sock")
    pidfds = []
    with socket.socket(socket.AF_UNIX) as listener, (tmp_path / "launcher.log").open("w") as output:
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(60)
        supervisor = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "simpler.mpi_direct_supervisor",
                "--platform",
                "a2a3sim",
                "--local-devices",
                "--sub-workers",
                "3",
                "--mpirun",
                launcher,
                "--app",
                "test_worker.test_orphan_child_reaping:abrupt_controller_exit",
                "--",
                address,
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        poller = select.poll()
        try:
            connection, _address = listener.accept()
            with connection, connection.makefile("rb") as stream:
                connection.settimeout(20)
                pids = struct.unpack("<4I", stream.read(16))
                assert len(set(pids)) == 4
                for pid in pids:
                    fd = os.pidfd_open(pid)
                    pidfds.append(fd)
                    poller.register(fd, select.POLLIN)
                connection.sendall(b"K")
            assert supervisor.wait(timeout=60) != 0
            deadline = time.monotonic() + 20
            pending = set(pidfds)
            while pending:
                remaining = max(0, int((deadline - time.monotonic()) * 1000))
                events = poller.poll(remaining)
                assert events, f"live MPI ranks after failed launcher exit: {len(pending)}"
                for fd, flags in events:
                    assert flags & (select.POLLIN | select.POLLHUP)
                    pending.remove(fd)
                    poller.unregister(fd)
        finally:
            # An open pidfd pins the identity of the test's own process.
            for fd in pidfds:
                try:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                finally:
                    os.close(fd)
            if supervisor.poll() is None:
                supervisor.terminate()
                supervisor.wait(timeout=10)
