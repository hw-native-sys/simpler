# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hold the Network1 peer allocation and launch MPICH proxies on A5.

A new SSH session has the login groups, without the task's temporary device
group. Relay Hydra's arguments over a socket private to this run. Hydra talks
directly to mpirun and the SSH launcher waits for the actual proxy exit.
"""

import json
import os
import socket
import socketserver
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

SOCKET = ".network1-hydra.sock"
MARKER = Path("output/network1-ci/remote-task.env")


class HydraRequest(socketserver.StreamRequestHandler):
    def handle(self):
        argv = json.loads(self.rfile.readline(65536))
        if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("Expected Hydra arguments")
        result = subprocess.run([".venv/bin/hydra_pmi_proxy", *argv], stdin=subprocess.DEVNULL, check=False)
        self.wfile.write(f"{result.returncode}\n".encode())


def stop_request(task_id):
    # SSH owns the per-attempt staging directory. The queue may own the log directory.
    return Path(f".network1-stop-{task_id}")


def stop(task_id):
    request = stop_request(task_id)
    request.touch(exist_ok=False)
    deadline = time.monotonic() + 3
    # The holder renames this request on exit. An old acknowledgement alone is insufficient.
    while request.exists() or not request.with_suffix(".ack").exists():
        if time.monotonic() >= deadline:
            sys.exit(f"Peer did not acknowledge stop for {task_id}")
        time.sleep(0.1)
    print(f"Peer acknowledged stop for {task_id}")


def serve(*, proxy=True):
    if not os.environ.get("TASKQUEUE_TASK_ID") or not os.environ.get("TASK_DEVICE"):
        raise RuntimeError("The peer must hold a device allocation")
    request = stop_request(os.environ["TASKQUEUE_TASK_ID"])
    # Only A5 launches proxies in the reservation. A3 launches them over SSH.
    listener = socketserver.UnixStreamServer(SOCKET, HydraRequest) if proxy else nullcontext()
    with listener as server:
        if server is not None:
            os.chmod(SOCKET, 0o600)
            server.timeout = 0.25
        MARKER.with_suffix(".env.tmp").replace(MARKER)
        while not request.exists():
            if server is None:
                time.sleep(0.25)
            else:
                server.handle_request()
        request.replace(request.with_suffix(".ack"))


def launch(args):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(SOCKET)
        client.sendall(json.dumps(args).encode() + b"\n")
        with client.makefile("rb") as reply:
            return int(reply.readline())


if __name__ == "__main__":
    if sys.argv[1:] in (["--serve"], ["--hold"]):
        serve(proxy=sys.argv[1] == "--serve")
    elif len(sys.argv) == 3 and sys.argv[1] == "--stop":
        stop(sys.argv[2])
    else:
        sys.exit(launch(sys.argv[1:]))
