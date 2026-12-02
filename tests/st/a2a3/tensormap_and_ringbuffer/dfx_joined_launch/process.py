# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test-owned process boundary for gate resources and uncancellable native calls."""

import contextlib
import ctypes
import importlib
import itertools
import json
import os
import select
import signal
import subprocess
import sys
import time
import traceback
import uuid
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import cloudpickle
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import ChipCallable

from simpler_setup.tools.mpi_chip_evidence import local_chip_pids

from .notify import NativeNotifications, build_notify_helper

_MODULE = "tests.st.a2a3.tensormap_and_ringbuffer.dfx_joined_launch.process"
_scope_token = None
_owner_roots = []


def retain_until_owner_exit(resource):
    """Prevent Python/native finalizers from racing unconfirmed device uses."""
    if _scope_token is not None:
        _owner_roots.append(resource)


def attach_cleanup_failure(primary, cleanup):
    """Keep the original exception and record cleanup diagnostics without replacing its cause."""
    from simpler.worker import attach_exception_note  # noqa: PLC0415 -- only an error path needs the Worker module

    details = "".join(traceback.format_exception(type(cleanup), cleanup, cleanup.__traceback__, chain=False))
    attach_exception_note(primary, f"Resource cleanup also failed:\n{details}")


def _reserve_scope():
    while True:
        token = uuid.uuid4().hex
        prefix = f"sp-{token[:8]}-"
        if any(path.name.startswith(prefix) for path in Path("/dev/shm").iterdir()):
            continue
        marker = Path("/dev/shm") / (prefix + "gate-owner")
        try:
            descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        try:
            os.write(descriptor, b"\0")
        finally:
            os.close(descriptor)
        # Existing Worker namespace allocation also scans sp-<prefix>- names.
        # Reserve the prefix before this owner's worker can create any mailbox.
        # Use a plain reservation file: Worker.close may already unlink it, so
        # the parent's resource tracker must not also claim ownership of it.
        return token, marker


def _live_group(pgid):
    members = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_bytes().rsplit(b") ", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if int(fields[2]) == pgid and fields[0] not in (b"Z", b"X"):
            members.append(int(path.parent.name))
    return members


def _reclaim_owner(child, token):
    # The leader is deliberately unreaped until cleanup ends, so its PID/PGID
    # cannot be reused by another user's process while these names are retired.
    deadline = time.monotonic() + 5.0
    while True:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        live = _live_group(child.pid)
        if not live:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"gate scenario owner exit is unconfirmed; retain resources for {live}")
        time.sleep(min(0.01, remaining))  # Backoff only; actual process exit is the proof.
    prefixes = (f"dg-{token[:16]}-", f"sp-{token[:8]}-", f"simpler-cb-{child.pid}-")
    for path in Path("/dev/shm").iterdir():
        if path.name.startswith(prefixes):
            # Attaching here registers this exact remaining name before unlink,
            # including backings whose original resource tracker died with its owner.
            with contextlib.suppress(FileNotFoundError):
                memory = SharedMemory(name=path.name)
                try:
                    memory.unlink()
                finally:
                    memory.close()
    child.wait(timeout=max(0.01, deadline - time.monotonic()))


def run_isolated(function, args, directory, *, timeout=60.0, environment=None):
    """Run one scenario with a private process group and resource namespace.

    Device workers must be created with device_worker(), which keeps their
    children in this owner's group. No caller-owned Worker or mapping crosses
    the process boundary. An error never frees a backing while a device child
    might still access it: the full group exits before named memory is unlinked.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    token, marker = _reserve_scope()
    payload = directory / f"gate-owner-{token}.pickle"
    result = directory / f"gate-owner-{token}.json"
    read_fd = write_fd = None
    child = None
    try:
        payload.write_bytes(cloudpickle.dumps((function, args)))
        read_fd, write_fd = os.pipe()
        child = subprocess.Popen(
            [sys.executable, "-m", _MODULE, str(payload), str(result), str(write_fd), token],
            cwd=Path(__file__).resolve().parents[5],
            pass_fds=(write_fd,),
            start_new_session=True,
            env=environment,
        )
        os.close(write_fd)
        write_fd = None
        if not select.select([read_fd], [], [], timeout)[0]:
            raise TimeoutError(f"gate scenario exceeded its {timeout:g}s timeout")
        if os.read(read_fd, 1) != b"D":
            raise RuntimeError("gate scenario owner exited before reporting its result")
        outcome = json.loads(result.read_text())
        if not outcome["ok"]:
            details = outcome["traceback"]
            for note in outcome.get("notes", []):
                if note not in details:
                    details += "\n" + note
            raise RuntimeError(f"{outcome['type']}: {outcome['message']}\n{details}")
    finally:
        primary = sys.exc_info()[1]
        try:
            if child is not None:
                _reclaim_owner(child, token)
        except BaseException as cleanup:  # noqa: BLE001 -- preserve a pending scenario failure
            if primary is None:
                raise
            attach_cleanup_failure(primary, cleanup)
        finally:
            if read_fd is not None:
                os.close(read_fd)
            if write_fd is not None:
                os.close(write_fd)
            payload.unlink(missing_ok=True)
            if child is None:
                marker.unlink(missing_ok=True)


def run_native_scene(prepared_worker, handle, directory):
    """Run the preloaded interposer in a fresh, independently supervised MPI job."""

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = prepared_worker._resolve_handle(handle, expected_namespace="LOCAL_CHIP").target
    image = directory / "vector.chip"
    image.write_bytes(ctypes.string_at(int(target.buffer_ptr()), int(target.buffer_size())))
    devices = prepared_worker._mpi_direct_worker_specs[0].device_ids
    assert len(devices) == 1
    prepared_worker.close()
    library = build_notify_helper()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMI_", "PMIX_", "OMPI_COMM_WORLD_"))}
    env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(library), env.get("LD_PRELOAD"))))
    proc = subprocess.Popen(
        [sys.executable, "-m", _MODULE, "--mpi", str(devices[0]), str(directory), str(library)], env=env
    )
    try:
        status = proc.wait(timeout=90)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise
    if status:
        raise RuntimeError(f"isolated DFX MPI job exited with status {status}")


def launch_dfx(device, directory, library):
    root = Path(directory)
    prefixes = [str(root / name) for name in ("agreeing/run0", "agreeing/run1", "mixed/run0")]
    common = dict(socket=f"dfx-mpi-{uuid.uuid4().hex}", prefixes=prefixes, library=str(library))
    topology = MpiDirectTopology.local(
        "a2a3", "tensormap_and_ringbuffer", device_ids=[int(device)], launch_depth=2, collect_across_runs=True
    )
    reports = {}
    rc = run_supervisor(
        topology,
        f"{_MODULE}:mpi_dfx_controller",
        cleanup_reports=reports,
        startup_by_rank={
            0: {"parameters": {**common, "root": str(root), "chip": (root / "vector.chip").read_bytes()}},
            1: {
                "startup_hook": {
                    "import_path": (
                        "tests.st.a2a3.tensormap_and_ringbuffer.dfx_joined_launch.notify:install_leaf_notifications"
                    ),
                    "parameters": common,
                }
            },
        },
    )
    if rc == 0 and (set(reports) != {0, 1} or any(r.cleanup != "succeeded" for r in reports.values())):
        raise RuntimeError(f"incomplete MPI rank teardown: {reports}")
    return rc


def mpi_dfx_controller(context):
    params = context.startup_parameters
    root = Path(params["root"])
    worker = context.create_worker()
    handle = worker.register(ChipCallable.from_bytes(params["chip"]))
    controller = NativeNotifications(params["prefixes"], params["socket"])
    controller.pids = set(local_chip_pids(worker))
    worker._dfx_notify = controller
    module = importlib.import_module("tests.st.a2a3.tensormap_and_ringbuffer.test_dfx_joined_launch_attribution")
    cls = module.TestDfxJoinedLaunchAttribution
    cls._st_chip_handles = {
        "vector": handle,
        "vector_sig": cls.CALLABLE["callables"][0]["orchestration"]["signature"],
    }
    case = cls()
    case._notify = controller
    case._run_scenarios("a2a3", worker, root)
    controller.close()


def _entry(payload, result, write_fd, token):
    global _scope_token  # noqa: PLW0603 -- one disposable owner per interpreter
    _scope_token = token
    original_init = SharedMemory.__init__
    sequence = itertools.count()

    def owned_init(self, name=None, create=False, size=0):
        if create and name is None:
            name = f"dg-{token[:16]}-{next(sequence):x}"
        original_init(self, name=name, create=create, size=size)

    SharedMemory.__init__ = owned_init
    try:
        function, args = cloudpickle.loads(Path(payload).read_bytes())
        function(*args)
    except BaseException as error:  # noqa: BLE001 -- report before whole-owner recovery
        outcome = {
            "ok": False,
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "notes": getattr(error, "__notes__", []),
        }
    else:
        outcome = {"ok": True}
    temporary = Path(result).with_suffix(".tmp")
    temporary.write_text(json.dumps(outcome))
    temporary.replace(result)
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(write_fd, b"D")
    # Keep the owner PID reserved, including when executor atexit would hang.
    # The supervisor reclaims the entire group on both success and failure.
    while True:
        signal.pause()


if __name__ == "__main__":
    if sys.argv[1] == "--mpi":
        raise SystemExit(launch_dfx(*sys.argv[2:]))
    sys.modules[_MODULE] = sys.modules[__name__]
    try:
        _entry(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
    except BaseException:  # noqa: BLE001 -- never wait on interpreter finalizers after a report failure
        traceback.print_exc()
        os._exit(70)
