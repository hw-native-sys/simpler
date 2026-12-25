# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""External process owner for a Direct MPI Worker tree."""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import math
import os
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path
from typing import Any

from .mpi_direct_bootstrap import encode_startup, send_startup
from .mpi_direct_cleanup import (
    MpiDirectCleanupLedger,
    MpiDirectCleanupReport,
    _CleanupReceiver,
    _print_cleanup_reports,
)
from .mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV, _gate_recv, _gate_send
from .mpi_direct_topology import MpiDirectTopology, expand_l4_mpi_topology
from .startup_artifacts import read_startup_artifacts

_EXPORTED_ENV_VARS = (
    "SIMPLER_MPI_L2_TRACE",
    "PATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "PYTHONNOUSERSITE",
    "PYTHONUNBUFFERED",
    "ASCEND_HOME_PATH",
    "ASCEND_OPP_PATH",
    MPI_DIRECT_STARTUP_TOKEN_ENV,
)
_A2A3_TIMEOUT_ENV_VARS = (
    "SIMPLER_OP_EXECUTE_TIMEOUT_US",
    "SIMPLER_STREAM_SYNC_TIMEOUT_MS",
    "SIMPLER_SCHEDULER_TIMEOUT_MS",
)


class _StartupGateRankFailure(RuntimeError):
    pass


class _DeviceAdmissionFailure(RuntimeError):
    pass


def _host_slots(topology: MpiDirectTopology, first_rank: int = 0) -> tuple[tuple[str, int], ...]:
    return tuple((host, sum(1 for _ in ranks)) for host, ranks in groupby(topology.hosts[first_rank:]))


def _detect_launcher_family(mpirun_path: str) -> str:
    output_parts = []
    for flag in ("--version", "-info"):
        try:
            result = subprocess.run(
                [mpirun_path, flag],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            output_parts.append(f"{flag}: {exc}")
            continue
        output_parts.append(result.stdout)
        lowered = result.stdout.lower()
        if "open mpi" in lowered or "openrte" in lowered:
            return "openmpi"
        if "hydra" in lowered or "mpich" in lowered:
            return "mpich"
    detail = "\n".join(part.strip() for part in output_parts if part.strip())
    raise RuntimeError(
        f"cannot identify MPI launcher {mpirun_path!r}; pass --launcher-family openmpi or mpich"
        + (f"\n{detail}" if detail else "")
    )


def _mpi_vendor_family(vendor: str) -> str:
    lowered = vendor.lower()
    if "open mpi" in lowered or "openmpi" in lowered:
        return "openmpi"
    if "mpich" in lowered or "mvapich" in lowered or "intel(r) mpi" in lowered or "intel mpi" in lowered:
        return "mpich"
    raise RuntimeError(f"unsupported mpi4py MPI vendor {vendor!r}")


def _detect_mpi4py_family(python_executable: str | None = None) -> tuple[str, str]:
    script = (
        "import mpi4py; "
        "mpi4py.rc.initialize = False; "
        "mpi4py.rc.finalize = False; "
        "from mpi4py import MPI; "
        "print(MPI.get_vendor()[0])"
    )
    try:
        result = subprocess.run(
            [python_executable or sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"cannot inspect mpi4py with {python_executable or sys.executable!r}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"cannot import mpi4py with {python_executable or sys.executable!r}" + (f"\n{detail}" if detail else "")
        )
    vendor = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if not vendor:
        raise RuntimeError(f"mpi4py did not report its MPI vendor with {python_executable or sys.executable!r}")
    return _mpi_vendor_family(vendor), vendor


@contextlib.contextmanager
def _launcher_hostfile(topology: MpiDirectTopology, launcher_family: str, first_rank: int = 0):
    if launcher_family != "mpich":
        yield None
        return
    with tempfile.NamedTemporaryFile(mode="w", prefix="simpler-mpi-hosts-", suffix=".txt", encoding="utf-8") as stream:
        for host, slots in _host_slots(topology, first_rank):
            stream.write(f"{host}:{slots}\n")
        stream.flush()
        yield stream.name


def _family_launcher_args(
    topology: MpiDirectTopology, launcher_family: str, hostfile_path: str | None, first_rank: int = 0
) -> list[str]:
    # Use the same timeout profile for the supervisor's budget and remote device ranks.
    exported = _EXPORTED_ENV_VARS + (_A2A3_TIMEOUT_ENV_VARS if topology.has_a2a3_devices else ())
    if launcher_family == "mpich":
        if not hostfile_path:
            raise ValueError("MPICH/Hydra launch requires a local hostfile")
        args = ["-f", hostfile_path]
        for name in exported:
            if name == MPI_DIRECT_STARTUP_TOKEN_ENV or name in os.environ:
                if name == MPI_DIRECT_STARTUP_TOKEN_ENV:
                    args.extend(("-genvlist", name))
                else:
                    args.extend(("-genv", name, os.environ[name]))
        return args
    if launcher_family == "openmpi":
        host_spec = ",".join(f"{host}:{slots}" for host, slots in _host_slots(topology, first_rank))
        args = ["--host", host_spec, "--map-by", "slot", "--bind-to", "none"]
        if os.geteuid() == 0:
            args.append("--allow-run-as-root")
        for name in exported:
            if name == MPI_DIRECT_STARTUP_TOKEN_ENV or name in os.environ:
                args.extend(("-x", name))
        return args
    raise ValueError(f"unsupported MPI launcher family {launcher_family!r}")


def _build_command(  # noqa: PLR0913 -- launcher construction mirrors the complete MPI CLI surface
    topology: MpiDirectTopology,
    *,
    mpirun_path: str,
    controller: str,
    launcher_family: str,
    hostfile_path: str | None = None,
    manifest_json: str,
    python_executable: str | None = None,
    startup_port: int,
    first_rank: int = 0,
) -> list[str]:
    # Hydra changes directories before executing the rank wrapper. Its explicit
    # wrapper selects the actual working directory on each host.
    use_common_directory = (
        launcher_family == "mpich" and python_executable is not None and (first_rank or len(set(topology.hosts)) > 1)
    )
    rank_directory = []
    if use_common_directory and not any(arg.partition("=")[0] in ("-wdir", "--wdir") for arg in topology.launcher_args):
        rank_directory = ["-wdir", "/"]
    if use_common_directory and controller and Path(controller).is_file():
        # A controller script is relative to the directory that invoked the launcher.
        controller = str(Path(controller).absolute())
    return [
        mpirun_path,
        *_family_launcher_args(topology, launcher_family, hostfile_path, first_rank),
        *rank_directory,
        *topology.launcher_args,
        "-np",
        str(topology.world_size - first_rank),
        python_executable or sys.executable,
        "-m",
        "simpler.mpi_direct_runtime",
        "--manifest-json",
        manifest_json,
        "--controller",
        controller,
        "--startup-host",
        topology.controller_host,
        "--startup-port",
        str(startup_port),
    ]


def _drain_failed_startup(
    topology: MpiDirectTopology,
    token: str,
    listener: socket.socket,
    proc: subprocess.Popen[Any],
    peers: dict[int, socket.socket],
    failure: Exception,
    first_rank: int,
) -> None:
    deadline = time.monotonic() + topology.session_timeout_s

    def reject(peer: socket.socket) -> None:
        remaining = max(0.001, deadline - time.monotonic())
        with contextlib.suppress(OSError):
            peer.settimeout(remaining)
            _gate_send(
                peer, {"token": token, "state": "failed", "error": str(failure)[:4096], "cleanup_timeout_s": remaining}
            )

    for peer in peers.values():
        reject(peer)
    while len(peers) < topology.world_size - first_rank:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or proc.poll() is not None:
            return
        listener.settimeout(min(0.25, remaining))
        try:
            peer, _address = listener.accept()
        except socket.timeout:
            continue
        try:
            message = _gate_recv(peer, min(deadline, time.monotonic() + 5.0))
            rank = message.get("rank")
            if message.get("token") == token and type(rank) is int and first_rank <= rank < topology.world_size:
                if rank not in peers and message.get("state") in ("ready", "failed"):
                    peers[rank] = peer
                reject(peer)
        except (OSError, ValueError):
            pass
        finally:
            if peer not in peers.values():
                peer.close()

    acknowledged = 0
    for peer in peers.values():
        with contextlib.suppress(OSError, ValueError):
            message = _gate_recv(peer, deadline)
            if message.get("token") == token and message.get("state") == "cleaned":
                acknowledged += 1
    if acknowledged < len(peers):
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))


def _joined_startup_deadline(control: socket.socket, deadline: float) -> float:
    confirmation = _gate_recv(control, deadline)
    if confirmation.get("state") != "joined":
        raise RuntimeError("the application did not confirm its MPI communicator")
    limit = confirmation.get("startup_deadline")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
        raise ValueError("invalid MPI Worker startup deadline")
    return min(deadline, limit)


def _startup_gate(  # noqa: PLR0912 -- one owner validates bootstrap, readiness and rank failure messages
    topology: MpiDirectTopology,
    token: str,
    listener: socket.socket,
    proc: subprocess.Popen[Any],
    startup_payloads: Mapping[int, bytes] | None = None,
    *,
    external: tuple[socket.socket, dict[str, object]] | None = None,
) -> None:
    deadline = time.monotonic() + topology.startup_timeout_s
    peers: dict[int, socket.socket] = {}
    ready_at: dict[int, float] = {}
    root_deadline = deadline
    bootstrapped: set[int] = set()
    failure: Exception | None = None
    first_rank = int(external is not None)
    try:
        while len(peers) < topology.world_size - first_rank:
            if external is not None and select.select([external[0]], [], [], 0)[0]:
                failure = RuntimeError("Worker exited before MPI startup completed")
                break
            if proc.poll() is not None:
                raise RuntimeError(f"MPI job exited before startup gate completed (status {proc.returncode})")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if not topology.uses_native_progress:
                    raise TimeoutError("MPI startup gate timed out waiting for all ranks")
                missing = sorted(set(range(first_rank, topology.world_size)).difference(peers))
                failure = TimeoutError(
                    f"MPI startup gate timed out waiting for all ranks: ready={sorted(peers)}, missing={missing}"
                )
                break
            listener.settimeout(min(0.25, remaining))
            try:
                peer, _address = listener.accept()
            except socket.timeout:
                continue
            try:
                message = _gate_recv(peer, min(deadline, time.monotonic() + 5.0))
                if message.get("token") != token:
                    peer.close()
                    continue
                try:
                    rank = int(message.get("rank", -1))  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise _StartupGateRankFailure("invalid MPI startup rank") from exc
                if rank < first_rank or rank >= topology.world_size or rank in peers:
                    raise _StartupGateRankFailure(f"invalid or duplicate MPI startup rank {rank}")
                if message.get("state") == "bootstrap":
                    if startup_payloads is None or rank in bootstrapped:
                        raise _StartupGateRankFailure(f"unexpected bootstrap request from rank {rank}")
                    _gate_send(peer, {"token": token, "state": "bootstrap", "timeout_s": deadline - time.monotonic()})
                    send_startup(peer, startup_payloads.get(rank, encode_startup({})), deadline)
                    bootstrapped.add(rank)
                    peer.close()
                    continue
                if message.get("state") == "failed":
                    peers[rank] = peer
                    failure = _StartupGateRankFailure(
                        f"rank {rank} failed before MPI initialization: {message.get('error', '')}"
                    )
                    break
                if message.get("state") != "ready":
                    raise _StartupGateRankFailure(f"rank {rank} sent invalid startup state")
                if external is not None:
                    ready_at[rank] = time.monotonic()
                peers[rank] = peer
            except _StartupGateRankFailure:
                with contextlib.suppress(OSError):
                    peer.close()
                raise
            except (OSError, ValueError):
                with contextlib.suppress(OSError):
                    peer.close()
                continue
        if failure is None:
            try:
                response: dict[str, object] = {"token": token, "state": "go_mpi"}
                if external is not None:
                    control, identity = external
                    control.settimeout(max(0.001, deadline - time.monotonic()))
                    _gate_send(control, {"state": "prepared", **identity})
                    mpi_port = _gate_recv(control, deadline).get("mpi_port")
                    if not isinstance(mpi_port, str) or not mpi_port:
                        raise ValueError("invalid MPI join port")
                    response["mpi_port"] = mpi_port
                for peer_rank in sorted(peers):
                    _gate_send(peers[peer_rank], response)
                if external is not None:
                    root_deadline = _joined_startup_deadline(external[0], deadline)
            except (OSError, RuntimeError, ValueError) as exc:
                failure = exc
        if failure is not None:
            _drain_failed_startup(topology, token, listener, proc, peers, failure, first_rank)
            raise failure
        if external is not None:
            for rank in sorted(peers):
                try:
                    # The rank starts this interval before sending READY. Measuring
                    # it on receipt charges transit conservatively across hosts.
                    budget = max(0.0, root_deadline - ready_at[rank])
                    _gate_send(peers[rank], {"token": token, "state": "initialize_l2", "startup_budget_s": budget})
                except OSError as exc:
                    raise _DeviceAdmissionFailure(f"could not admit MPI Worker rank {rank}") from exc
    except BaseException as exc:
        if failure is None:
            for peer in peers.values():
                with contextlib.suppress(OSError):
                    _gate_send(peer, {"token": token, "state": "failed", "error": str(exc)[:4096]})
        raise
    finally:
        for peer in peers.values():
            with contextlib.suppress(OSError):
                peer.close()
        listener.close()


def _terminate_job(proc: subprocess.Popen[Any], timeout_s: float = 5.0) -> None:
    if proc.poll() is not None:
        proc.wait()
        return
    with contextlib.suppress(OSError, ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(OSError, ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=timeout_s)


def _wait_for_runtime_failure(
    proc: subprocess.Popen[Any],
    receiver: _CleanupReceiver,
    ledger: MpiDirectCleanupLedger,
    timeout_s: float,
    control: socket.socket | None = None,
    failure_timeout_s: float | None = None,
) -> int:
    while proc.poll() is None:
        if control is not None and select.select([control], [], [], 0)[0]:
            receiver.request_failure(f"{ledger.snapshot()[0].role} application disconnected")
        if not receiver.wait_for_failure(0.1):
            continue
        deadline = time.monotonic() + (failure_timeout_s if failure_timeout_s is not None else timeout_s)
        while proc.poll() is None and any(report.sequence < 2 for report in ledger.snapshot().values()):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        pending = [report.rank for report in ledger.snapshot().values() if report.sequence < 2]
        with contextlib.suppress(OSError, ValueError):
            print(json.dumps({"mpi_direct_failure": receiver.failure, "pending_cleanup_ranks": pending}), flush=True)
        _terminate_job(proc)
        return 1
    status = int(proc.wait())
    if control is not None and status == 0:
        deadline = time.monotonic() + timeout_s
        while not receiver.wait_for_failure(0) and ledger.snapshot()[0].sequence < 2:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or select.select([control], [], [], min(0.1, remaining))[0]:
                receiver.request_failure(f"{ledger.snapshot()[0].role} application cleanup was not confirmed")
                break
        # Executor reports are acknowledged synchronously before those processes
        # exit. Only the application (outside mpirun) can still be finishing.
        unconfirmed = [
            rank
            for rank, report in ledger.snapshot().items()
            if report.sequence != 2
            or report.cleanup != "succeeded"
            or report.command != ("observed" if rank else "not_observed")
        ]
        if unconfirmed:
            receiver.request_failure(f"MPI Worker shutdown not confirmed for ranks {unconfirmed}")
    return status or int(receiver.wait_for_failure(0))


@contextlib.contextmanager
def _job_termination_handlers():
    previous = {}

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, terminate)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _load_launch_topology(
    path: str,
    expand_l2: bool,
    startup_by_rank: Mapping[int, dict] | None = None,
    *,
    first_rank: int = 0,
) -> tuple[MpiDirectTopology, dict[int, bytes] | None]:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("MPI direct topology root must be an object")
    preparation = data.pop("scheduler_startup", None)
    rank_map = None
    if expand_l2:
        data, rank_map = expand_l4_mpi_topology(data)
    topology = MpiDirectTopology.from_dict(data)
    if preparation:
        if not isinstance(preparation, dict):
            raise ValueError("scheduler_startup must be an object")
        if startup_by_rank is not None:
            raise ValueError("rank startup records must have a single source")
        schedulers = [spec.rank for spec in topology.executors if spec.level >= 3]
        if not schedulers:
            raise ValueError("scheduler_startup requires a non-root scheduler")
        # Only the local supervisor can open the application's paths. The
        # encoded, path-free record is shared by every non-root scheduler.
        preparation["startup_artifacts"] = read_startup_artifacts(preparation.get("startup_artifacts", []))
        payload = encode_startup(preparation)
        return topology, dict.fromkeys(schedulers, payload)
    if startup_by_rank is None:
        return topology, None
    input_ranks = range(topology.world_size) if rank_map is None else rank_map
    if any(type(rank) is not int or rank < first_rank or rank not in input_ranks for rank in startup_by_rank):
        raise ValueError("startup_by_rank contains a rank outside the static topology")
    payloads = {}
    for original, record in startup_by_rank.items():
        rank = original if rank_map is None else rank_map[original]
        payloads[rank] = encode_startup(record)
        if record.get("startup_hook") is not None and (rank == 0 or topology.executor_for_rank(rank).level < 3):
            raise ValueError("startup_hook requires a non-root scheduler")
    return topology, payloads


def run_supervisor(
    topology_path: str,
    controller: str,
    *,
    mpirun_path: str = "mpirun",
    launcher_family: str = "auto",
    python_executable: str | None = None,
    cleanup_reports: dict[int, MpiDirectCleanupReport] | None = None,
    startup_by_rank: Mapping[int, dict] | None = None,
    external_controller: tuple[socket.socket, int] | None = None,
    expand_l2: bool = True,
) -> int:
    """Own a static MPI job and optionally bootstrap each rank before MPI init.

    Records may contain startup_artifacts (path-free byte descriptions),
    inner_l3_worker and remote_task_dispatcher registry entries, a startup_hook
    manifest, and controller parameters. Each encoded record is limited to
    256 MiB and travels over the authenticated startup socket, never argv.

    Compact L4 topologies expand card placements by default. Startup records
    for compact entries follow their original L3 ranks through the expansion.
    """
    control, external_session_id = external_controller or (None, 0)
    first_rank = int(control is not None)
    topology, startup_payloads = _load_launch_topology(topology_path, expand_l2, startup_by_rank, first_rank=first_rank)
    if external_controller is None and topology.controller_level > 4:
        raise ValueError("L5 and L6 controllers require Worker(spec) automatic MPI launch")
    if external_controller is not None and not topology.uses_native_progress:
        raise ValueError("external MPI controllers require a native Direct MPI topology")
    if launcher_family == "auto":
        launcher_family = _detect_launcher_family(mpirun_path)
    mpi4py_family, mpi4py_vendor = _detect_mpi4py_family(python_executable)
    if mpi4py_family != launcher_family:
        raise RuntimeError(
            f"MPI launcher family is {launcher_family}, but mpi4py is linked to "
            f"{mpi4py_vendor} ({mpi4py_family}); use a matching launcher or rebuild "
            "mpi4py with the launcher's MPI compiler"
        )
    session_id = external_session_id or secrets.randbits(64) or 1
    gate_token = secrets.token_urlsafe(32)
    job_id = secrets.token_hex(16)
    ledger = MpiDirectCleanupLedger(topology, job_id, session_id)
    try:
        coordinate_failure = topology.uses_native_progress
        with (
            _job_termination_handlers(),
            _CleanupReceiver(topology.controller_host, gate_token, ledger, coordinate_failure) as receiver,
        ):
            manifest = topology.runtime_manifest(session_id)
            if control is not None:
                manifest["external_controller"] = True
            manifest["bootstrap"] = startup_payloads is not None
            manifest["cleanup_report"] = {"job_id": job_id, "port": receiver.port}
            failure_timeout_s = topology.failure_cleanup_timeout_s
            if coordinate_failure:
                manifest["cleanup_report"]["coordinate_failure"] = True
                manifest["cleanup_report"]["failure_timeout_s"] = failure_timeout_s
            manifest_json = base64.urlsafe_b64encode(
                json.dumps(manifest, separators=(",", ":")).encode("utf-8")
            ).decode("ascii")
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((topology.controller_host, 0))
            listener.listen(topology.world_size)
            gate_port = int(listener.getsockname()[1])
            proc: subprocess.Popen[Any] | None = None
            try:
                with _launcher_hostfile(topology, launcher_family, first_rank) as hostfile_path:
                    command = _build_command(
                        topology,
                        mpirun_path=mpirun_path,
                        controller=controller,
                        launcher_family=launcher_family,
                        hostfile_path=hostfile_path,
                        manifest_json=manifest_json,
                        python_executable=python_executable,
                        startup_port=gate_port,
                        first_rank=first_rank,
                    )
                    # Hydra -genvlist can omit the last environment entry on remote proxies.
                    launcher_env = {MPI_DIRECT_STARTUP_TOKEN_ENV: gate_token}
                    for name, value in os.environ.items():
                        launcher_env.setdefault(name, value)
                    proc = subprocess.Popen(command, start_new_session=True, env=launcher_env)
                    identity = {
                        "job_id": job_id,
                        "token": gate_token,
                        "cleanup_port": receiver.port,
                        "failure_timeout_s": failure_timeout_s,
                    }
                    external = (control, identity) if control is not None else None
                    gate_options = {"external": external} if external is not None else {}
                    try:
                        _startup_gate(topology, gate_token, listener, proc, startup_payloads, **gate_options)
                    except _DeviceAdmissionFailure as exc:
                        receiver.request_failure(str(exc))
                    if coordinate_failure:
                        return _wait_for_runtime_failure(
                            proc, receiver, ledger, topology.session_timeout_s, control, failure_timeout_s
                        )
                    return int(proc.wait())
            except BaseException:
                with contextlib.suppress(OSError):
                    listener.close()
                if proc is not None:
                    _terminate_job(proc)
                raise
    finally:
        if cleanup_reports is not None:
            cleanup_reports.update(ledger.snapshot())
        _print_cleanup_reports(ledger)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--controller", required=True, help="Python file with main(context), or module:callable")
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--launcher-family", choices=("auto", "openmpi", "mpich"), default="auto")
    parser.add_argument("--python", dest="python_executable", help="Python executable available on every MPI host")
    parser.add_argument("--keep-local-l2", action="store_true", help="Keep L2 workers inside compact L4 executor nodes")
    ns = parser.parse_args(argv)
    return run_supervisor(
        ns.topology,
        ns.controller,
        mpirun_path=ns.mpirun,
        launcher_family=ns.launcher_family,
        python_executable=ns.python_executable,
        expand_l2=not ns.keep_local_l2,
    )


def _run_external_controller(fd: int, topology_path: str, session_id: int, python_executable: str) -> int:
    with socket.socket(fileno=fd) as control:
        try:
            return run_supervisor(
                topology_path,
                "",
                python_executable=python_executable or None,
                external_controller=(control, session_id),
            )
        except Exception as exc:  # noqa: BLE001 -- forward the supervisor error over the private socket
            with contextlib.suppress(OSError):
                control.settimeout(0.25)
                _gate_send(control, {"state": "failed", "error": str(exc)[:4096]})
            print(f"MPI Worker supervisor: {exc}", file=sys.stderr, flush=True)
            return 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--external-controller"]:
        raise SystemExit(_run_external_controller(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]))
    raise SystemExit(main())
