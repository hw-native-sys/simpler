# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch and supervise a tree of MPI Worker ranks."""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import secrets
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
from .mpi_direct_topology import MpiDirectTopology

_EXPORTED_ENV_VARS = (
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


class _StartupGateRankFailure(RuntimeError):
    pass


def _host_slots(topology: MpiDirectTopology) -> tuple[tuple[str, int], ...]:
    return tuple((host, sum(1 for _ in ranks)) for host, ranks in groupby(topology.hosts))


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
def _launcher_hostfile(topology: MpiDirectTopology, launcher_family: str):
    if launcher_family != "mpich":
        yield None
        return
    with tempfile.NamedTemporaryFile(mode="w", prefix="simpler-mpi-hosts-", suffix=".txt", encoding="utf-8") as stream:
        for host, slots in _host_slots(topology):
            stream.write(f"{host}:{slots}\n")
        stream.flush()
        yield stream.name


def _family_launcher_args(topology: MpiDirectTopology, launcher_family: str, hostfile_path: str | None) -> list[str]:
    if launcher_family == "mpich":
        if not hostfile_path:
            raise ValueError("MPICH/Hydra launch requires a local hostfile")
        args = ["-f", hostfile_path]
        for name in _EXPORTED_ENV_VARS:
            if name == MPI_DIRECT_STARTUP_TOKEN_ENV or name in os.environ:
                if name == MPI_DIRECT_STARTUP_TOKEN_ENV:
                    args.extend(("-genvlist", name))
                else:
                    args.extend(("-genv", name, os.environ[name]))
        return args
    if launcher_family == "openmpi":
        host_spec = ",".join(f"{host}:{slots}" for host, slots in _host_slots(topology))
        args = ["--host", host_spec, "--map-by", "slot", "--bind-to", "none"]
        if os.geteuid() == 0:
            args.append("--allow-run-as-root")
        for name in _EXPORTED_ENV_VARS:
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
) -> list[str]:
    program = [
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
    groups = _host_slots(topology)
    if len({host for host, _ in groups}) != len(groups):
        # Appended host SUB ranks can revisit an earlier physical host. Place
        # each consecutive rank range explicitly so OPEN MPI / Hydra preserve
        # the assigned parent and route irrespective of hostfile slot packing.
        family_args = _family_launcher_args(topology, launcher_family, hostfile_path)
        family_args = family_args[2:]
        command = [mpirun_path, *topology.launcher_args]
        for index, (host, slots) in enumerate(groups):
            if index:
                command.append(":")
            command.extend(
                [*family_args, "-host" if launcher_family == "mpich" else "--host", host, "-np", str(slots), *program]
            )
        return command
    return [
        mpirun_path,
        *_family_launcher_args(topology, launcher_family, hostfile_path),
        *topology.launcher_args,
        "-np",
        str(topology.world_size),
        *program,
    ]


def _drain_failed_startup(
    topology: MpiDirectTopology,
    token: str,
    listener: socket.socket,
    proc: subprocess.Popen[Any],
    peers: dict[int, socket.socket],
    failure: Exception,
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
    while len(peers) < topology.world_size:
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
            if message.get("token") == token and type(rank) is int and 0 <= rank < topology.world_size:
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


def _startup_gate(  # noqa: PLR0912 -- one owner validates bootstrap, readiness and rank failure messages
    topology: MpiDirectTopology,
    token: str,
    listener: socket.socket,
    proc: subprocess.Popen[Any],
    startup_payloads: Mapping[int, bytes] | None = None,
) -> None:
    deadline = time.monotonic() + topology.startup_timeout_s
    peers: dict[int, socket.socket] = {}
    bootstrapped: set[int] = set()
    failure = None
    try:
        while len(peers) < topology.world_size:
            if proc.poll() is not None:
                raise RuntimeError(f"MPI job exited before startup gate completed (status {proc.returncode})")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                missing = sorted(set(range(topology.world_size)).difference(peers))
                failure = TimeoutError(
                    f"MPI startup gate timed out waiting for all ranks: "
                    f"ready={sorted(peers)}, missing={missing}, bootstrapped={sorted(bootstrapped)}"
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
                if rank < 0 or rank >= topology.world_size or rank in peers:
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
                peers[rank] = peer
            except _StartupGateRankFailure:
                with contextlib.suppress(OSError):
                    peer.close()
                raise
            except (OSError, ValueError):
                with contextlib.suppress(OSError):
                    peer.close()
                continue
        if failure is not None:
            _drain_failed_startup(topology, token, listener, proc, peers, failure)
            raise failure
        for rank in sorted(peers):
            _gate_send(peers[rank], {"token": token, "state": "go_mpi"})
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


@contextlib.contextmanager
def _job_termination_handlers():
    previous = {}

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(signum) is not None:
                previous[signum] = signal.signal(signum, terminate)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def run_supervisor(
    topology_path: str | MpiDirectTopology,
    controller: str,
    *,
    mpirun_path: str = "mpirun",
    launcher_family: str = "auto",
    python_executable: str | None = None,
    cleanup_reports: dict[int, MpiDirectCleanupReport] | None = None,
    startup_by_rank: Mapping[int, dict] | None = None,
    controller_entry: str = "context",
    app_args: tuple[str, ...] = (),
) -> int:
    """Own a static MPI job and optionally bootstrap each rank before MPI init.

    Records may contain startup_artifacts (path-free byte descriptions),
    inner_l3_worker and remote_task_dispatcher registry entries, a startup_hook
    manifest, and controller parameters. Each encoded record is limited to
    256 MiB and travels over the authenticated startup socket, never argv.
    """
    if controller_entry not in ("context", "app"):
        raise ValueError("controller_entry must be app or context")
    if app_args and controller_entry != "app":
        raise ValueError("application arguments require an app entry")
    topology = topology_path if isinstance(topology_path, MpiDirectTopology) else MpiDirectTopology.load(topology_path)
    startup_payloads = None
    if startup_by_rank is not None:
        if any(type(rank) is not int or not 0 <= rank < topology.world_size for rank in startup_by_rank):
            raise ValueError("startup_by_rank contains a rank outside the static topology")
        startup_payloads = {rank: encode_startup(record) for rank, record in startup_by_rank.items()}
    if launcher_family == "auto":
        launcher_family = _detect_launcher_family(mpirun_path)
    mpi4py_family, mpi4py_vendor = _detect_mpi4py_family(python_executable)
    if mpi4py_family != launcher_family:
        raise RuntimeError(
            f"MPI launcher family is {launcher_family}, but mpi4py is linked to "
            f"{mpi4py_vendor} ({mpi4py_family}); use a matching launcher or rebuild "
            "mpi4py with the launcher's MPI compiler"
        )
    session_id = secrets.randbits(64) or 1
    gate_token = secrets.token_urlsafe(32)
    job_id = secrets.token_hex(16)
    ledger = MpiDirectCleanupLedger(topology, job_id, session_id)
    try:
        with _job_termination_handlers(), _CleanupReceiver(topology.controller_host, gate_token, ledger) as receiver:
            manifest = topology.runtime_manifest(session_id)
            manifest["controller_entry"] = controller_entry
            manifest["app_args"] = app_args
            manifest["bootstrap"] = startup_payloads is not None
            # Preserve a log directory the submitting process has already bound
            # only for ranks whose declared host is this launcher.
            native = sys.modules.get("_task_interface")
            bound = native._host_log_directory() if native is not None else ""
            if bound:
                local_hosts = {"localhost", "127.0.0.1", "::1", socket.gethostname(), socket.getfqdn()}
                deployed = {topology.deployment_host(rank) for rank in range(topology.world_size)}
                manifest["host_log_directories"] = {
                    host: str(Path(bound).absolute()) for host in deployed & local_hosts
                }
            manifest["cleanup_report"] = {"job_id": job_id, "port": receiver.port}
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
                with _launcher_hostfile(topology, launcher_family) as hostfile_path:
                    command = _build_command(
                        topology,
                        mpirun_path=mpirun_path,
                        controller=controller,
                        launcher_family=launcher_family,
                        hostfile_path=hostfile_path,
                        manifest_json=manifest_json,
                        python_executable=python_executable,
                        startup_port=gate_port,
                    )
                    proc = subprocess.Popen(
                        command, start_new_session=True, env={**os.environ, MPI_DIRECT_STARTUP_TOKEN_ENV: gate_token}
                    )
                    _startup_gate(topology, gate_token, listener, proc, startup_payloads)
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


def run_local_l2_script(
    path: str, *, default_platform: str = "a2a3", default_runtime: str = "tensormap_and_ringbuffer"
) -> int:
    """Launch a script with the standard --platform, --runtime and --device arguments."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-p", "--platform", default=default_platform)
    parser.add_argument("--runtime", default=default_runtime)
    parser.add_argument("-d", "--device", type=int, default=0)
    placement, _ = parser.parse_known_args()
    topology = MpiDirectTopology.local(placement.platform, placement.runtime, device_id=placement.device)
    return run_supervisor(topology, str(Path(path).resolve()), controller_entry="app", app_args=tuple(sys.argv[1:]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument("--topology", help="Deployment topology JSON")
    placement.add_argument("--local-device", type=int, help="Run a standalone L2 application on this device")
    placement.add_argument(
        "--local-devices", nargs="*", type=int, help="Run a local L3 with an L2 rank for each listed device"
    )
    parser.add_argument("--platform", help="Runtime platform for local placement")
    parser.add_argument("--runtime", help="Chip runtime for local placement")
    parser.add_argument("--collect-across-runs", action="store_true", help="Retain diagnostics across local chip runs")
    parser.add_argument("--enable-sdma", action="store_true", help="Enable the chip SDMA workspace")
    parser.add_argument("--launch-depth", type=int, help="L3 concurrent launch request")
    parser.add_argument("--pipeline-depth", type=int, help="L3 chip pipeline capacity request")
    parser.add_argument("--sub-workers", type=int, help="Number of host subworkers at a local L3 root")
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--app", help="Ordinary file or module:callable entry on the root rank")
    entry.add_argument("--controller", help="Python file with main(context), or module:callable")
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--launcher-family", choices=("auto", "openmpi", "mpich"), default="auto")
    parser.add_argument("--python", dest="python_executable", help="Python executable available on every MPI host")
    args = list(sys.argv[1:] if argv is None else argv)
    separator = args.index("--") if "--" in args else len(args)
    ns = parser.parse_args(args[:separator])
    app_args = tuple(args[separator + 1 :])
    if app_args and not ns.app:
        parser.error("arguments after -- require --app")
    topology = ns.topology
    l3_policy = {key: getattr(ns, key) for key in ("launch_depth", "pipeline_depth") if getattr(ns, key) is not None}
    if topology:
        if (
            ns.platform
            or ns.runtime
            or ns.sub_workers is not None
            or ns.collect_across_runs
            or ns.enable_sdma
            or l3_policy
        ):
            parser.error("set the platform and runtime in the topology file")
    else:
        if not ns.platform:
            parser.error("local placement requires --platform")
        if (ns.sub_workers is not None or l3_policy) and ns.local_device is not None:
            parser.error("sub-workers and admission settings require a local L3 root")
        topology = MpiDirectTopology.local(
            ns.platform,
            ns.runtime or "tensormap_and_ringbuffer",
            device_id=ns.local_device,
            device_ids=ns.local_devices,
            num_sub_workers=ns.sub_workers or 0,
            collect_across_runs=ns.collect_across_runs,
            enable_sdma=ns.enable_sdma,
            **l3_policy,
        )
    return run_supervisor(
        topology,
        ns.app or ns.controller,
        controller_entry="app" if ns.app else "context",
        app_args=app_args,
        mpirun_path=ns.mpirun,
        launcher_family=ns.launcher_family,
        python_executable=ns.python_executable,
    )


if __name__ == "__main__":
    raise SystemExit(main())
