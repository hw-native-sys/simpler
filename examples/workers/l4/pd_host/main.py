#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Prefill, Host RDMA, and Decode inside one A3 Direct MPI L4 run."""

import argparse
import ctypes
import itertools
import json
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReplyPending
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology, expand_l4_mpi_topology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainRef,
    DataType,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
)
from simpler.worker import RemoteCallable

from examples.workers.l4.vector_add_mpi_direct_l3 import main as vector

from .subworker import buffer_export_from_record, command_args, window_record

_MODULE = "examples.workers.l4.pd_host"
_RUNTIME = "tensormap_and_ringbuffer"
_SESSION_TIMEOUT_S = 40
_TILE = vector.NBYTES
_WINDOW = 11 * _TILE
_GUARD = bytes([0xCA]) * _TILE
_INPUT = (0, 1)
_INCREMENT = 2
_PREFILL_KV = (3, 4)
_DECODE_KV = (6, 7)
_OUTPUT = (9, 10)
_DIRECTIONS = (TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)
_TASK_TIMEOUT_S = 35


def _client_timeout(config):
    # Initial tile setup and Decode validation perform several bounded tasks per rank.
    return (8 * config.get("ranks_per_instance", 1) + 2) * _TASK_TIMEOUT_S + 5


def _retire_lease(retire, *args, deadline=None):
    reply_timeouts = 0
    credit_deadline = None
    while True:
        try:
            retire(*args)
        except _DeviceLeaseControlNotSent:
            if credit_deadline is None:
                credit_deadline = monotonic() + 1.0
                if deadline is not None:
                    credit_deadline = min(credit_deadline, deadline)
            remaining = credit_deadline - monotonic()
            if remaining <= 0:
                raise
            sleep(min(remaining, 0.025))
        except _DeviceLeaseReplyPending:
            reply_timeouts += 1
            expired = reply_timeouts == 3 if deadline is None else monotonic() >= deadline
            if expired:
                raise
            credit_deadline = None
        else:
            return


def compute(orch, args, cfg):
    from .subworker import read_command  # noqa: PLC0415

    command = read_command(args)
    owner, domain_id, generation = command["domain"]
    domain = orch.get_domain(CommDomainRef(owner.to_bytes(8, "little"), domain_id, generation))
    ranks = command["domain_ranks"]

    def storage(local):
        return domain.member(ranks[str(local)]).buffers["storage"]

    def copy(local, slot, value, *, writing):
        rank = ranks[str(local)]
        if writing:
            orch.copy_to_domain(domain, rank, _tile(value), buffer="storage", offset=slot * _TILE)
            return True
        return orch.copy_from_domain(domain, rank, _TILE, buffer="storage", offset=slot * _TILE) == _tile(value)

    _execute_compute(orch, cfg, command, storage, copy)


def _reference_parameters(parameters):
    if not isinstance(parameters, dict) or set(parameters) != {"operation", "ranks"}:
        raise ValueError("reference compute parameters require operation and ranks")
    operation, entries = parameters["operation"], parameters["ranks"]
    if operation not in ("add", "fill", "check") or not isinstance(entries, list) or not entries:
        raise ValueError("reference compute requires add, fill or check and a nonempty rank list")
    seen = set()
    for entry in entries:
        field = "slots" if operation == "add" else "tiles"
        if not isinstance(entry, dict) or set(entry) != {"rank", field}:
            raise ValueError("reference compute rank has invalid fields")
        rank, values = entry["rank"], entry[field]
        if type(rank) is not int or rank < 0 or rank in seen:
            raise ValueError("reference compute local rank must be unique and nonnegative")
        seen.add(rank)
        if not isinstance(values, list) or not values or (operation == "add" and len(values) != 3):
            raise ValueError("invalid reference compute arguments")
        slots = (
            values if operation == "add" else [item[0] for item in values if isinstance(item, list) and len(item) == 2]
        )
        if len(slots) != len(values) or any(
            type(slot) is not int or not 0 <= slot < _WINDOW // _TILE for slot in slots
        ):
            raise ValueError("reference compute tile is outside the KV storage")
        if operation != "add" and any(value is not None and type(value) not in (int, float) for _, value in values):
            raise ValueError("reference tile values must be numeric or null for guard bytes")
    return operation, entries


def _execute_compute(orch, cfg, command, storage, copy):
    error, uncertain, started = None, False, False
    try:
        operation, entries = _reference_parameters(command["parameters"])
        buffers = {entry["rank"]: storage(entry["rank"]) for entry in entries}
        started = True
        if operation == "add":
            handle = get_inner_handle(command["digest"])
            receipts = []
            try:
                for entry in entries:
                    rank = entry["rank"]
                    receipts.append(_submit_chip_add(orch, cfg, handle, buffers[rank], entry["slots"], worker=rank))
            finally:
                first_error = None
                for receipt in receipts:
                    try:
                        _wait(receipt)
                    except BaseException as wait_error:
                        first_error = first_error or wait_error
                if first_error is not None:
                    raise first_error
        else:
            for entry in entries:
                for slot, value in entry["tiles"]:
                    if not copy(entry["rank"], slot, value, writing=operation == "fill"):
                        raise AssertionError(f"incorrect device data at local rank {entry['rank']}, tile {slot}")
    except Exception as exc:
        error = str(exc) or type(exc).__name__
        uncertain = started and not isinstance(exc, AssertionError)
    Path(command["result_receipt"]).write_text(json.dumps({"error": error, "uncertain": uncertain}), encoding="utf-8")


def _add(orch, cfg, handle, storage, slots, *, worker=0):
    _wait(_submit_chip_add(orch, cfg, handle, storage, slots, worker=worker))


def _submit_chip_add(orch, cfg, handle, storage, slots, *, worker):
    if len(slots) != len(_DIRECTIONS):
        raise ValueError("vector add expects two input slots and one output slot")
    chip_args = TaskArgs()
    for slot, direction in zip(slots, _DIRECTIONS):
        view = storage.tensor((vector.ELEMENTS,), DataType.FLOAT32, byte_offset=slot * _TILE)
        chip_args.add_tensor(view, direction)
    done = TaskCompletion()
    orch.submit_next_level(handle, chip_args, cfg, worker=worker, completion=done)
    return done


def _tile(value):
    return _GUARD if value is None else bytes(vector._array(value))


def _descriptor_path(config, rank):
    return Path(config["existing_kv_descriptors"]) / f"rank-{rank}.json"


def _rank_placements(config):
    width = config.get("ranks_per_instance", 1)
    if type(width) is not int or width <= 0:
        raise ValueError("ranks_per_instance must be a positive integer")
    placements = []
    owner = 0
    for role in ("prefill", "decode"):
        nodes = config[role]
        if len(nodes) % width:
            raise ValueError("each instance must declare ranks_per_instance devices")
        for start in range(0, len(nodes), width):
            if len({node["host"] for node in nodes[start : start + width]}) != 1:
                raise ValueError("each multi-rank instance must stay on one host")
            placements.extend((owner, local) for local in range(width))
            owner += 1
    return tuple(placements)


def _communication_workers(config):
    placements = _rank_placements(config)
    return {placement: len({owner for owner, _ in placements}) + rank for rank, placement in enumerate(placements)}


def _wait(receipt):
    if not receipt.wait(timeout=_TASK_TIMEOUT_S):
        raise TimeoutError("PD task did not return a terminal receipt")


def _terminal_write_result(completion, path):
    try:
        _wait(completion)
    except Exception:
        if not path.exists():
            raise
    return _read_terminal_result(path)


def _read_terminal_result(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (
        set(result) != {"error", "uncertain"}
        or type(result["uncertain"]) is not bool
        or (result["error"] is not None and not isinstance(result["error"], str))
        or (result["error"] is None and result["uncertain"])
    ):
        raise RuntimeError("invalid write terminal result")
    return result


def _close_window(control, rank):
    for attempt in range(3):
        try:
            control(rank, "close")
            return
        except _TransferInitializationError:
            if attempt == 2:
                raise


class _TransferInitializationError(RuntimeError):
    """The transfer command failed before any write was submitted."""


class _RequestProtocolError(RuntimeError):
    """The caller disconnected or sent an invalid request with no active transfers."""


class _Run:
    def __init__(self, worker, config, chip, compute_handle, transfer_handle):
        self.worker = worker
        self.config = config
        self.chip = chip
        self.compute_handle = compute_handle
        self.transfer_handle = transfer_handle
        self.existing = "existing_kv_descriptors" in config
        self.init_sequence = 0
        self.kv_owners = []
        self.pending_kv_retirement = set()
        self.exports = []
        self.kv_records = {}

    def owner(self, rank):
        if self.config.get("ranks_per_instance", 1) == 1:
            return rank, 0
        return _rank_placements(self.config)[rank]

    def __call__(self, orch, _args, cfg):
        self.orch, self.cfg = orch, cfg
        prefill = self.config["prefill"]
        decode = self.config["decode"]
        self.nodes = prefill + decode
        source_ranks = range(len(prefill))
        destination_ranks = range(len(prefill), len(self.nodes))
        width = self.config.get("ranks_per_instance", 1)
        pairs = tuple(itertools.product(source_ranks[::width], destination_ranks[::width]))
        attempted = []
        try:
            windows = self.prepare_windows()
            for rank, window in enumerate(windows):
                endpoint = self.endpoint(rank)
                attempted.append(rank)
                self.initialize_transfer(rank, "prepare", endpoint=endpoint, window=window)
            for rank in destination_ranks:
                node = self.nodes[rank]
                self.initialize_transfer(rank, "listen", host=node["host"], port=node["port"])
            for source, destination in pairs:
                for local in range(width):
                    target = destination + local
                    peer = self.nodes[target]
                    self.initialize_transfer(
                        source + local,
                        "connect",
                        rank=target,
                        endpoint=self.endpoint(target),
                        host=peer["host"],
                        port=peer["port"],
                    )
            self.route_requests(pairs)
        except BaseException as error:
            try:
                self.retire_transfers(attempted)
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        self.retire_transfers(attempted)

    def endpoint(self, rank):
        return {key: self.nodes[rank][key] for key in ("ip", "physical_device")}

    def init_receipt(self):
        self.init_sequence += 1
        return Path(self.config["init_receipts"]) / f"receipt-{self.init_sequence}.json"

    def initialize_transfer(self, worker_id, operation, **fields):
        path = self.init_receipt()
        self.transfer(worker_id, operation, init_receipt=str(path), **fields)
        error = json.loads(path.read_text(encoding="utf-8"))
        if error is not None:
            raise _TransferInitializationError(f"worker {worker_id} could not {operation}: {error}")

    def retire_transfers(self, ranks):
        participants = self.kv_owners if self.existing else range(len(self.exports))
        safe = set(participants).difference(ranks)
        first_error = None
        for rank in ranks:
            try:
                _close_window(self.initialize_transfer, rank)
            except Exception as error:
                if first_error is None:
                    first_error = error
            else:
                safe.add(rank)
        try:
            self.release_windows(safe)
        except Exception as error:
            if first_error is None:
                raise
            raise first_error from error
        if first_error is not None:
            raise first_error

    def route_requests(self, pairs):
        from .commands import CommandDispatcher  # noqa: PLC0415

        self.routes = frozenset(pairs)
        path = Path(self.config["request_socket"])
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.settimeout(60)
            bound = False
            try:
                listener.bind(str(path))
                bound = True
                path.chmod(0o600)
                listener.listen(1)
                connection, _ = listener.accept()
                with connection, connection.makefile("rb") as stream:
                    send_lock = Lock()
                    connection.settimeout(_client_timeout(self.config))

                    def publish(record):
                        try:
                            with send_lock:
                                connection.sendall(json.dumps(record).encode() + b"\n")
                        except OSError as error:
                            with suppress(OSError):
                                connection.shutdown(socket.SHUT_RDWR)
                            raise _RequestProtocolError("the client stopped reading task receipts") from error

                    with CommandDispatcher(self, publish) as dispatcher:
                        for line in self.request_lines(stream):
                            try:
                                dispatcher.submit(json.loads(line))
                            except (TypeError, ValueError) as error:
                                raise _RequestProtocolError("invalid Serving task command") from error
            finally:
                if bound:
                    path.unlink(missing_ok=True)

    @staticmethod
    def request_lines(stream):
        while True:
            try:
                line = stream.readline((1 << 20) + 1)
            except OSError as exc:
                raise _RequestProtocolError("request client stopped sending commands") from exc
            if not line:
                return
            if len(line) > 1 << 20 or not line.endswith(b"\n"):
                raise _RequestProtocolError("task command must be a newline-terminated record of at most 1 MiB")
            yield line

    def prepare_windows(self):
        ranks = range(len(self.nodes))
        if self.existing:
            for rank in ranks:
                path = self.init_receipt()
                self.kv_owners.append(rank)
                self.existing_task(rank, "prepare", receipt=str(path))
                result = json.loads(path.read_text(encoding="utf-8"))
                if result["window"] is not None:
                    self.kv_records[rank] = result["window"]
                if result["error"] is not None:
                    raise _TransferInitializationError(
                        f"worker {rank} could not publish its KV descriptor: {result['error']}"
                    )
            return [self.kv_records[rank] for rank in ranks]
        self.domain = self.orch.allocate_domain(
            name="serving-pd",
            members=tuple(self.owner(rank) for rank in ranks),
            window_size=_WINDOW,
            buffers=(CommBufferSpec("storage", "float32", _WINDOW // 4, _WINDOW),),
            retain_after_run=True,
        )
        for rank in ranks:
            self.exports.append(self.worker.export_comm_domain_window(self.domain, rank))
        return [window_record(exported) for exported in self.exports]

    def release_windows(self, ranks=None):
        if self.existing:
            selected = self.kv_owners if ranks is None else [rank for rank in self.kv_owners if rank in ranks]
            self.pending_kv_retirement.update(selected)
            first_error = None
            for rank in selected:
                try:
                    receipt = self.init_receipt()
                    self.existing_task(rank, "release", receipt=str(receipt))
                    error = json.loads(receipt.read_text(encoding="utf-8"))
                    if error is not None:
                        raise RuntimeError(f"worker {rank} did not retire its KV export: {error}")
                except Exception as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error
        else:
            first_error = None
            for rank, exported in enumerate(self.exports):
                if ranks is None or rank in ranks:
                    try:
                        self.worker.release_comm_domain_window(exported)
                    except Exception as error:
                        if first_error is None:
                            first_error = error
            if first_error is not None:
                raise first_error

    def retry_kv_retirement(self):
        first_error = None
        pending = set(self.pending_kv_retirement)
        deadlines = {}
        while pending:
            for rank in sorted(pending):
                if rank not in deadlines:
                    deadlines[rank] = monotonic() + _SESSION_TIMEOUT_S
                try:
                    record = self.kv_records.get(rank)
                    if record is None:
                        record = json.loads(_descriptor_path(self.config, rank).read_text(encoding="utf-8"))
                        self.kv_records[rank] = record
                    self.worker.retire_remote_device_export(self.owner(rank)[0], buffer_export_from_record(record))
                except (_DeviceLeaseControlNotSent, _DeviceLeaseReplyPending) as error:
                    # Another local rank can own this L3's outstanding control reply.
                    # Give it a turn before retrying a command the shared lane cannot admit.
                    if monotonic() < deadlines[rank]:
                        continue
                    if first_error is None:
                        first_error = error
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    self.pending_kv_retirement.remove(rank)
                    self.kv_owners = [owner for owner in self.kv_owners if owner != rank]
                pending.remove(rank)
            if pending:
                sleep(0.025)
        if first_error is not None:
            raise first_error

    def transfer(self, worker_id, operation, **fields):
        _wait(self.submit_transfer(worker_id, operation, **fields))

    def submit_transfer(self, worker_id, operation, **fields):
        return self.submit_prepared_transfer(*self.prepare_transfer(worker_id, operation, **fields))

    def prepare_transfer(self, worker_id, operation, **fields):
        args = command_args(operation, **fields)
        owner, local_worker_id = self.owner(worker_id)
        return args, _communication_workers(self.config)[owner, local_worker_id]

    def submit_prepared_transfer(self, args, target):
        done = TaskCompletion()
        self.orch.submit_sub(
            self.transfer_handle,
            args,
            worker=target,
            completion=done,
        )
        return done

    def existing_task(self, rank, operation, **fields):
        _wait(
            self.submit_compute(
                self.owner(rank)[0], command_args(operation, local_worker_id=self.owner(rank)[1], **fields)
            )
        )

    def submit_compute(self, instance, args):
        done = TaskCompletion()
        self.orch.submit_next_level(self.compute_handle, args, self.cfg, worker=instance, completion=done)
        return done


def controller(context):
    config = context.startup_parameters
    worker = context.create_worker(num_sub_workers=0)
    placements = _rank_placements(config)
    chip = worker.register(ChipCallable.from_bytes(Path(config["artifact"]).read_bytes()))
    callback = "existing:existing_task" if "existing_kv_descriptors" in config else "main:compute"
    compute_handle = worker.register(
        RemoteCallable(f"{_MODULE}.{callback}"), workers=sorted({owner for owner, _ in placements})
    )
    transfer_handle = worker.register(
        RemoteCallable(f"{_MODULE}.subworker:transfer_task"),
        workers=list(_communication_workers(config).values()),
    )
    worker.init()
    cfg = CallConfig()
    cfg.aicpu_thread_num = 2
    with tempfile.TemporaryDirectory(prefix="pd-init-", dir=Path(config["artifact"]).parent) as directory:
        from .ranks import RankRun  # noqa: PLC0415 -- shares the single-rank protocol

        automatic_client = "request_socket" not in config
        parameters = {**config, "init_receipts": directory}
        run = RankRun(worker, parameters, chip, compute_handle, transfer_handle)
        with ExitStack() as resources:
            client = None
            if automatic_client:
                sockets = resources.enter_context(tempfile.TemporaryDirectory(prefix="pd-socket-"))
                parameters["request_socket"] = str(Path(sockets) / "serving.sock")
                clients = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                client = clients.submit(_request_client, parameters)
            try:
                worker.run(run, config=cfg)
            except BaseException as error:
                try:
                    run.retry_kv_retirement()
                except BaseException as retirement_error:
                    raise error from retirement_error
                raise
            run.retry_kv_retirement()
            if client is not None:
                if client.result(timeout=_client_timeout(parameters)):
                    raise RuntimeError("the example Serving client reported a failed request")


def _topology(config):
    nodes = config["prefill"] + config["decode"]
    placements = _rank_placements(config)
    owners = sorted({owner for owner, _ in placements})
    workers = [
        {
            "rank": owner + 1,
            "worker_id": owner,
            "host": nodes[placements.index((owner, 0))]["host"],
            "device_ids": [node["device"] for node, (parent, _) in zip(nodes, placements) if parent == owner],
            "platform": "a2a3",
            "runtime": _RUNTIME,
            "comm_profile": "a3-fabric-v1",
        }
        for owner in owners
    ]
    workers.extend(
        {
            **workers[owner],
            "rank": len(owners) + index + 1,
            "worker_id": len(owners) + index,
            "role": "subworker",
            "device_ids": [],
            "comm_profile": "sim",
        }
        for index, (owner, local) in enumerate(placements)
    )
    host_order = {host: index for index, host in enumerate(dict.fromkeys(node["host"] for node in nodes))}
    workers.sort(key=lambda worker: host_order[worker["host"]])
    for rank, worker in enumerate(workers, 1):
        worker["rank"] = rank
    return expand_l4_mpi_topology(
        {
            "controller_host": config["prefill"][0]["host"],
            "executor_ranks": workers,
            "launcher_args": config.get("launcher_args", []),
            "startup_timeout_s": 60,
            "session_timeout_s": _SESSION_TIMEOUT_S,
        }
    )[0]


def _request_client(config):
    from .client import run_client  # noqa: PLC0415

    return run_client(config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Compile a test ChipCallable before reserving devices")
    prepare.add_argument("artifact", type=Path)
    run = commands.add_parser("run", help="Run against the configured allocated devices")
    run.add_argument("config", type=Path)
    run.add_argument("--python", required=True)
    run.add_argument("--mpirun", default="mpirun")
    l3 = commands.add_parser("run-l3", help="Use two local A3 chips and ordinary L3 Fabric domain windows")
    l3.add_argument("config", type=Path)
    client = commands.add_parser("client", help="Submit independent Serving commands from a separate process")
    client.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        chip = vector._build_chip_callable("a2a3", _RUNTIME)
        args.artifact.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        return 0
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config.get("prefill") or not config.get("decode"):
        raise ValueError("configure at least one Prefill and one Decode device")
    if args.command == "client":
        return _request_client(config)
    if args.command == "run-l3":
        from .local_domain import run_local_domain  # noqa: PLC0415 -- L3 is a separate execution mode

        return run_local_domain(config)
    topology = _topology(config)
    startup = {0: {"parameters": config}}
    if "existing_kv_descriptors" in config:
        Path(config["existing_kv_descriptors"]).mkdir(mode=0o700)
        for spec in MpiDirectTopology.from_dict(topology).children_of(0):
            if spec.role == "worker":
                startup[spec.rank] = {
                    "startup_hook": {
                        "import_path": f"{_MODULE}.existing:startup",
                        "parameters": {
                            "descriptors": {
                                str(local): str(_descriptor_path(config, rank))
                                for rank, (owner, local) in enumerate(_rank_placements(config))
                                if owner == spec.worker_id
                            }
                        },
                    }
                }
    with tempfile.TemporaryDirectory(prefix="pd-host-") as directory:
        path = Path(directory) / "topology.json"
        path.write_text(json.dumps(topology), encoding="utf-8")
        reports = {}
        status = run_supervisor(
            str(path),
            f"{_MODULE}.main:controller",
            mpirun_path=args.mpirun,
            python_executable=args.python,
            cleanup_reports=reports,
            startup_by_rank=startup,
        )
    if status == 0:
        vector._check_cleanup_reports(MpiDirectTopology.from_dict(topology), reports)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
