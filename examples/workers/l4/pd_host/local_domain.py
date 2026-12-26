# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Transfer between ordinary Device CommDomain windows using local L3 subworkers."""

import json
import tempfile
from pathlib import Path

from simpler.buffer_export import _ExternalExportsActive
from simpler.task_interface import CallConfig, ChipCallable, CommBufferSpec
from simpler.worker import Worker

from .main import _RUNTIME, _TILE, _WINDOW, _close_window, _submit_chip_add, _tile, _TransferInitializationError
from .subworker import command_args, transfer_task, window_record


def run_local_domain(config):
    if len(config["prefill"]) != 1 or len(config["decode"]) != 1:
        raise ValueError("the local L3 example uses one Prefill and one Decode device")
    source, target = nodes = config["prefill"] + config["decode"]
    if source["host"] != target["host"] or source["device"] == target["device"]:
        raise ValueError("choose two different devices on the same A3 host")

    artifact = Path(config["artifact"])
    worker = Worker(
        level=3,
        platform="a2a3",
        runtime=_RUNTIME,
        device_ids=[node["device"] for node in nodes],
        l2_transport="mailbox",
        num_sub_workers=2,
    )
    try:
        _run_local_domain(worker, artifact, nodes)
    except BaseException as error:
        try:
            worker.close()
        except _ExternalExportsActive:
            # The failed operation still owns the memory. Preserve its original error.
            pass
        except BaseException as close_error:
            raise error from close_error
        raise
    worker.close()
    return 0


def _run_local_domain(worker, artifact, nodes):
    target = nodes[1]
    chip = worker.register(ChipCallable.from_bytes(artifact.read_bytes()))
    # The two device children occupy the first IDs in the L3 namespace.
    subworkers = [len(nodes) + rank for rank in range(len(nodes))]
    transfer = worker.register(transfer_task, workers=subworkers)
    worker.init()
    cfg = CallConfig()
    cfg.aicpu_thread_num = 2
    handles = []

    def allocate(orch, _args, _cfg):
        handles.append(
            orch.allocate_domain(
                name="local-pd",
                members=(0, 1),
                window_size=_WINDOW,
                retain_after_run=True,
                buffers=(CommBufferSpec("storage", "float32", _WINDOW // 4, _WINDOW),),
            )
        )

    worker.run(allocate)
    (domain,) = handles
    leases = []
    attempted = set()
    connecting = False
    write_unconfirmed = False

    def send(local_rank, operation, **fields):
        nonlocal write_unconfirmed
        args = command_args(operation, **fields)
        if operation == "put":
            write_unconfirmed = True
        worker.run(lambda orch, _args, _cfg: orch.submit_sub(transfer, args, worker=subworkers[local_rank]))
        if operation == "put":
            write_unconfirmed = False

    def endpoint(node):
        return {key: node[key] for key in ("ip", "physical_device")}

    with tempfile.TemporaryDirectory(prefix="pd-l3-") as directory:
        receipt = Path(directory) / "control.json"

        def control(local_rank, operation, **fields):
            send(local_rank, operation, init_receipt=str(receipt), **fields)
            error = json.loads(receipt.read_text(encoding="utf-8"))
            if error is not None:
                raise _TransferInitializationError(f"subworker {subworkers[local_rank]} could not {operation}: {error}")

        try:
            for rank in range(len(nodes)):
                leases.append(worker.export_comm_domain_window(domain, rank))
            for rank, (node, lease) in enumerate(zip(nodes, leases)):
                attempted.add(rank)
                control(rank, "prepare", endpoint=endpoint(node), window=window_record(lease))
            control(1, "listen", host=target["host"], port=target["port"])
            connecting = True
            control(0, "connect", rank=1, endpoint=endpoint(target), host=target["host"], port=target["port"])
            _run_requests(worker, cfg, chip, domain, send)
        except BaseException as error:
            if not write_unconfirmed:
                try:
                    _retire_windows(worker, domain, leases, attempted, control, connecting=connecting)
                except BaseException as cleanup_error:
                    raise error from cleanup_error
            raise
        _retire_windows(worker, domain, leases, attempted, control)


def _retire_windows(worker, domain, leases, attempted, control, *, connecting=True):
    first_error = None
    for rank, lease in enumerate(leases):
        try:
            if rank in attempted:
                _close_window(control, rank)
        except Exception as error:
            if rank == 0 and connecting:
                raise
            first_error = first_error or error
            continue
        try:
            worker.release_comm_domain_window(lease)
        except Exception as error:
            first_error = first_error or error
    if first_error is not None:
        raise first_error
    domain.release()


def _run_requests(worker, cfg, chip, domain, send):
    def copy(orch, rank, slot, value):
        orch.copy_to_domain(domain, rank, _tile(value), buffer="storage", offset=slot * _TILE)

    def add(orch, rank, slots):
        _submit_chip_add(orch, cfg, chip, domain.member(rank).buffers["storage"], slots, worker=rank)

    for request in range(1, 3):

        def prefill(orch, _args, _cfg):
            for slot, value in enumerate((request, request + 5, 2)):
                copy(orch, 0, slot, value)
            for slot in (5, 6, 7, 8):
                copy(orch, 1, slot, None)
            add(orch, 0, (0, 2, 3))
            add(orch, 0, (1, 2, 4))

        def verify(orch, _args, _cfg):
            for slot, expected in ((5, None), (6, request + 2), (7, request + 7), (8, None), (9, 2 * request + 9)):
                actual = orch.copy_from_domain(domain, 1, _TILE, buffer="storage", offset=slot * _TILE)
                if actual != _tile(expected):
                    raise AssertionError(f"incorrect L3 PD bytes in tile {slot}")

        worker.run(prefill, config=cfg)
        send(
            0,
            "put",
            rank=1,
            segments=[[3 * _TILE, 6 * _TILE, _TILE], [4 * _TILE, 7 * _TILE, _TILE]],
            trace=[request, 0],
        )
        worker.run(lambda orch, _args, _cfg: add(orch, 1, (6, 7, 9)), config=cfg)
        worker.run(verify)
        print(f"L3_PD_REQUEST_OK request={request} segments=2 bytes={2 * _TILE}", flush=True)
