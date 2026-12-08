# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving-side vector workload policy, separate from the L4 command dispatcher."""

import itertools
import json
import socket
from time import monotonic, sleep

from .main import _DECODE_KV, _INCREMENT, _INPUT, _OUTPUT, _PREFILL_KV, _TILE, _client_timeout, _rank_placements


class TaskFailed(RuntimeError):
    def __init__(self, reply):
        super().__init__(f"task {reply['request_id']}/{reply['task_id']} failed: {reply.get('error')}")
        self.uncertain = reply.get("uncertain", True)


class ServingClient:
    def __init__(self, config, stream):
        self.config, self.stream = config, stream
        self.records = {}

    def submit(self, request_id, task_id, task_type, target_instance, parameters):
        command = {
            "request_id": request_id,
            "task_id": task_id,
            "task_type": task_type,
            "target_instance": target_instance,
            "parameters": parameters,
        }
        key = request_id, task_id
        if key in self.records:
            raise ValueError("the client must use a unique task identity")
        ranks = {entry["source_rank"] for entry in parameters["ranks"]} if task_type == "transfer" else set()
        self.records[key] = {
            "command": command,
            "accepted": False,
            "ranks": set(),
            "expected": ranks,
            "rank_error": False,
            "terminal": None,
        }
        self.stream.write(json.dumps(command).encode() + b"\n")
        self.stream.flush()
        return key

    def _read(self):
        line = self.stream.readline()
        if not line:
            raise RuntimeError("Serving lost the L4 task connection")
        reply = json.loads(line)
        key = reply.get("request_id"), reply.get("task_id")
        record = self.records.get(key)
        if record is None or any(
            reply.get(name) != record["command"][name]
            for name in ("request_id", "task_id", "task_type", "target_instance")
        ):
            raise RuntimeError("task receipt identity does not match an original command")
        status = reply.get("status")
        if status == "accepted":
            if record["accepted"]:
                raise RuntimeError("duplicate task acceptance")
            record["accepted"] = True
        elif status in ("completed", "failed"):
            if record["terminal"] is not None or (status == "completed" and not record["accepted"]):
                raise RuntimeError("invalid task terminal receipt")
            if status == "completed" and record["ranks"] != record["expected"]:
                raise RuntimeError("task completion is missing required rank receipts")
            if status == "completed" and (
                reply.get("uncertain") is not False or reply.get("error") is not None or record["rank_error"]
            ):
                raise RuntimeError("task completion conflicts with a failed or uncertain result")
            record["terminal"] = reply
        elif status in ("rank-complete", "rank-failed", "rank-uncertain", "rank-not-submitted"):
            rank = reply.get("rank")
            if rank not in record["expected"] or rank in record["ranks"]:
                raise RuntimeError("invalid or duplicate transfer rank receipt")
            record["ranks"].add(rank)
            record["rank_error"] |= (
                status != "rank-complete" or reply.get("uncertain") is not False or reply.get("error") is not None
            )
            print(f"PD_RANK_RECEIPT request={key[0]} task={key[1]} rank={rank} status={status}", flush=True)
        else:
            raise RuntimeError("unknown task receipt status")
        return reply

    def accepted(self, key):
        record = self.records[key]
        while not record["accepted"]:
            if record["terminal"] is not None:
                raise TaskFailed(record["terminal"])
            self._read()

    def wait(self, key):
        record = self.records[key]
        while record["terminal"] is None:
            self._read()
        reply = record["terminal"]
        if reply["status"] == "failed":
            raise TaskFailed(reply)
        return reply

    def request(self, request_id, source, destination, *, seed):
        width = self.config.get("ranks_per_instance", 1)
        issued = []

        def send(task_id, task_type, target, parameters):
            key = self.submit(request_id, task_id, task_type, target, parameters)
            issued.append(key)
            self.accepted(key)
            return key

        def compute(task_id, target, operation, values):
            field = "slots" if operation == "add" else "tiles"
            return send(
                task_id,
                "compute",
                target,
                {"operation": operation, "ranks": [{"rank": rank, field: values(rank)} for rank in range(width)]},
            )

        def transfer(chunk):
            return send(
                f"transfer-{chunk}",
                "transfer",
                source,
                {
                    "destination_instance": destination,
                    "ranks": [
                        {
                            "source_rank": rank,
                            "destination_rank": rank,
                            "segments": [[_PREFILL_KV[chunk] * _TILE, _DECODE_KV[chunk] * _TILE, _TILE]],
                        }
                        for rank in range(width)
                    ],
                },
            )

        try:
            source_ready = compute(
                "p-init",
                source,
                "fill",
                lambda rank: [[_INPUT[0], seed + 100 * rank], [_INPUT[1], seed + 100 * rank + 5], [_INCREMENT, 2]],
            )
            pages_authorized = compute(
                "d-init",
                destination,
                "fill",
                lambda _: [[_INCREMENT, 3], *[[slot, None] for slot in (5, *_DECODE_KV, 8, *_OUTPUT)]],
            )
            self.wait(source_ready)
            self.wait(pages_authorized)
            self.wait(compute("prefill-0", source, "add", lambda _: [_INPUT[0], _INCREMENT, _PREFILL_KV[0]]))
            first = transfer(0)
            # This P calculation uses another chunk and does not wait for the first transfer.
            self.wait(compute("prefill-1", source, "add", lambda _: [_INPUT[1], _INCREMENT, _PREFILL_KV[1]]))
            print(f"PD_NEXT_PREFILL_COMPLETED request={request_id}", flush=True)
            if self.records[first]["terminal"] is not None and self.records[first]["terminal"]["status"] == "failed":
                raise TaskFailed(self.records[first]["terminal"])
            second = transfer(1)
            self.wait(first)
            self.wait(second)
            # Serving commits its required writes and assembles the Decode batch here.
            self.wait(
                compute(
                    "kv-check",
                    destination,
                    "check",
                    lambda rank: [[_DECODE_KV[index], seed + 100 * rank + 5 * index + 2] for index in range(2)],
                )
            )
            self.wait(compute("decode-1", destination, "add", lambda _: [*_DECODE_KV, _OUTPUT[0]]))
            self.wait(
                compute("decode-check", destination, "check", lambda rank: [[_OUTPUT[0], 2 * (seed + 100 * rank) + 9]])
            )
            self.wait(compute("decode-2", destination, "add", lambda _: [_OUTPUT[0], _INCREMENT, _OUTPUT[1]]))
            self.wait(
                compute(
                    "result-check",
                    destination,
                    "check",
                    lambda rank: [[_OUTPUT[1], 2 * (seed + 100 * rank) + 12], [5, None], [8, None]],
                )
            )
            print(f"PD_CLIENT_OK request={request_id} prefill={source} decode={destination} ranks={width}", flush=True)
        except TaskFailed as error:
            uncertain = error.uncertain
            for key in issued:
                try:
                    self.wait(key)
                except TaskFailed as pending_error:
                    uncertain |= pending_error.uncertain
            error.uncertain = uncertain
            raise
        finally:
            for key in issued:
                self.records.pop(key, None)


def run_client(config):
    _rank_placements(config)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(_client_timeout(config))
        deadline = monotonic() + 60
        while True:
            try:
                connection.connect(config["request_socket"])
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if monotonic() >= deadline:
                    raise
                sleep(0.1)
        width = config.get("ranks_per_instance", 1)
        prefill, decode = len(config["prefill"]) // width, len(config["decode"]) // width
        pairs = tuple(itertools.product(range(prefill), range(prefill, prefill + decode)))
        failures = 0
        with connection.makefile("rwb") as stream:
            client = ServingClient(config, stream)
            for request, (source, destination) in enumerate(pairs * 2, 1):
                try:
                    client.request(request, source, destination, seed=7 * request)
                except TaskFailed as error:
                    failures += 1
                    print(f"PD_REQUEST_FAILED request={request} uncertain={error.uncertain} error={error}", flush=True)
                    if error.uncertain:
                        break
    return int(failures != 0)
