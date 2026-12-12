# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Map independent Serving commands onto L3 instances and paired rank workers."""

from .commands import Submission
from .main import _close_window, _Run
from .subworker import command_args


class RankRun(_Run):
    def __init__(self, *args):
        super().__init__(*args)
        self.pending = []

    @property
    def lane_keys(self):
        owners = sorted({self.owner(rank)[0] for rank in range(len(self.nodes))})
        return tuple(("compute", owner) for owner in owners) + tuple(
            ("transfer", rank) for rank in range(len(self.config["prefill"]))
        )

    def instance_ranks(self, instance):
        ranks = {self.owner(rank)[1]: rank for rank in range(len(self.nodes)) if self.owner(rank)[0] == instance}
        if not ranks:
            raise ValueError("target_instance does not name an available L3")
        return ranks

    def prepare_command(self, command):
        instance = command["target_instance"]
        ranks = self.instance_ranks(instance)
        if command["task_type"] == "compute":
            result = self.init_receipt()
            fields = {
                "parameters": command["parameters"],
                "digest": self.chip.digest.hex(),
                "result_receipt": str(result),
            }
            if not self.existing:
                ref = self.domain.ref
                fields["domain"] = [int.from_bytes(ref.owner_instance_id, "little"), ref.domain_id, ref.generation]
                fields["domain_ranks"] = {str(local): rank for local, rank in ranks.items()}
            args = command_args("execute", **fields)
            return [
                Submission(
                    ("compute", instance), tuple(ranks.values()), result, lambda: self.submit_compute(instance, args)
                )
            ]
        return self.prepare_writes(command, ranks)

    def prepare_writes(self, command, sources):
        parameters = command["parameters"]
        if set(parameters) != {"destination_instance", "ranks"}:
            raise ValueError("transfer parameters require destination_instance and ranks")
        destination = parameters["destination_instance"]
        if type(destination) is not int:
            raise ValueError("destination_instance must be an integer")
        destinations = self.instance_ranks(destination)
        boundary = len(self.config["prefill"])
        if any(rank >= boundary for rank in sources.values()) or any(rank < boundary for rank in destinations.values()):
            raise ValueError("a transfer must route a P instance to a D instance")
        if (min(sources.values()), min(destinations.values())) not in self.routes:
            raise ValueError("the requested instance pair has no prepared transfer route")
        entries = parameters["ranks"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("transfer ranks must be a nonempty list")
        selected = set()
        prepared = []
        # Complete the routing/shape preflight before submitting any rank.
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"source_rank", "destination_rank", "segments"}:
                raise ValueError("each transfer rank requires source_rank, destination_rank and segments")
            source, target = entry["source_rank"], entry["destination_rank"]
            if (
                type(source) is not int
                or type(target) is not int
                or source not in sources
                or target not in destinations
            ):
                raise ValueError("transfer local rank is not available")
            if source != target or source in selected:
                raise ValueError("use each source rank once and pair the same local rank on both instances")
            selected.add(source)
            segments = entry["segments"]
            if (
                not isinstance(segments, list)
                or not segments
                or any(
                    not isinstance(segment, list)
                    or len(segment) != 3
                    or any(type(value) is not int for value in segment)
                    or segment[0] < 0
                    or segment[1] < 0
                    or segment[2] <= 0
                    for segment in segments
                )
            ):
                raise ValueError("segments must contain nonnegative source/destination offsets and a positive size")
            prepared.append((source, sources[source], destinations[target], segments))
        plans = []
        for local, source, target, segments in prepared:
            result = self.init_receipt()
            args, worker = self.prepare_transfer(
                source,
                "put",
                rank=target,
                segments=segments,
                trace=[command["request_id"], command["task_id"]],
                result_receipt=str(result),
            )
            plans.append(
                Submission(
                    ("transfer", source),
                    (source, target),
                    result,
                    lambda args=args, worker=worker: self.submit_prepared_transfer(args, worker),
                    rank=local,
                )
            )
        return plans

    def retire_transfers(self, ranks):
        unsafe = {
            rank
            for record in tuple(self.pending)
            if record.state not in ("completed", "rejected")
            for rank in record.endpoints
        }
        participants = self.kv_owners if self.existing else range(len(self.exports))
        safe = set(participants).difference(ranks).difference(unsafe)
        first_error = None
        for rank in ranks:
            if rank in unsafe:
                continue
            try:
                _close_window(self.initialize_transfer, rank)
            except Exception as error:
                first_error = first_error or error
            else:
                safe.add(rank)
        try:
            self.release_windows(safe)
        except Exception as error:
            first_error = first_error or error
        if first_error is not None:
            raise first_error
