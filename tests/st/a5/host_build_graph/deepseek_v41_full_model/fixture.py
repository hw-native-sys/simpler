# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Initialize and submit the frozen synthetic EP2 workload."""

import base64
import hashlib
import json
import math
import struct
import zlib
from random import Random

from simpler.buffer import AddressSpace, TensorTransfer
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType, get_element_size

STAGING_BYTES = 64 * 1024 * 1024
RANKS = 2
FP8_TYPES = {"float8_e4m3fn": DataType.FP8E4M3FN, "float8_e8m0fnu": DataType.FP8E8M0}


def _uniform_bonus_id(seed, position, vocab):
    # The frozen target LM head has zero weights, so its categorical CDF is uniform.
    # Use the Lib sampler's target stream and round the CDF threshold to FP32.
    word = (seed + position * 65537 + 0x5823A79D) & 0xFFFFFFFF
    for _ in range(2):
        word = ((word ^ (word >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    key = (word ^ (word >> 16)) & 0x7FFFFFFF
    threshold = ((key >> 8) + 0.5) * vocab / (1 << 23)
    return int(struct.unpack("=f", struct.pack("=f", threshold))[0])


def _zeros_initializer(domain):
    for name in ("engram_scales", "engram_payload"):
        offset, length = domain.buffer_range(name)
        for rank in range(RANKS):
            buffer = domain[rank].buffers[name]
            with buffer.shm.buf[offset : offset + length] as region:
                region[:] = bytes(length)


def _payload(spec, directory):
    if "deflate_files" in spec:
        compressed = b"".join((directory / name).read_bytes() for name in spec["deflate_files"])
    else:
        compressed = base64.b64decode(spec["deflate"], validate=True)
    raw = zlib.decompress(compressed) * spec.get("copies", 1)
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{spec['name']}: corrupt fixture payload")
    return raw


def _repeat_bytes(target, pattern):
    block = pattern * max(1, min(len(target), STAGING_BYTES) // len(pattern))
    for offset in range(0, len(target), len(block)):
        extent = min(len(block), len(target) - offset)
        target[offset : offset + extent] = block[:extent]


def _make_host_buffer(worker, spec, dtype, directory):
    buffer = worker.create_buffer(math.prod(spec["shape"]) * get_element_size(dtype))
    with buffer.host_view() as target:
        if "fill" in spec:
            pattern = bytes.fromhex(spec["fill"])
            # New shared pages are already zero-filled.
            if any(pattern):
                _repeat_bytes(target, pattern)
        else:
            target[:] = _payload(spec, directory)
    return buffer


class Fixture:
    def __init__(self, worker, case_dir):
        fixture = json.loads((case_dir / "fixture.json").read_text())
        self.plan = json.loads((case_dir / "dispatch.json").read_text())
        self.ring_heap = fixture["ring_heap"]
        self.ring_dep_pool = fixture["ring_dep_pool"]
        self.specs = {spec["name"]: spec for spec in fixture["data"]}
        self.random = Random(3367)
        for name in ("target_embedding_weight", "draft_embedding_weight"):
            # Exact BF16 values around zero keep the synthetic hidden inputs nontrivial.
            words = self.random.choices([0x3B80, 0xBB80, 0x3C00, 0xBC00], k=16)
            self.specs[name]["fill"] = struct.pack("=16H", *words).hex()
        for name in ("__engram_ord", "__comm_d0_ord"):
            self.specs[name] = {
                "dtype": "int32",
                "shape": [RANKS, 1],
                "resident": False,
                "direction": "In",
                "fill": "00000000",
            }
        self.dtypes = {
            name: FP8_TYPES[spec["dtype"]] if spec["dtype"] in FP8_TYPES else DataType[spec["dtype"].upper()]
            for name, spec in self.specs.items()
        }
        self.host = {}
        self.initial_state = {}
        for name, spec in self.specs.items():
            if not spec["resident"]:
                buffer = _make_host_buffer(worker, spec, self.dtypes[name], case_dir)
                self.host[name] = buffer
                if spec["direction"] == "InOut":
                    with buffer.host_view() as source:
                        self.initial_state[name] = bytes(source)
        self.resident = {}
        self.args = []
        self.width = self.specs["accepted_ids"]["shape"][-1]
        self.vocab = self.specs["draft_embedding_weight"]["shape"][1]
        self.expected_bonus = []
        with self.host["sampling_temperatures"].host_view().cast("f") as temperatures:
            # Only the bonus row samples stochastically. The five proposals stay greedy.
            for index in range(self.width - 1, len(temperatures), self.width):
                temperatures[index] = 1.0

    def _stage_resident(self, worker, staging, scratch, name, spec):
        dtype = self.dtypes[name]
        shape = tuple(spec["shape"][1:])
        rank_bytes = math.prod(shape) * get_element_size(dtype)
        pattern = bytes.fromhex(spec["fill"])
        # Reusing the same chunk preserves the pattern across copy boundaries.
        chunk_size = STAGING_BYTES - STAGING_BYTES % len(pattern)
        _repeat_bytes(scratch[: min(rank_bytes, chunk_size)], pattern)
        handles = []
        for rank in range(RANKS):
            handle = worker.device_memory(worker_id=rank).malloc(rank_bytes)
            handles.append(handle)
            for offset in range(0, rank_bytes, chunk_size):
                extent = min(chunk_size, rank_bytes - offset)
                worker.copy_to(handle, staging, dst_offset=offset, nbytes=extent)
        self.resident[name] = handles

    def stage_resident(self, worker):
        staging = worker.create_buffer(STAGING_BYTES)
        try:
            with staging.host_view() as scratch:
                for name, spec in self.specs.items():
                    if spec["resident"]:
                        self._stage_resident(worker, staging, scratch, name, spec)
        finally:
            worker.release_buffer(staging)

    def restore(self):
        for name, value in self.initial_state.items():
            with self.host[name].host_view() as target:
                target[:] = value
        positions = self._host_ints("sampling_positions")
        self.expected_bonus.clear()
        with self.host["sampling_seeds"].host_view().cast("i") as seeds:
            for index in range(self.width - 1, len(seeds), self.width):
                seed = self.random.randrange(1 << 30)
                seeds[index] = seed
                self.expected_bonus.append(_uniform_bonus_id(seed, positions[index], self.vocab))

    def config(
        self,
        *,
        output_prefix=None,
        graph=False,
        trace_level=0,
        dump_args=0,
        pmu=0,
        core_swimlane=False,
        core_swimlane_ring_size_mib=0,
    ):
        config = CallConfig()
        config.runtime_env.ring_heap = self.ring_heap
        config.runtime_env.ring_dep_pool = self.ring_dep_pool
        if output_prefix is not None:
            config.output_prefix = str(output_prefix)
            config.enable_dep_gen = graph
            config.enable_chip_swimlane = trace_level
            config.enable_dump_args = dump_args
            config.enable_pmu = pmu
            config.enable_core_swimlane = core_swimlane
            config.core_swimlane_ring_size_mib = core_swimlane_ring_size_mib
        return config

    def _tensor(self, domains, rank, descriptor):
        kind = descriptor[0]
        if kind == "window":
            _, domain, name, shape, dtype = descriptor
            return domains[domain][rank].buffers[name].tensor(tuple(shape), DataType[dtype])
        if kind != "tensor":
            raise ValueError(f"Unknown argument kind {kind}")
        _, name, encoded = descriptor
        dtype = self.dtypes[name]
        shape = tuple(self.specs[name]["shape"])
        if not encoded:
            return self.host[name].tensor(shape, dtype)

        leading, *trailing = encoded
        shard = shape[1:]
        if trailing != [[0, size, None] for size in shard[: len(trailing)]]:
            raise ValueError(f"{name}: expected a contiguous rank shard")
        if name in self.resident and leading == rank:
            return self.resident[name][rank].tensor(shard, dtype)
        if leading == rank:
            view = shard
        elif leading == [rank, rank + 1, None]:
            view = (1, *shard)
        else:
            raise ValueError(f"{name}: expected rank {rank} in the dispatch plan")
        return self.host[name].tensor(view, dtype, byte_offset=rank * math.prod(shard) * get_element_size(dtype))

    def dispatch(self, orch, config, callable_handle, host_slots):
        eng_buffers = [
            (name, math.prod(shape))
            for name, shape in (
                ("engram_scales", (4096, 8)),
                ("engram_payload", (4096, 256)),
            )
        ]
        domains = {
            "engram": orch.get_or_allocate_domain(
                name="engram",
                members=list(range(RANKS)),
                window_size=sum(size for _, size in eng_buffers),
                buffers=[
                    CommBufferSpec(name=name, dtype="opaque", count=size, nbytes=size) for name, size in eng_buffers
                ],
                memory_source=AddressSpace.HOST,
                initializer=_zeros_initializer,
                retain_after_run=True,
            )
        }
        for spec in self.plan["domains"]:
            domains[spec["name"]] = orch.get_or_allocate_domain(
                name=spec["name"],
                members=list(range(RANKS)),
                window_size=spec["window_size"],
                buffers=[CommBufferSpec(dtype="opaque", **slot) for slot in spec["buffers"]],
                retain_after_run=True,
            )
        self.args.clear()
        for launch in self.plan["dispatches"]:
            rank = launch["rank"]
            args = TaskArgs()
            for index, (direction, descriptor) in enumerate(launch["tensors"]):
                argument = self._tensor(domains, rank, descriptor)
                tag = TensorArgType[direction]
                if index in host_slots:
                    args.add_tensor(argument, tag, transfer=TensorTransfer.NONE)
                else:
                    args.add_tensor(argument, tag)
            for value in launch["scalars"]:
                args.add_scalar(domains[value][rank].device_ctx if isinstance(value, str) else value)
            self.args.append(args)
            orch.submit_next_level(callable_handle, args, config, worker=rank)

    def _host_ints(self, name, format_code="i"):
        with self.host[name].host_view().cast(format_code) as values:
            return list(values)

    def validate(self, *, full_accuracy):
        accepted_ids = self._host_ints("accepted_ids")
        for name in ("active_widths", "accepted_counts"):
            if any(value != self.width for value in self._host_ints(name)):
                raise ValueError(f"K5: {name} differs from the full-width fixture")
        if any(not 0 <= token < self.vocab for token in accepted_ids):
            raise ValueError("K5 returned an invalid accepted token ID")
        draft_ids = [token for index, token in enumerate(accepted_ids, 1) if index % self.width]
        sample_width = self.specs["target_sampled_ids"]["shape"][-1]
        bonus_ids = self._host_ints("target_sampled_ids")[(self.width - 1) * sample_width :: self.width * sample_width]
        if draft_ids != self._host_ints("draft_ids") or accepted_ids[self.width - 1 :: self.width] != bonus_ids:
            raise ValueError("K5 accepted IDs differ from the drafts and bonus tokens")
        with self.host["draft_head_hidden"].host_view().cast("H") as hidden:
            if any((value & 0x7F80) == 0x7F80 for value in hidden):
                raise ValueError("K5: non-finite output in draft_head_hidden")
        with self.host["context_rope_cos"].host_view().cast("f") as rope_cos:
            if not all(map(math.isfinite, rope_cos)):
                raise ValueError("K5: non-finite output in context_rope_cos")
        if full_accuracy:
            self._validate_golden(accepted_ids)

    def _validate_golden(self, accepted_ids):
        # Equal zero logits select the lowest ID for each greedy draft. The last
        # row samples from the uniform vocabulary using the separate target stream.
        drafts = [0] * (self.width - 1)
        expected_ids = [token for bonus in self.expected_bonus for token in (*drafts, bonus)]
        if accepted_ids != expected_ids:
            raise ValueError("K5 accepted IDs differ from the independent sampling reference")

        requests = len(self.expected_bonus)
        stride = self.specs["state_meta"]["shape"][-1]
        query_positions = []
        with (
            memoryview(self.initial_state["state_meta"]).cast("i") as before,
            self.host["state_meta"].host_view().cast("i") as after,
        ):
            for index in range(0, requests * stride, stride):
                valid, generation, anchor, committed, _, limit = before[index : index + 6]
                next_position = anchor + self.width
                expected = [valid, generation, next_position, committed + self.width, 0, limit]
                if list(after[index : index + 6]) != expected:
                    raise ValueError(f"K5 request {index // stride} did not commit the accepted prefix")
                query_positions.append(next_position)

        state_tokens = [token for bonus in self.expected_bonus for token in (bonus, *drafts)]
        for name, expected, format_code in (
            ("state_tokens", state_tokens, "q"),
            ("committed", [1] * requests, "i"),
            ("first_query_positions", query_positions, "i"),
        ):
            if self._host_ints(name, format_code) != expected:
                raise ValueError(f"K5: {name} differs from the request-state reference")

        for phase in ("context", "query"):
            for component, expected in (("cos", 1.0), ("sin", 0.0)):
                name = f"{phase}_rope_{component}"
                with self.host[name].host_view().cast("f") as values:
                    if any(not math.isclose(value, expected, abs_tol=1e-6) for value in values):
                        raise ValueError(f"K5: {name} differs from the RoPE fixture beyond tolerance")
