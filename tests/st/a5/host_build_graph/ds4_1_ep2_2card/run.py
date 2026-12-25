# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture dependencies or an L2 trace for one DSpark step on two devices."""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from random import Random

from simpler import WorkerSpec
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    DataType,
    RuntimeEnv,
    TaskArgs,
    TensorArgType,
    TensorTransfer,
    get_element_size,
)
from simpler.worker import Worker

from simpler_setup.log_config import TIMING

if __package__:
    from tests.st.a5.host_build_graph.deepseek_v41_full_model import fixture as full
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deepseek_v41_full_model import fixture as full

RANKS = range(2)
TAGS = {"IN": TensorArgType.INPUT, "OUT": TensorArgType.OUTPUT_EXISTING, "INOUT": TensorArgType.INOUT}


class Fixture(full.Fixture):
    """Load inputs with the generated shapes and reuse the full model sampling, state and RoPE checks."""

    def __init__(self, worker, program, manifest):
        self.manifest = manifest
        self.specs = {s["name"]: s for s in manifest["data"]}
        self.specs["__comm_d0_ord"] = dict(dtype="int32", shape=[2, 1], resident=False, fill="00", direction="inout")
        self.dtypes = {}
        self.random = Random(3367)
        self.width = 6
        self.vocab = self.specs["draft_embedding_weight"]["shape"][1]
        self.expected_bonus = []
        self.host = {}
        self.resident = {}
        self.initial_state = {}
        self.args = []
        for name, spec in self.specs.items():
            dtype = spec["dtype"]
            element = full.FP8_TYPES[dtype] if dtype in full.FP8_TYPES else DataType[dtype.upper()]
            self.dtypes[name] = element
            if spec["resident"]:
                continue
            size = math.prod(spec["shape"]) * get_element_size(element)
            self.host[name] = worker.create_buffer(size)
            with self.host[name].host_view() as view:
                if "file" in spec:
                    with (program / spec["file"]).open("rb") as source:
                        if source.readinto(view) != size or source.read(1):
                            raise ValueError(f"{name} size does not match its static shape")
                elif "rank_fill" in spec:
                    for rank, pattern in enumerate(spec["rank_fill"]):
                        full._repeat_bytes(view[rank * size // 2 : (rank + 1) * size // 2], bytes.fromhex(pattern))
                elif any(bytes.fromhex(spec["fill"])):
                    full._repeat_bytes(view, bytes.fromhex(spec["fill"]))
                if name == "state_meta":
                    self.initial_state[name] = bytes(view)
        with self.host["sampling_temperatures"].host_view().cast("f") as values:
            for i in range(self.width - 1, len(values), self.width):
                values[i] = 1.0

    def _stage_resident(self, worker, staging, scratch, name, spec):
        if "rank_fill" not in spec:
            return super()._stage_resident(worker, staging, scratch, name, spec)
        size = math.prod(spec["shape"][1:]) * get_element_size(self.dtypes[name])
        self.resident[name] = []
        for rank, pattern in enumerate(spec["rank_fill"]):
            handle = worker.device_memory(worker_id=rank).malloc(size)
            self.resident[name].append(handle)
            full._repeat_bytes(scratch[: min(size, len(scratch))], bytes.fromhex(pattern))
            for offset in range(0, size, len(scratch)):
                worker.copy_to(handle, staging, dst_offset=offset, nbytes=min(len(scratch), size - offset))

    def run(self, worker, chip_handle, output, capture):
        slots = self.manifest["buffers"]
        buffers = [CommBufferSpec(name=s["name"], dtype="opaque", count=s["size"], nbytes=s["size"]) for s in slots]
        # Zero both signal windows before submission so decoding needs no extra cross-rank barrier.
        zero = worker.create_buffer(max(s["size"] for s in slots if "arrived" in s["name"]))

        def initialize(orch, _args, _config):
            domain = orch.get_or_allocate_domain(
                name="ep2",
                members=list(RANKS),
                window_size=sum(s["size"] for s in slots),
                buffers=buffers,
                retain_after_run=True,
            )
            for rank in RANKS:
                for s in slots:
                    if "arrived" in s["name"]:
                        orch.copy_to(domain[rank].buffers[s["name"]], zero, nbytes=s["size"])

        def launch(orch, _args, _config):
            domain = worker.live_domains["ep2"]
            for rank in RANKS:
                args = TaskArgs()
                self.args.append(args)
                for i, (tag, desc) in enumerate(
                    zip(self.manifest["directions"], self.manifest["ranks"][rank]["tensors"], strict=True)
                ):
                    value = self._tensor({"ep2": domain}, rank, desc)
                    if i in self.manifest["host_slots"]:
                        args.add_tensor(value, TAGS[tag], transfer=TensorTransfer.NONE)
                    else:
                        args.add_tensor(value, TAGS[tag])
                for arg in self.manifest["ranks"][rank]["scalars"]:
                    args.add_scalar(domain.device_context(rank) if arg == "ep2" else arg)
                config = self.config(
                    output_prefix=output, graph=capture == "graph", trace_level=2 if capture == "l2" else 0
                )
                orch.submit_next_level(chip_handle, args, config, worker=rank)

        init_entry = worker.register(initialize, kind="orch")
        launch_entry = worker.register(launch, kind="orch")
        self.stage_resident(worker)
        self.restore()
        worker.run(init_entry, config=CallConfig())
        worker.run(launch_entry, config=CallConfig())
        worker.flush_diagnostics(timeout=60)
        self.validate(full_accuracy=True)
        self.save_results(worker, output)

    def save_results(self, worker, output):
        domain = worker.live_domains["ep2"]
        for rank in RANKS:
            directory = output / f"rank{rank}" / "moe"
            directory.mkdir(parents=True)
            for s in self.manifest["buffers"]:
                name = s["name"]
                if not name.startswith(("target_", "draft_")):
                    continue
                staging = worker.create_buffer(s["size"])
                try:
                    worker.copy_from(staging, domain[rank].buffers[name])
                    with staging.host_view() as view:
                        (directory / (name + ".bin")).write_bytes(view)
                finally:
                    worker.release_buffer(staging)
        return self._host_ints("accepted_ids")


def build_worker(devices):
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("Two distinct A5 devices are required")
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="a5",
        runtime="host_build_graph",
        disable_pgo=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", choices=["graph", "l2"])
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.capture == "l2":
        os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] = "1"
        logging.getLogger("simpler").setLevel(TIMING)
    devices = [int(d) for d in os.environ["TASK_DEVICE"].split(",")]
    output = args.output.resolve()
    manifest = json.loads((args.program / "program.json").read_text())
    program_id = manifest["program_id"]
    chip = ChipCallable.from_bytes((args.program / "callable.bin").read_bytes())
    worker = build_worker(devices)
    try:
        output.mkdir(parents=True, exist_ok=False)
        handle = worker.register(chip)
        worker.init(runtime_env=RuntimeEnv(ring_heap=2 * 1024**3))
        fixture = Fixture(worker, args.program, manifest)
        fixture.run(worker, handle, output, args.capture)
        result = {
            "program_id": program_id,
            "devices": devices,
            "capture": args.capture,
            "accepted_ids": fixture._host_ints("accepted_ids"),
            "accepted_counts": fixture._host_ints("accepted_counts"),
            "first_query_positions": fixture._host_ints("first_query_positions"),
        }
    finally:
        worker.close()
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
