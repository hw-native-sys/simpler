#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure a fixed number of stream runs per sample on a single L3 Worker."""

import argparse
import json
import statistics
import sys
from time import perf_counter_ns

from simpler import Worker, WorkerSpec

from examples.workers.l3.worker_chip_orch_comm_stream.test_worker_chip_orch_comm_stream import (
    _RUNTIME,
    _build_chip_callable,
    run_batch,
)


def measure(platform: str, device: int, lifetime: str, runs: int, samples: int) -> dict:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]),
        transport="mailbox",
        platform=platform,
        runtime=_RUNTIME,
    )
    worker_owned = lifetime == "worker"
    elapsed_ms = []
    allocations = []
    try:
        handle = worker.register(_build_chip_callable(platform))
        worker.init()
        run_batch(worker, handle, worker_owned=worker_owned, runs=1)
        registry = worker._region_instance_registry
        for _ in range(samples):
            # The mailbox provider issues one transaction id per delegated allocation.
            before = registry.delegated_allocation_count
            start = perf_counter_ns()
            run_batch(worker, handle, worker_owned=worker_owned, runs=runs)
            elapsed_ms.append((perf_counter_ns() - start) / 1e6)
            count = registry.delegated_allocation_count - before
            assert count == (1 if worker_owned else runs), f"unexpected delegated allocation count: {count}"
            allocations.append(count)
    finally:
        worker.close()
    return {
        "platform": platform,
        "device": device,
        "lifetime": lifetime,
        "runs": runs,
        "allocations": allocations,
        "elapsed_ms": elapsed_ms,
        "p50_ms": statistics.median(elapsed_ms),
        "p95_ms": statistics.quantiles(elapsed_ms, n=20, method="inclusive")[-1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=("a2a3sim", "a5sim", "a5"))
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--lifetime", required=True, choices=("orch", "worker"))
    parser.add_argument("--runs", required=True, type=int, choices=(1, 8, 64))
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("at least two samples are required for quantiles")
    json.dump(measure(**vars(args)), sys.stdout)
    sys.stdout.write("\n")
