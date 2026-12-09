# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Install a two-rank barrier at the DSpark native launch boundary."""

import ctypes
import json
import multiprocessing
import os
import sys
import traceback
from dataclasses import replace
from functools import wraps
from pathlib import Path
from threading import BrokenBarrierError
from time import monotonic_ns

import pytest
import simpler.worker as worker_module
from dspark_parent_timing import is_dspark_resource_child

CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
RUNTIMES = {"host_build_graph", "host_build_graph_aicpu"}


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    if not is_dspark_resource_child(item):
        yield
        return

    barrier = multiprocessing.get_context("fork").Barrier(2, timeout=45)
    probe = item.config.rootpath / "build" / "dspark-rendezvous"
    output = Path(os.environ["DSV41_REPORT_DIR"])
    original = worker_module._chip_process_loop

    @wraps(original)
    def rank_loop(buf, bins, device_id, *args, **kwargs):
        rank = kwargs.get("chip_rank")
        runtime = kwargs.get("runtime")
        if rank not in (0, 1) or kwargs.get("chip_count") != 2 or runtime not in RUNTIMES:
            barrier.abort()
            raise RuntimeError("DSpark rendezvous requires exactly two forked A5 HBG rank workers")

        host_path = probe / runtime / "libhost_runtime.so"
        native = ctypes.CDLL(str(host_path))
        install = native.dspark_benchmark_set_rendezvous
        install.argtypes = [ctypes.c_void_p]
        install.restype = None
        records = []

        @CALLBACK
        def arrive(epoch):
            # Capture timestamps in memory to avoid filesystem work at launch.
            arrived = monotonic_ns()
            try:
                barrier.wait()
                released = monotonic_ns()
                records.append(
                    {
                        "round": len(records) + 1,
                        "rank": rank,
                        "epoch": epoch,
                        "arrived_ns": arrived,
                        "released_ns": released,
                    }
                )
                return 0
            except BrokenBarrierError:
                print(f"DSpark rank {rank} rendezvous failed at epoch {epoch}", file=sys.stderr, flush=True)
            except BaseException:
                traceback.print_exc()
                barrier.abort()
            return 1

        install(ctypes.cast(arrive, ctypes.c_void_p))
        try:
            return original(buf, replace(bins, host_path=host_path), device_id, *args, **kwargs)
        except BaseException:
            barrier.abort()
            raise
        finally:
            install(None)
            trace = output / f"rendezvous-rank-{rank}.jsonl"
            trace.write_text("".join(json.dumps(entry) + "\n" for entry in records))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker_module, "_chip_process_loop", rank_loop)
        yield
