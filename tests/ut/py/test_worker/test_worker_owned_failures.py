# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Multiple failures must survive the same native Run's first-error selection."""

import multiprocessing

import pytest
from _task_interface import _ENDPOINT_FAILURE_IDENTITY_MAGIC
from simpler import Worker, WorkerSpec
from simpler import worker as worker_module
from simpler.task_interface import TaskArgs

from test_worker._harness import chip_callable
from test_worker.test_committed_memory_sim import _sim_binaries


@pytest.mark.parametrize(
    "reports", [("region",), ("region", "region"), ("queue", "region"), ("queue", "queue"), ("region", "unknown")]
)
def test_one_run_collects_all_mailbox_failures(monkeypatch, reports):
    _sim_binaries("a2a3sim")
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Barrier(len(reports))
    identities = ctx.Array("Q", 3 * (len(reports) + 1))
    published = [ctx.Event() for _ in reports]

    def fail_submission(_args, _registry, *, wse):
        assert not wse
        raise RuntimeError("injected endpoint failure")

    def publish(entry, _chip, device_id, *, failed):
        assert failed
        resource, session, transaction = identities[device_id * 3 : device_id * 3 + 3]
        kind = reports[device_id]
        if kind == "queue":
            message = f"SPSC queue endpoint error [session=0x{session:016x} transaction={transaction}] op=init kind=6"
            worker_module._write_entry_error(entry, 1, message)
        elif kind == "region":
            identity = dict(magic=_ENDPOINT_FAILURE_IDENTITY_MAGIC, kind=2, op=3, provider_resource_id=resource)
            worker_module._store_entry_endpoint_identity(entry, identity, device_id)
        # Neither child can publish TASK_FAILED until both have written their evidence.
        published[device_id].set()
        ready.wait(timeout=15)

    # The placeholder chip image is never executed. Keep the real control
    # exchange and identity registration, skipping only the native image load.
    monkeypatch.setattr(worker_module._ChipWorker, "register_callable_from_blob", lambda _self, _cid, _ptr: None)
    monkeypatch.setattr(worker_module, "_materialize_chip_task_args", fail_submission)
    monkeypatch.setattr(worker_module, "_write_entry_endpoint_identity", publish)
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(2, device_id=1)]),
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        transport="mailbox",
    ) as worker:
        chip = worker.register(chip_callable())
        worker.init()
        regions = []
        for device_id, kind in enumerate((*reports, "healthy")):
            slot = device_id % 2
            if kind == "queue":
                region = worker._create_owned_worker_chip_queue(
                    worker_id=slot, depth=4, input_arena_bytes=128, output_arena_bytes=128
                ).region
            else:
                region = worker._create_owned_worker_chip_region(worker_id=slot, payload_bytes=64, counter_bytes=128)
            regions.append(region)
            session, transaction = region._instance._allocation_identity
            identities[device_id * 3 : device_id * 3 + 3] = [
                region.region_id,
                int.from_bytes(session, "little"),
                transaction,
            ]

        def run(orch, _args, _config):
            orch.submit_next_level_group(chip, [TaskArgs() for _ in reports], workers=list(range(len(reports))))

        with pytest.raises(RuntimeError, match="injected endpoint failure|SPSC queue endpoint error"):
            worker.run(worker.register(run, kind="orch"))
        assert all(event.is_set() for event in published)
        for region in regions[:-1]:
            with pytest.raises(RuntimeError):
                region.descriptor_scalars()
        if "unknown" in reports:
            with pytest.raises(RuntimeError):
                regions[-1].descriptor_scalars()
        else:
            assert regions[-1].descriptor_scalars()
