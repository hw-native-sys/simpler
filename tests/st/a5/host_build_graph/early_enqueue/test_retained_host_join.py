#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 HBG queues independent and same-domain peer reads behind gated predecessors."""

import struct
from contextlib import suppress

import pytest
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, scene_test
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment
from tests.st.a2a3.host_build_graph.worker_async_fifo.test_worker_async_fifo import _wait_for_joined_successor

_RANKS = (0, 1)
_COUNT = 16 * 1024  # peer_read.cpp copies 16 tiles.
_NBYTES = _COUNT * 4


@pytest.fixture(scope="class", autouse=True)
def _gate_failure_budgets():
    with device_gate_environment():
        yield


def _payload(source, rank):
    return struct.pack("<f", (3 if source == "host" else 1) + rank) * _COUNT


def _cleanup(worker, gates, runs, domains, owned_outputs):
    for gate in gates:
        with suppress(Exception):
            gate.release()
    for run in runs:
        with suppress(Exception):
            run.wait(30.0)
    if all(run.finalized for run in runs):
        for domain in domains.values():
            if not domain.released:
                domain.release()
        for index, output in enumerate(owned_outputs):
            worker.device_memory(worker_id=index % 2).free(output)
        for gate in gates:
            gate.close()


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestRetainedHostJoinHbg(SceneTestCase):
    """Both ranks enqueue the next read while the predecessor still owns its windows."""

    CALLABLE = {
        "callables": [
            {
                "name": "peer_read",
                "orchestration": {
                    "source": (
                        "../../../a2a3/host_build_graph/worker_async_fifo/"
                        "kernels/orchestration/resource_peer_read_orch.cpp"
                    ),
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.OUT, D.INOUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "../../../../../examples/a5/host_mte_domain/kernels/aiv/peer_read.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    }
                ],
            }
        ]
    }
    CASES = [
        {
            "name": name,
            "platforms": ["a5"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {"inputs": inputs},
        }
        for name, inputs in (
            ("retained_host_join", ("device", "host")),
            ("same_device_join", ("device", "device")),
            ("same_host_join", ("host", "host")),
        )
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        config = self._build_config(case["config"])
        inputs = case["params"]["inputs"]
        shared = inputs[0] == inputs[1]
        sources = ("device", "host") if "host" in inputs else ("device",)
        domains, gates, outputs, runs = {}, [], [], []
        scratch = worker.create_buffer(_NBYTES)

        def initialize(orch, *_):
            for source in sources:
                # Both default submissions write distinct slots of the same Device domain.
                names = ("payload", "out_0", "out_1") if shared and source == "device" else ("payload",)
                domain = orch.allocate_domain(
                    name=f"peer_{source}",
                    members=_RANKS,
                    window_size=len(names) * _NBYTES,
                    buffers=[CommBufferSpec(name, "float32", _COUNT, _NBYTES) for name in names],
                    memory_source=AddressSpace.HOST if source == "host" else AddressSpace.DEVICE,
                    retain_after_run=True,
                )
                domains[source] = domain
                for rank in _RANKS:
                    if source == "host":
                        domain.member(rank).buffers["payload"].shm.buf[:_NBYTES] = _payload(source, rank)
                    else:
                        orch.copy_to_domain(domain, rank, _payload(source, rank), buffer="payload")

        def submit(orch, slot, *, warmup=False):
            domain = orch.get_domain(domains[inputs[slot]].name)
            if not shared:
                orch.declare_comm_domains([domain])
            for rank in _RANKS:
                index = 2 * slot + rank
                payload = domain.member(rank).buffers["payload"]
                args = TaskArgs()
                args.add_tensor(payload.tensor((_COUNT,), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(outputs[index].tensor((_COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_tensor(gates[index].device.tensor((32,), DataType.INT64), TensorArgType.INOUT)
                args.add_scalar(domain.device_context(rank))
                args.add_scalar(0 if warmup else gates[index].address)
                orch.submit_next_level(compiled_callables["peer_read"], args, config, worker=rank)

        try:
            worker.run(initialize)
            for slot in range(2):
                for rank in _RANKS:
                    gates.append(DeviceGate(worker, rank))
                    if shared:
                        outputs.append(domains["device"].member(rank).buffers[f"out_{slot}"])
                    else:
                        outputs.append(worker.device_memory(worker_id=rank).malloc(_NBYTES))
            worker.run(lambda orch, *_: submit(orch, 0, warmup=True))
            scratch.shm.buf[:_NBYTES] = bytes(_NBYTES)
            for output in outputs:
                worker.copy_to(output, scratch)
            runs.append(worker.submit(lambda orch, *_: submit(orch, 0)))
            for gate in gates[:2]:
                gate.wait_entered()
            runs.append(worker.submit(lambda orch, *_: submit(orch, 1)))
            _wait_for_joined_successor(worker, runs[0]._run_id, runs[1]._run_id)
            assert all(gate.entry_count() == 0 for gate in gates[2:])
            host = domains.get("host")
            mappings = []
            if host is not None:
                mappings = [host.member(rank).buffers["payload"].shm for rank in _RANKS]
                host.release()
                assert host.released and not host.freed
                for mapping in mappings:
                    with pytest.raises(BufferError, match="closing"):
                        _ = mapping.buf
            for gate in gates:
                gate.wait_entered()
                gate.release()
            for run in runs:
                run.wait(30.0)
            if host is not None:
                assert host.freed and all(mapping.buf is None for mapping in mappings)
            for index, output in enumerate(outputs):
                slot, rank = divmod(index, 2)
                worker.copy_from(scratch, output)
                assert bytes(scratch.shm.buf[:_NBYTES]) == _payload(inputs[slot], 1 - rank), (slot, rank)
        finally:
            _cleanup(worker, gates, runs, domains, [] if shared else outputs)
            scratch.close()


if __name__ == "__main__":
    with device_gate_environment():
        SceneTestCase.run_module(__name__)
