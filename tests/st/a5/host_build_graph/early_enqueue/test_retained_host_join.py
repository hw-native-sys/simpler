#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 HBG can enqueue an independent Host peer read behind a gated Device peer read."""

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


def _payload(slot, rank):
    return struct.pack("<f", 1 + 2 * slot + rank) * _COUNT


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestRetainedHostJoinHbg(SceneTestCase):
    """Releasing a queued Host domain must preserve both peer windows until retirement."""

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
            "name": "retained_host_join",
            "platforms": ["a5"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {},
        }
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        config = self._build_config(case["config"])
        domains, gates, outputs, runs = [], [], [], []

        def initialize(orch, *_):
            for slot, source in enumerate((AddressSpace.DEVICE, AddressSpace.HOST)):
                domain = orch.allocate_domain(
                    name=f"peer_{slot}",
                    members=_RANKS,
                    window_size=_NBYTES,
                    buffers=[CommBufferSpec("payload", "float32", _COUNT, _NBYTES)],
                    memory_source=source,
                    retain_after_run=True,
                )
                domains.append(domain)
                for rank in _RANKS:
                    if source == AddressSpace.HOST:
                        domain.member(rank).buffers["payload"].shm.buf[:_NBYTES] = _payload(slot, rank)
                    else:
                        orch.copy_to_domain(domain, rank, _payload(slot, rank), buffer="payload")

        def submit(orch, slot, *, warmup=False):
            domain = orch.get_domain(domains[slot].name)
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

        def check_outputs(slot):
            for rank in _RANKS:
                output = outputs[2 * slot + rank]
                assert bytes(output.shm.buf[:_NBYTES]) == _payload(slot, 1 - rank), (slot, rank)

        try:
            for rank in _RANKS * 2:
                gates.append(DeviceGate(worker, rank))
                outputs.append(worker.create_buffer(_NBYTES))
            worker.run(initialize)
            worker.run(lambda orch, *_: submit(orch, 0, warmup=True))
            for output in outputs:
                output.shm.buf[:_NBYTES] = bytes(_NBYTES)
            runs.append(worker.submit(lambda orch, *_: submit(orch, 0)))
            for gate in gates[:2]:
                gate.wait_entered()
            runs.append(worker.submit(lambda orch, *_: submit(orch, 1)))
            _wait_for_joined_successor(worker, runs[0]._run_id, runs[1]._run_id)
            assert all(gate.entry_count() == 0 for gate in gates[2:])
            host = domains[1]
            mappings = [host.member(rank).buffers["payload"].shm for rank in _RANKS]
            host.release()
            assert host.released and not host.freed
            for mapping in mappings:
                with pytest.raises(BufferError, match="closing"):
                    _ = mapping.buf
            for gate in gates[:2]:
                gate.release()
            for gate in gates[2:]:
                gate.wait_entered()
            # Hold both successor kernels until the preceding D2H copies are visible.
            runs[0].result(timeout=5.0)
            check_outputs(0)
            assert runs[0].finalized and not runs[1].done
            assert not host.freed
            assert all(gate.entry_count() == 1 for gate in gates[2:])
            for gate in gates[2:]:
                gate.release()
            runs[1].result(timeout=30.0)
            assert host.freed and all(mapping.buf is None for mapping in mappings)
            check_outputs(1)
        finally:
            for gate in gates:
                with suppress(Exception):
                    gate.release()
            for run in runs:
                with suppress(Exception):
                    run.wait(30.0)
            if all(run.finalized for run in runs):
                for domain in domains:
                    if not domain.released:
                        domain.release()
                for output in outputs:
                    output.close()
                for gate in gates:
                    gate.close()


if __name__ == "__main__":
    with device_gate_environment():
        SceneTestCase.run_module(__name__)
