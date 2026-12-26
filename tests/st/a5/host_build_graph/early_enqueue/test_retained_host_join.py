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
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, GroupTaskArgs, TaskArgs, TensorArgType
from simpler.task_interface import ArgDirection as D
from simpler.worker import (
    _FRAME_STAGED,
    _NATIVE_PREPARED,
    _OFF_ENTRY_ACCEPTED,
    _OFF_ENTRY_GENERATION,
    _OFF_ENTRY_STATE,
    _mailbox_load_i32,
    _mailbox_load_u64,
)

from simpler_setup import SceneTestCase, scene_test
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment
from tests.st.a2a3.host_build_graph.worker_async_fifo.test_worker_async_fifo import (
    _wait_for_chip_run_entry,
    _wait_for_chip_run_retirement,
    _wait_for_joined_successor,
)

_RANKS = (0, 1)
_COUNT = 16 * 1024  # peer_read.cpp copies 16 tiles.
_NBYTES = _COUNT * 4
_SENTINEL = b"\xa5" * _NBYTES


@pytest.fixture(scope="class", autouse=True)
def _gate_failure_budgets():
    with device_gate_environment():
        yield


def _payload(source, rank):
    return struct.pack("<f", (3 if source == "host" else 1) + rank) * _COUNT


def _release_host(host):
    mappings = [host.member(rank).buffers["payload"].shm for rank in _RANKS]
    host.release()
    assert host.released and not host.freed
    for mapping in mappings:
        with pytest.raises(BufferError, match="closing"):
            _ = mapping.buf
    return mappings


def _run_automatic(worker, submit, gates, runs, host, inputs, host_outputs):
    step = 0
    entry = worker.register(lambda orch, *_: submit(orch, step), kind="orch")
    runs.append(worker.submit(entry))
    for gate in gates[:2]:
        gate.wait_entered()
    mappings = []
    for step in range(1, len(inputs)):
        runs.append(worker.submit(entry))
        previous, current = runs[-2:]
        _wait_for_joined_successor(worker, previous._run_id, current._run_id)
        current_gates = gates[2 * step : 2 * step + 2]
        # The gate is halfway through peer_read, after eight tile copies.
        assert all(gate.entry_count() == 0 for gate in current_gates)
        if host is not None and step == len(inputs) - 1:
            mappings = _release_host(host)
        for gate in gates[2 * step - 2 : 2 * step]:
            gate.release()
        for gate in current_gates:
            gate.wait_entered()
        previous.result(timeout=5.0)
        assert previous.finalized and not current.done
        if host_outputs:
            for rank in _RANKS:
                output = host_outputs[2 * ((step - 1) % 2) + rank]
                assert bytes(output.shm.buf[:_NBYTES]) == _payload(inputs[step - 1], 1 - rank)
                if step + 1 < len(inputs):
                    # Consecutive reads of a shared window return identical bytes.
                    output.shm.buf[:_NBYTES] = _SENTINEL
        if host is not None:
            assert not host.freed
        assert all(gate.entry_count() == 1 for gate in current_gates)
    for gate in gates[-2:]:
        gate.release()
    runs[-1].result(timeout=30.0)
    return mappings


def _run_held_pair(worker, submit, gates, runs, host, *, cancel):
    entries = []
    callback_count = 0

    def check_held():
        assert len(entries) == len(_RANKS)
        for rank, (address, generation) in enumerate(entries):
            assert _mailbox_load_i32(address + _OFF_ENTRY_STATE) == _FRAME_STAGED, rank
            assert _mailbox_load_i32(address + _OFF_ENTRY_ACCEPTED) == 0, rank
            assert _mailbox_load_u64(address + _OFF_ENTRY_GENERATION) == generation, rank
            assert gates[2 + rank].entry_count() == 0, rank

    def complete(error):
        nonlocal callback_count
        callback_count += 1
        assert error is None
        # Even after physical retirement the callback still owns the success decision.
        check_held()
        if cancel:
            raise RuntimeError("injected completion failure")

    # An unintended launch must leave evidence without blocking the test.
    for gate in gates[2:]:
        gate.release()
    runs.append(
        worker.submit(worker.register(lambda orch, *_: submit(orch, 0), kind="orch"), completion_callback=complete)
    )
    for gate in gates[:2]:
        gate.wait_entered()
    runs.append(
        worker.submit(worker.register(lambda orch, *_: submit(orch, 1), kind="orch"), success_predecessor=runs[0])
    )
    for rank in _RANKS:
        entries.append(
            _wait_for_chip_run_entry(worker, rank, runs[1]._run_id, _FRAME_STAGED, disposition=_NATIVE_PREPARED)
        )
    check_held()
    mappings = _release_host(host)
    for gate in gates[:2]:
        gate.release()
    if cancel:
        with pytest.raises(RuntimeError, match="injected completion failure"):
            runs[0].result(timeout=30.0)
        with pytest.raises(RuntimeError, match="predecessor failed"):
            runs[1].result(timeout=30.0)
    else:
        for run in runs:
            run.wait(30.0)
    assert callback_count == 1
    for rank, entry in enumerate(entries):
        _wait_for_chip_run_retirement(entry)
        assert gates[2 + rank].entry_count() == (0 if cancel else 1), rank
    return mappings


def _cleanup(worker, gates, runs, domains, owned_outputs, *, host_outputs):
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
            if host_outputs:
                output.close()
            else:
                worker.device_memory(worker_id=index % 2).free(output)
        for gate in gates:
            gate.close()


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestRetainedHostJoinHbg(SceneTestCase):
    """Share retained windows across ordered reads and explicit success dependencies."""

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
            "params": {"inputs": inputs, "predecessor": predecessor, "submits": submits},
        }
        for name, inputs, predecessor, submits in (
            ("retained_host_join", ("device", "host"), None, ("single",) * 2),
            ("same_device_join", ("device", "device"), None, ("single",) * 2),
            ("same_host_join", ("host", "host"), None, ("single",) * 2),
            ("same_host_after_success", ("host", "host"), "success", ("single",) * 2),
            ("same_host_after_failure", ("host", "host"), "failure", ("single",) * 2),
            ("explicit_reuse", ("device", "device", "host", "host"), None, ("explicit",) * 4),
            ("mixed_device_reuse", ("device",) * 4, None, ("single", "explicit") * 2),
            ("mixed_host_reuse", ("host",) * 4, None, ("single", "explicit") * 2),
            ("explicit_after_success", ("host", "host"), "success", ("explicit",) * 2),
            ("explicit_after_failure", ("host", "host"), "failure", ("explicit",) * 2),
            ("template_consecutive", ("device", "device", "host", "host"), None, ("template",) * 4),
            ("template_device_reuse", ("device",) * 4, None, ("single", "template", "explicit", "template")),
            ("template_host_reuse", ("host",) * 4, None, ("single", "template", "explicit", "template")),
            ("template_after_success", ("host", "host"), "success", ("explicit", "template")),
            ("template_after_failure", ("host", "host"), "failure", ("explicit", "template")),
        )
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        config = self._build_config(case["config"])
        inputs = case["params"]["inputs"]
        submits = case["params"]["submits"]
        predecessor = case["params"]["predecessor"]
        cancel = predecessor == "failure"
        shared = len(set(inputs)) < len(inputs)
        # Cancellation closes every domain used by the failed run. Held runs use
        # caller-owned Device outputs. The rolling Group checks each Host result before reuse.
        host_outputs = (any(mode != "single" for mode in submits) or not shared) and predecessor is None
        domain_outputs = not host_outputs and predecessor is None
        sources = ("device", "host") if domain_outputs and "host" in inputs else tuple(dict.fromkeys(inputs))
        domains, gates, outputs, runs = {}, [], [], []
        scratch = worker.create_buffer(_NBYTES)

        def initialize(orch, *_):
            for source in sources:
                # Both default submissions write distinct slots of the same Device domain.
                names = ("payload", "out_0", "out_1") if domain_outputs and source == "device" else ("payload",)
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

        def submit(orch, step, *, warmup=False):
            domain = orch.get_domain(domains[inputs[step]].name)
            if not shared:
                orch.declare_comm_domains([domain])
            group = submits[step] != "single"
            ranks = list(reversed(_RANKS)) if group and step % 2 else list(_RANKS)
            if submits[step] == "template":
                # The domain resolves by worker ID even when the order reverses, while
                # each gate address follows its tensor in submission order.
                selected = [gates[2 * step + rank] for rank in ranks]
                template = GroupTaskArgs()
                template.add_tensor(
                    [domain.member(r).buffers["payload"].tensor((_COUNT,), DataType.FLOAT32) for r in ranks]
                )
                template.add_tensor(
                    [outputs[2 * (step % 2) + r].tensor((_COUNT,), DataType.FLOAT32) for r in ranks],
                    TensorArgType.OUTPUT_EXISTING,
                )
                template.add_tensor(
                    [gate.device.tensor((32,), DataType.INT64) for gate in selected], TensorArgType.INOUT
                )
                template.add_domain_context(domain)
                template.add_scalar([0 if warmup else gate.address for gate in selected])
                orch.submit_next_level_group(compiled_callables["peer_read"], template, config, workers=ranks)
                return
            members = []
            for rank in ranks:
                gate = gates[2 * step + rank]
                output = outputs[2 * (step % 2) + rank]
                payload = domain.member(rank).buffers["payload"]
                args = TaskArgs()
                args.add_tensor(payload.tensor((_COUNT,), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(output.tensor((_COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_tensor(gate.device.tensor((32,), DataType.INT64), TensorArgType.INOUT)
                args.add_scalar(domain.device_context(rank))
                args.add_scalar(0 if warmup else gate.address)
                if group:
                    members.append(args)
                else:
                    orch.submit_next_level(compiled_callables["peer_read"], args, config, worker=rank)
            if group:
                orch.submit_next_level_group(compiled_callables["peer_read"], members, config, workers=ranks)

        try:
            worker.run(worker.register(initialize, kind="orch"))
            # Each run has a fresh gate so a stale acknowledgement cannot satisfy a later turn.
            gates.extend(DeviceGate(worker, rank) for _ in inputs for rank in _RANKS)
            for slot in range(2):
                for rank in _RANKS:
                    if domain_outputs:
                        outputs.append(domains["device"].member(rank).buffers[f"out_{slot}"])
                    else:
                        outputs.append(
                            worker.device_memory(worker_id=rank).malloc(_NBYTES)
                            if not host_outputs
                            else worker.create_buffer(_NBYTES)
                        )
            worker.run(worker.register(lambda orch, *_: submit(orch, 0, warmup=True), kind="orch"))
            scratch.shm.buf[:_NBYTES] = _SENTINEL
            for output in outputs:
                if not host_outputs:
                    worker.copy_to(output, scratch)
                else:
                    output.shm.buf[:_NBYTES] = _SENTINEL
            host = domains.get("host")
            if predecessor is None:
                mappings = _run_automatic(worker, submit, gates, runs, host, inputs, outputs if host_outputs else [])
            else:
                mappings = _run_held_pair(worker, submit, gates, runs, host, cancel=cancel)
            assert all(run.finalized for run in runs)
            if host is not None:
                assert host.freed and all(mapping.buf is None for mapping in mappings)
            for index, output in enumerate(outputs):
                slot, rank = divmod(index, 2)
                if not host_outputs:
                    worker.copy_from(scratch, output)
                actual = output if host_outputs else scratch
                # peer_read writes eight tiles before reaching its gate. Check the whole Device output.
                expected = _SENTINEL if cancel and slot == 1 else _payload(inputs[-2 + slot], 1 - rank)
                assert bytes(actual.shm.buf[:_NBYTES]) == expected, (slot, rank)
            if "device" in domains:
                domains["device"].release()
            assert all(domain.freed for domain in domains.values())
        finally:
            _cleanup(worker, gates, runs, domains, [] if domain_outputs else outputs, host_outputs=host_outputs)
            scratch.close()


if __name__ == "__main__":
    with device_gate_environment():
        SceneTestCase.run_module(__name__)
