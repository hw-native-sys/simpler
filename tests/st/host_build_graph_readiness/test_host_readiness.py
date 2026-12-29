# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A completed producer supplies the next run's native host scalar access."""

import ctypes
import struct
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.buffer import Buffer, create_host_shared_buffer, mint_owner_instance_id
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipWorker, DataType, GroupTaskArgs, TaskArgs, Tensor, TensorArgType, TensorTransfer
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

_HERE = Path(__file__).resolve().parent
_SIZE = 128 * 128
_RUNTIME = "host_build_graph"


def _build_callable(platform, *, alias_direction=None):
    arch = "a5" if platform.startswith("a5") else "a2a3"
    kernel = _HERE.parent / arch / _RUNTIME / "vector_example/kernels/aiv/kernel_add_scalar.cpp"
    signature = [D.IN, D.INOUT, D.OUT, D.INOUT] if alias_direction is None else [D.IN, D.IN, D.OUT, alias_direction]
    spec = {
        "orchestration": {
            "source": str(_HERE / "kernels/orchestration/host_readiness.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": signature,
        },
        "incores": [{"func_id": 0, "source": str(kernel), "core_type": "aiv", "signature": [D.IN, D.OUT]}],
    }
    name = "scalar" if alias_direction is None else f"alias_{alias_direction.name}"
    return compile_chip_callable_spec(
        spec, platform, _RUNTIME, l3_compile_cache_key(__name__, "host_readiness", name, platform, _RUNTIME)
    )


def _host_tensor(worker, tensor):
    return worker.make_tensor_arg(tensor, shapes=(_SIZE,), dtype=DataType.FLOAT32)


def _prepare_aliases(platform):
    for direction in (D.IN, D.INOUT):
        _build_callable(platform, alias_direction=direction)


@pytest.mark.platforms(["a2a3", "a5", "a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.precompile(prepare=_prepare_aliases)
@pytest.mark.parametrize("write_control", [False, True], ids=["read-only", "host-writer"])
def test_host_and_device_read_same_input(st_platform, st_device_ids, write_control):
    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=_RUNTIME)
    try:
        direction = D.INOUT if write_control else D.IN
        handle = worker.register(_build_callable(st_platform, alias_direction=direction))
        worker.init()
        source = torch.full((_SIZE,), 7.0)
        unused = torch.zeros_like(source)
        value = _host_tensor(worker, source)
        unused_view = _host_tensor(worker, unused)
        outputs = [torch.full_like(source, -1) for _ in range(2)]
        runs = []
        for output, current, next_value in zip(outputs, (7, 9), (9, 13)):
            args = TaskArgs()
            # Read uses tensor 0 and ReadWrite uses tensor 1 as its single device input.
            for index in (0, 1):
                if index == int(write_control):
                    args.add_tensor(value, TensorArgType.INPUT, transfer=TensorTransfer.H2D)
                else:
                    args.add_tensor(unused_view, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
            args.add_tensor(_host_tensor(worker, output), TensorArgType.OUTPUT_EXISTING)
            tag = TensorArgType.INOUT if write_control else TensorArgType.INPUT
            args.add_tensor(value, tag, transfer=TensorTransfer.NONE)
            args.add_scalar(2 if write_control else 1)
            args.add_scalar(0)
            run = worker.submit(handle, args)
            runs.append(run)
            if write_control:
                run.result(30)
                assert source[0].item() == current + 3
                torch.testing.assert_close(source[1:], torch.full_like(source[1:], current))
            source.fill_(next_value)
        for run in reversed(runs):
            run.result(30)
        for output, expected in zip(outputs, (14, 18)):
            torch.testing.assert_close(output, torch.full_like(output, expected + (3 if write_control else 0)))
        torch.testing.assert_close(source, torch.full_like(source, 13))
    finally:
        worker.close()


def _args(worker, source, control, output, host_control, mode, offset=0.0):
    args = TaskArgs()
    args.add_tensor(_host_tensor(worker, source), TensorArgType.INPUT)
    args.add_tensor(control, TensorArgType.INOUT)
    args.add_tensor(_host_tensor(worker, output), TensorArgType.OUTPUT_EXISTING)
    args.add_tensor(_host_tensor(worker, host_control), TensorArgType.INOUT, transfer=TensorTransfer.NONE)
    args.add_scalar(mode)
    args.add_scalar(struct.unpack("<I", struct.pack("<f", offset))[0])
    return args


@pytest.mark.platforms(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.device_count(2)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.precompile(prepare=_build_callable)
@pytest.mark.parametrize("template", [False, True], ids=["explicit", "template"])
def test_mailbox_group_preserves_control_direction(st_platform, st_device_ids, template):
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids])
    storage = torch.zeros((6, 2, _SIZE)).share_memory_()
    storage[0].fill_(7.0)
    with Worker(spec, platform=st_platform, runtime=_RUNTIME, transport="mailbox") as worker:
        chip = worker.register(_build_callable(st_platform))
        source, control, output, host, first_output, first_host = [
            [_host_tensor(worker, row) for row in column] for column in storage
        ]

        def produce(orch, cfg, tag, *, first=False, after=None):
            # Only control is written by both groups, so an unrelated write cannot supply the manual edge.
            columns = (source, control, first_output, first_host) if first else (source, control, output, host)

            def arguments(src, dst, out, host_control):
                args = GroupTaskArgs() if template else TaskArgs()
                args.add_tensor(src)
                args.add_tensor(dst, tag, no_dep=after is not None)
                args.add_tensor(out, TensorArgType.OUTPUT_EXISTING)
                args.add_tensor(host_control, TensorArgType.INOUT, transfer=TensorTransfer.NONE)
                args.add_scalar(0)  # Produce
                args.add_scalar(struct.unpack("<I", struct.pack("<f", 0.0 if first else 2.0))[0])
                if after is not None:
                    args.add_dep_wait(after)
                return args

            if template:
                group = arguments(*columns)
            else:
                group = [arguments(*row) for row in zip(*columns, strict=True)]
                # A conflict on the last member must reject even the valid first member.
                if tag == TensorArgType.INPUT:
                    group[0].set_tag(1, TensorArgType.INOUT)
            return orch.submit_next_level_group(chip, group, cfg, workers=[0, 1])

        def dispatch(orch, request, cfg):
            tag = TensorArgType(request.scalar(0))
            if tag == TensorArgType.INPUT:
                with pytest.raises(ValueError, match="direction.*conflicts"):
                    produce(orch, cfg, tag)
                return
            previous = produce(orch, cfg, tag, first=True) if request.scalar(1) else None
            produce(orch, cfg, tag, after=previous)

        entry = worker.register(dispatch, kind="orch")
        worker.init()
        for tag, manual in ((TensorArgType.INPUT, False), (TensorArgType.INOUT, False), (TensorArgType.INOUT, True)):
            storage[1].fill_(-1.0)
            request = TaskArgs()
            request.add_scalar(tag.value)
            request.add_scalar(int(manual))
            worker.submit(entry, request).wait(30.0)
            expected = -1.0 if tag == TensorArgType.INPUT else 9.0
            torch.testing.assert_close(storage[1], torch.full_like(storage[1], expected))


@pytest.mark.platforms(["a2a3", "a5", "a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    ("write_control", "storage"),
    [
        pytest.param(False, "host", id="get-host", marks=pytest.mark.manual(["a5"])),
        pytest.param(False, "child", id="get-child", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(False, "source", id="get-source", marks=pytest.mark.manual(["a5"])),
        pytest.param(True, "host", id="get-set-host"),
        pytest.param(True, "child", id="get-set-child", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(True, "source", id="get-set-source"),
    ],
)
def test_completed_producer_supplies_native_host_access(st_platform, st_device_ids, storage, write_control):
    with ExitStack() as cleanup:
        worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=_RUNTIME)
        cleanup.callback(worker.close)
        handle = worker.register(_build_callable(st_platform))
        worker.init()
        source = torch.full((_SIZE,), 2.0)
        control = torch.full((_SIZE,), -91.0)
        output = torch.zeros(_SIZE)
        host_control = torch.zeros(_SIZE)
        device = None
        if storage == "child":
            memory = worker.device_memory()
            device = memory.malloc(control.nbytes)
            cleanup.callback(memory.free, device)
            worker.copy_to(device, control)
            control_arg = device.tensor((_SIZE,), DataType.FLOAT32)
        elif storage == "source":
            if st_platform.endswith("sim"):
                # Not recorded by the native allocator: this arm exercises incomplete span coverage.
                external = ctypes.create_string_buffer(control.nbytes)
                address = ctypes.addressof(external)
                ctypes.memmove(address, control.data_ptr(), control.nbytes)
            else:
                # The low-level allocator owns this allocation; the public Worker does not.
                address = worker._chip_worker.malloc(control.nbytes)
                cleanup.callback(worker._chip_worker.free, address)
                worker._chip_worker.copy_to(address, control.data_ptr(), control.nbytes)
            device = Buffer.wrap(address=address, nbytes=control.nbytes, location=worker.device_location)
            cleanup.callback(device.close)
            control_arg = Tensor(device, shapes=(_SIZE,), dtype=DataType.FLOAT32)
        else:
            control_arg = _host_tensor(worker, control)

        # Refill the same Host allocation only after the previous consumer has completed.
        for value, offset in ((2.0, 5.0), (7.0, 11.0), (9.0, -4.0)):
            source.fill_(value)
            output.zero_()
            produced = value + offset
            producer = worker.submit(handle, _args(worker, source, control_arg, output, host_control, 0, offset))
            producer.wait(30.0)
            if storage == "host":
                torch.testing.assert_close(control, torch.full_like(control, produced))

            # Explicit copy follows producer completion, before any host consumer.
            if storage == "source":
                if st_platform.endswith("sim"):
                    ctypes.memmove(control.data_ptr(), address, control.nbytes)
                else:
                    worker._chip_worker.copy_from(control.data_ptr(), address, control.nbytes)
            elif device is not None:
                worker.copy_from(control, device)
            host_control.copy_(control)
            mode = 2 if write_control else 1
            consumer = worker.submit(handle, _args(worker, source, control_arg, output, host_control, mode))
            consumer.result(30.0)
            expected = torch.full_like(output, 2 * produced + 3 if write_control else value + produced)
            torch.testing.assert_close(output, expected)
            if storage == "source":
                if st_platform.endswith("sim"):
                    ctypes.memmove(control.data_ptr(), address, control.nbytes)
                else:
                    worker._chip_worker.copy_from(control.data_ptr(), address, control.nbytes)
            elif device is not None:
                worker.copy_from(control, device)
            assert control[0].item() == produced
            assert host_control[0].item() == produced + (3 if write_control else 0)


@pytest.mark.platforms(["a2a3", "a5", "a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a5"])
def test_chipworker_consumes_host_taskargs(st_platform, st_device_ids):
    with ExitStack() as cleanup:
        owner = mint_owner_instance_id()
        buffers = [create_host_shared_buffer((_SIZE + 2) * 4, owner, i + 1) for i in range(4)]
        for buffer in buffers:
            cleanup.callback(buffer.close)
        values = [torch.full((_SIZE + 2,), -999.0) for _ in buffers]
        for buffer, value, initial in zip(buffers, values, (2.0, -91.0, 0.0, 0.0), strict=True):
            value[1:-1] = initial
            ctypes.memmove(buffer.base, value.data_ptr(), buffer.nbytes)
        views = [Tensor(buffer, shapes=(_SIZE,), dtype=DataType.FLOAT32, byte_offset=4) for buffer in buffers]
        worker = ChipWorker()
        worker.init(int(st_device_ids[0]), RuntimeBuilder(st_platform).get_binaries(_RUNTIME))
        cleanup.callback(worker.finalize)
        handle = worker.register_callable(_build_callable(st_platform))

        def arguments(mode, offset=0.0):
            args = TaskArgs()
            for view, tag in zip(
                views[:3], (TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING), strict=True
            ):
                args.add_tensor(view, tag)
            args.add_tensor(views[3], TensorArgType.INOUT, transfer=TensorTransfer.NONE)
            args.add_scalar(mode)
            args.add_scalar(struct.unpack("<I", struct.pack("<f", offset))[0])
            return args

        for offset in (5.0, 11.0, -4.0):
            worker.run(handle, arguments(0, offset))
            ctypes.memmove(buffers[3].base, buffers[1].base, buffers[1].nbytes)
            worker.run(handle, arguments(2))
            for buffer, value in zip(buffers, values, strict=True):
                ctypes.memmove(value.data_ptr(), buffer.base, buffer.nbytes)
                assert value[0].item() == value[-1].item() == -999.0
            produced = 2.0 + offset
            expected = torch.full((_SIZE,), 2 * produced + 3)
            torch.testing.assert_close(values[2][1:-1], expected)
            assert values[1][1].item() == produced
            assert values[3][1].item() == produced + 3
