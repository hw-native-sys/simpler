# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch a prepared chip image as the first argument of a local MPI application."""

import ctypes
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import ChipCallable
from simpler.worker import Worker

from simpler_setup.torch_interop import torch_dtype_to_datatype


def run_chip_application(
    topology: MpiDirectTopology,
    entry: str,
    *chips: ChipCallable,
    app_args: tuple[str, ...] = (),
    cleanup_reports=None,
) -> int:
    with TemporaryDirectory() as directory:
        image_args = []
        for index, chip in enumerate(chips):
            image = Path(directory) / f"application-{index}.chip"
            image.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
            image_args.append(str(image))
        return run_supervisor(
            topology, entry, controller_entry="app", app_args=(*image_args, *app_args), cleanup_reports=cleanup_reports
        )


class TorchHostBuffers:
    """Stage contiguous CPU tensors in named HOST buffers for an example's MPI chip tasks."""

    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.buffers = {}

    def argument(self, value):
        key = id(value)
        if key not in self.buffers:
            if value.device.type != "cpu" or not value.is_contiguous():
                raise ValueError("MPI example requires a contiguous CPU tensor")
            size = value.element_size() * value.numel()
            backing = self.worker.create_buffer(size)
            self.buffers[key] = value, backing
            ctypes.memmove(backing.base, value.data_ptr(), size)
        _value, backing = self.buffers[key]
        return backing.tensor(tuple(value.shape), torch_dtype_to_datatype(value.dtype))

    def copy_back(self, outputs: Iterable) -> None:
        for value in outputs:
            _value, backing = self.buffers[id(value)]
            ctypes.memmove(value.data_ptr(), backing.base, backing.nbytes)

    def close(self) -> None:
        for _value, backing in self.buffers.values():
            self.worker.release_buffer(backing)
        self.buffers.clear()
