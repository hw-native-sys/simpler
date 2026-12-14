# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native storage registrations for a caller-owned set of device allocations."""

import ctypes
import subprocess
import sysconfig
from pathlib import Path


def build_storage_owner(path: Path):
    root = Path(__file__).resolve().parents[4]
    source = root / "tests/ut/py/support/storage_owner.cpp"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-fPIC",
            "-shared",
            f"-I{sysconfig.get_path('include')}",
            f"-I{root / 'src/common/worker'}",
            str(source),
            "-o",
            str(path),
        ],
        check=True,
    )


class StorageOwner:
    """Keep the allocations live until the Worker drops its last native reference."""

    def __init__(self, path: Path, device: int, generation: int):
        self.lib = ctypes.PyDLL(str(path))
        self.lib.storage_owner.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64]
        self.lib.storage_owner.restype = ctypes.py_object
        self.submit_native = ctypes.CDLL(str(path)).submit_native
        self.submit_native.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        self.device = device
        self.generation = generation

    def register(self, worker, address: int, nbytes: int):
        token = self.lib.storage_owner(address, nbytes, self.device, self.generation)
        return worker.register_device_storage(token, address=address, nbytes=nbytes)

    def submit(self, ticket):
        capsule = ticket.native_handle
        pointer = ctypes.pythonapi["PyCapsule_GetPointer"]
        pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pointer.restype = ctypes.c_void_p
        token = pointer(capsule, b"simpler.NativeSubmission")
        error = ctypes.create_string_buffer(1024)
        if self.submit_native(token, error, len(error)) != 0:
            raise RuntimeError(error.value.decode())

    @property
    def references(self) -> int:
        return self.lib.storage_references()
