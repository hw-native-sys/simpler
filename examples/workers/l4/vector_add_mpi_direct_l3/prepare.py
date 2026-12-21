# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare both L4 routes before taking an A5 device allocation."""

from pathlib import Path

from .main import NBYTES, _array, _build_chip_callable

RUNTIME = "tensormap_and_ringbuffer"
_INPUTS = Path(__file__).resolve().parents[4] / "build" / "vector_add_mpi_direct_l3" / "inputs.bin"
_LHS = (1.0, 2.0, 11.0, 12.0)


def host_cases():
    """Each record contains two inputs, the initial output and the golden result."""
    return tuple(tuple(bytes(_array(value)) for value in (lhs, 3.0, -1.0, lhs + 6.0)) for lhs in _LHS)


def prepared_cases():
    if not _INPUTS.is_file() or _INPUTS.stat().st_size != len(_LHS) * 4 * NBYTES:
        raise RuntimeError("Run python -m examples.workers.l4.vector_add_mpi_direct_l3.prepare before allocation")
    with _INPUTS.open("rb") as stream:
        return tuple(tuple(stream.read(NBYTES) for _ in range(4)) for _ in _LHS)


def prepare(platform):
    _build_chip_callable(platform, RUNTIME)
    if platform != "a5":
        return
    _INPUTS.parent.mkdir(parents=True, exist_ok=True)
    _INPUTS.write_bytes(b"".join(data for case in host_cases() for data in case))


if __name__ == "__main__":
    prepare("a5")
