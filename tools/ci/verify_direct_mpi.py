# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the local Direct MPI installation on each Linux CI host."""

import sys

from _task_interface import _MpiDirectProgress  # pyright: ignore[reportMissingImports]
from mpi4py import MPI

if __name__ == "__main__":
    world = MPI.COMM_WORLD
    if sys.platform != "linux" or MPI.get_vendor()[0] != "MPICH":
        raise RuntimeError(f"Direct MPI CI requires Linux and MPICH, got {sys.platform} and {MPI.get_vendor()}")
    if _MpiDirectProgress.library_version().strip() != MPI.Get_library_version().strip():
        raise RuntimeError("Simpler and mpi4py must use the same MPI library")
    if MPI.Query_thread() < MPI.THREAD_MULTIPLE:
        raise RuntimeError("CI requires MPI_THREAD_MULTIPLE for concurrent Workers")
    if world.Get_size() != 3 or world.allreduce(1) != 3:
        raise RuntimeError("The CI launcher did not start one three-rank MPI world")
    print(f"Direct MPI preflight passed on rank {world.Get_rank()}: {MPI.get_vendor()}", flush=True)
