# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime requirements for the Direct MPI Region scenes."""

import importlib.util
import shutil
import sys

import _task_interface
import pytest
from simpler.mpi_direct_supervisor import _detect_launcher_family


def require_direct_mpi() -> None:
    launcher = shutil.which("mpirun")
    if (
        sys.platform != "linux"
        or launcher is None
        or not hasattr(_task_interface, "_MpiDirectProgress")
        or importlib.util.find_spec("mpi4py") is None
        or _detect_launcher_family(launcher) != "mpich"
    ):
        pytest.skip("standalone Direct MPI requires Linux, native MPICH and mpi4py")
