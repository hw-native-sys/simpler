# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Start the standard pytest-xdist interpreter bootstrap on a singleton MPI rank."""

import contextlib
import os
import sys

from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology


def xdist_worker():
    from execnet.gateway_io import popen_bootstrapline  # noqa: PLC0415

    # A restarted xdist gateway has a new gw index and keeps its assigned device.
    os.environ["SIMPLER_PYTEST_MPI_DEVICE"] = sys.argv[1]
    # execnet owns this bootstrap and its private binary stdin/stdout protocol.
    exec(popen_bootstrapline, {"__name__": "__main__"})  # noqa: S102


def main():
    from execnet.gateway_io import popen_bootstrapline  # noqa: PLC0415

    platform, device, *flags = sys.argv[1:]
    if flags not in (["-u", "-c", popen_bootstrapline], ["-u", "-B", "-c", popen_bootstrapline]):
        raise ValueError("expected the installed execnet interpreter bootstrap")
    # The MPI child inherits the original stdout descriptor, which execnet owns.
    # Keep the supervisor's cleanup JSON on stderr outside that byte stream.
    with contextlib.redirect_stdout(sys.stderr):
        return run_supervisor(
            MpiDirectTopology.local(platform, device_id=int(device)),
            "simpler_setup.pytest_mpi_worker:xdist_worker",
            controller_entry="app",
            app_args=(device,),
        )


if __name__ == "__main__":
    raise SystemExit(main())
