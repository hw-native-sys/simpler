# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe the arguments that each L2 passes to the real chip initialization."""

import json
from unittest.mock import patch

from simpler import mpi_direct_runtime
from simpler import worker as worker_module
from simpler.mpi_direct_runtime import _init_executor


def _init_and_report(worker, spec, deadline):
    if spec.level != 2:
        return _init_executor(worker, spec, deadline)

    with patch.object(worker_module, "_initialize_chip_runtime", wraps=worker_module._initialize_chip_runtime) as init:
        _init_executor(worker, spec, deadline)
    init.assert_called_once()
    node = worker.topology
    record = {
        "rank": spec.rank,
        "worker_id": node.worker_id,
        "host": node.host,
        "device_id": init.call_args.args[1],
        "global_device_rank": node.global_device_rank,
        "runtime": worker._config["runtime"],
        "platform": worker._config["platform"],
        "collect_across_runs": init.call_args.kwargs.get("collect_across_runs", False),
    }
    print(json.dumps({"mpi_l2_init": record}), flush=True)


if __name__ == "__main__":
    with patch.object(mpi_direct_runtime, "_init_executor", _init_and_report):
        raise SystemExit(mpi_direct_runtime.main())
