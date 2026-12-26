# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import numpy as np

from ...operators.wo_input import program


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    result = {}
    for name, views in program.output_bindings(worker, deployment).items():
        values = []
        for endpoint in views:
            raw = _read(worker, endpoint.address, endpoint.nbytes)
            values.append(np.frombuffer(raw, "u1").reshape(8, -1))
        result[name] = np.stack(values)
    return result
