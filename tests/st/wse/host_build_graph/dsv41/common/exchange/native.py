# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host upload helper for DSv4.1 fixtures.

Communication plans are built by C++ orchestration and executed by kernels.
This module only keeps the fixture upload capability used by the scene tests.
"""

from .. import fixed_global_regions as storage


def upload(worker, address, payload, *, permit=None):
    target = storage.region("upload", address, len(payload))
    storage.preflight(worker, (target,), permit=permit)
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        writes = storage.check_upload(worker, address, len(payload), permit=permit)
        worker.copy_to(address, host)
        storage.written(permit, writes)
    finally:
        worker.release_buffer(host)
