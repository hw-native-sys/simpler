# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 reads each submission's task image directly from the RTS packet."""

import pytest

from tests.st.common.kernel_capture.prepare_probes import probe_inputs
from tests.st.common.kernel_capture.test_hbg_capture import _check_model_lifecycle

pytestmark = [
    pytest.mark.device_count(1),
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("capture_replay"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a5"]),
    pytest.mark.runtime("host_build_graph"),
]


def test_hbg_direct_image_survives_interleaved_runs(tmp_path, request):
    binaries, _ = probe_inputs(tmp_path, request.config.getoption("--platform"), "direct_image")
    stdout = _check_model_lifecycle((tmp_path, binaries), request, 17)
    assert "stage=kernel-inline-packet rc=0" in stdout
    assert stdout.count("stage=direct-b-image rc=0") == 2
    assert stdout.count("stage=shared-runtime-workspace rc=0") == 2
    assert stdout.count("stage=inline-indirect-table rc=0") == 3
    assert stdout.count("stage=relocate-tensors-only rc=0") == 3
    assert stdout.count("stage=no-image-body-copy rc=0") == 3
    assert stdout.count("stage=no-captured-metadata-h2d rc=0") == 2
    assert stdout.count("stage=captured-calendar-d2d rc=0") == 2
    assert (
        stdout.index("replay=1 verified=16")
        < stdout.index("eager-b verified=16")
        < stdout.index("replay=2 verified=16")
    )
    assert (
        stdout.index("replay=2 verified=16")
        < stdout.index("model-b verified=16")
        < stdout.index("replay=3 verified=16")
    )
    assert stdout.count("stage=captured-b-output rc=0") == 16
    assert "stage=finalize-after-destroy rc=0" in stdout
