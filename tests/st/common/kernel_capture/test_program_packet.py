# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program-mode TMR compact RTS argument packet on real devices."""

import pytest

from tests.st.common.kernel_capture._capture_capacity import probe_output, run_probe, write_input_identities
from tests.st.common.kernel_capture.prepare_probes import probe_inputs


@pytest.mark.device_count(1)
@pytest.mark.requires_hardware
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_tmr_program_delivers_compact_bound_arguments(tmp_path, request):
    command, identity = probe_inputs(
        tmp_path / "build",
        request.config.getoption("--platform"),
        "tmr_program_packet",
        "tensormap_and_ringbuffer",
    )
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    output = probe_output(f"program-packet-device-{device}-")
    write_input_identities(output, identity)
    stdout = run_probe(command, device, output)
    assert "TMR_PROGRAM_PACKET_PASS runs=5" in stdout
    assert stdout.count("stage=program-inline-descriptor-and-compact-args rc=0") == 5
    assert "TMR_PROGRAM_OVERLAP_PASS" in stdout
