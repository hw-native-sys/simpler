# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the shared native capture probe inputs before reserving CI devices."""

import argparse
import json
import os
from pathlib import Path

_HBG_VARIANTS = {
    "hbg": {},
    "retained": {"retained_models": True},
    "heap": {"retained_models": True, "shared_heap": True},
    "args_dump": {"retained_models": True, "args_dump": True},
    "direct_image": {"direct_image": True},
}
_CAPACITY_PROBES = ("capture_capacity", "capture_capacity_pressure")


def _build_inputs(build, platform, probe, runtime):
    from tests.st.common.kernel_capture import _capture_capacity, test_hbg_capture, test_kernel_capture  # noqa: PLC0415

    if probe in (*_CAPACITY_PROBES, "tmr_program_packet"):
        return _capture_capacity.build_probe(build, platform, runtime, probe)
    if probe == "internal_streams":
        *command, _ = test_kernel_capture.build_capture_probe(build, platform)
        return list(map(str, command)), {}
    return test_hbg_capture.build_probe(build, platform=platform, **_HBG_VARIANTS[probe]), {}


def probe_inputs(build, platform, probe, runtime="host_build_graph"):
    manifest = os.environ.get("SIMPLER_CAPTURE_PROBES")
    if manifest:
        inputs = json.loads(Path(manifest).read_text())[platform][runtime][probe]
        return inputs["command"], inputs["identity"]
    return _build_inputs(build, platform, probe, runtime)


def prepare(output, platform, *, selected=None):
    inputs = {}
    for runtime, probes in (
        ("host_build_graph", (*_CAPACITY_PROBES, *_HBG_VARIANTS)),
        ("tensormap_and_ringbuffer", (*_CAPACITY_PROBES, "internal_streams", "tmr_program_packet")),
    ):
        inputs[runtime] = {}
        for probe in probes:
            if probe == "direct_image" and platform != "a5":
                continue
            if selected is not None and probe not in selected:
                continue
            build = output / runtime / probe
            command, identity = _build_inputs(build, platform, probe, runtime)
            inputs[runtime][probe] = {"command": command, "identity": identity}
    (output / "inputs.json").write_text(json.dumps({platform: inputs}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a2a3", "a5"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.platform)
