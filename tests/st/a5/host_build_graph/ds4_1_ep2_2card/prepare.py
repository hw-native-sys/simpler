# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the two-rank EP2 callable and its input tensors from the Simpler checkout."""

import argparse
import ctypes
import json
import sys
from pathlib import Path
from uuid import uuid4

from inputs import write_inputs

from simpler_setup.compile_pool import compile_worker_budget
from simpler_setup.runtime_builder import RuntimeBuilder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from deepseek_v41_full_model import native  # noqa: E402


def prepare(output: Path) -> None:
    config = HERE / "kernel_config.json"
    spec = json.loads(config.read_text())
    manifest = json.loads((HERE / "dispatch.json").read_text())
    manifest["data"] = json.loads((HERE / "fixture.json").read_text())
    manifest["names"] = {str(k["func_id"]): k["name"] for k in spec["incores"]}
    # The communication ordering tensor follows the model arguments on both ranks.
    manifest["directions"] = [*spec["orchestration"]["signature"], "INOUT"]
    RuntimeBuilder(platform="a5").get_binaries(native.RUNTIME)
    with compile_worker_budget(32):
        chip, slots = native.compile_program(config=config, program="ds4_1_ep2_2card")
    manifest["host_slots"] = sorted(slots)
    manifest["program_id"] = uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    write_inputs(output)
    (output / "callable.bin").write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
    (output / "program.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {chip.child_count} A5 kernels and two ranks of inputs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())
