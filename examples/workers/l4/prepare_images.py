#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the network1 CHIP images before device reservation or load one at the controller."""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

from simpler.task_interface import ChipCallable


def build_image(name, platform, runtime):
    from examples.workers.l4.compute_then_tload_mixed_l3.main import _build_compute_callable  # noqa: PLC0415
    from examples.workers.l4.global_tload_mixed_l3.main import _build_tload_callable  # noqa: PLC0415
    from examples.workers.l4.vector_add_mixed_l3.main import _build_vector_chip_callable  # noqa: PLC0415
    from examples.workers.l4.vector_add_mpi_direct_l3.main import _build_chip_callable  # noqa: PLC0415

    builders = {
        "vector_add": _build_chip_callable,
        "group_vector": _build_vector_chip_callable,
        "local_add": _build_compute_callable,
        "peer_tload": _build_tload_callable,
    }
    return builders[name](platform, runtime)


def controller_chip(context, name):
    root = context.startup_parameters.get("image_directory")
    node = context.topology.children_of(0)[0]
    if root is None:
        return build_image(name, node.platform, node.runtime)
    image = Path(root) / node.platform / node.runtime / f"{name}.chip"
    return ChipCallable.from_bytes(image.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--runtime", default="tensormap_and_ringbuffer")
    options = parser.parse_args()
    output = options.directory / options.platform / options.runtime
    output.mkdir(parents=True, exist_ok=True)
    for name in ("vector_add", "group_vector", "local_add", "peer_tload"):
        chip = build_image(name, options.platform, options.runtime)
        (output / f"{name}.chip").write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))


if __name__ == "__main__":
    main()
