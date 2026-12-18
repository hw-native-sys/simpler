# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the complete prebuilt CANN example inventory, one subprocess per allocated card at a time."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic


def run_smoke(tool, device, timeout):
    script = tool / "smoke.sh"
    if not os.access(script, os.X_OK):
        return "build-only"

    started = monotonic()
    try:
        result = subprocess.run(
            ["timeout", "--kill-after=5s", str(timeout), script, device],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except OSError as error:
        print(f"{tool.name} on {device}: {error}", flush=True)
        return "failed"
    if result.returncode == 0:
        print(f"{tool.name} on {device} passed ({monotonic() - started:.1f}s)", flush=True)
        return "passed"
    status = "skipped by arch" if result.returncode == 77 else "failed"
    output = result.stdout.decode(errors="replace")[-4000:]
    print(f"{tool.name} on {device} {status} (exit {result.returncode}): {output}", flush=True)
    return status


def run_on_device(device, tools, timeout):
    return [(tool.name, run_smoke(tool, device, timeout)) for tool in tools]


def main(arch, device_list, inventory, timeout):
    devices = device_list.split(",")
    if not all(device.isascii() and device.isdecimal() for device in devices) or len({int(d) for d in devices}) != len(
        devices
    ):
        raise ValueError(f"Invalid device allocation: {device_list}")
    examples = Path(__file__).resolve().with_name("cann-examples")
    tools = sorted(path for path in examples.iterdir() if path.is_dir() and path.name != "cmake")
    expected = [tool.name for tool in tools]
    built = Path(inventory).read_text().splitlines()
    if not expected or built[:1] != [arch] or sorted(built[1:]) != expected:
        raise ValueError(f"Incomplete smoke inventory for {arch}: built={built}, expected={expected}")
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        workers = [
            pool.submit(run_on_device, device, tools[i :: len(devices)], timeout) for i, device in enumerate(devices)
        ]
        results = sorted(outcome for worker in workers for outcome in worker.result())
    if [name for name, _ in results] != expected:
        raise ValueError(f"Incomplete smoke results: {results}")
    for status in ("passed", "skipped by arch", "build-only", "failed"):
        names = [name for name, outcome in results if outcome == status]
        print(f"{status} ({len(names)}): {' '.join(names) or 'none'}")
    return int(any(status == "failed" for _, status in results))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])))
