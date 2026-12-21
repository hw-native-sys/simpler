#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# task-submit supplies the allocated device IDs. Keep this one allocation while
# collecting all selected suites' results, even when one suite fails.
set -euo pipefail
arch="${1:?expected architecture}"
run_cpp="${2:?expected C++ suite selection or --host-probes}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"

test_paths=(tests/ut)
worker_options=()
if [[ "$arch" == a5 ]]; then
    if [[ -n "${SIMPLER_UT_FIXTURE_DIR:-}" ]]; then
        # CI already built both onboard runtimes. Ignore a local rebuild override.
        unset PTO_UT_BUILD
    fi
    # Only these two parameterized tests use stubbed device operations.
    probe_module=tests/ut/py/hardware/test_runtime_publication_launch.py
    host_probes=("$probe_module::test_onboard_execution_contract" "$probe_module::test_onboard_pmu_metadata_invalidation")
    if [[ "$run_cpp" == --host-probes ]]; then
        : "${SIMPLER_UT_PROBE_DIR:?expected prebuilt host runtime probes}"
        stub="${ASCEND_HOME_PATH:?expected CANN SDK}/devlib/libascend_hal.so"
        # ld.so can ignore an unusable LD_PRELOAD. Fail before starting any probe.
        python -I -S -c 'import ctypes, sys; ctypes.CDLL(sys.argv[1])' "$stub"
        exec env LD_PRELOAD="$stub" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            python -m pytest "${host_probes[@]}" -m requires_hardware --platform "$arch" -q
    fi
    hardware_dirs=$(find tests/ut/py -type d -name hardware -prune | LC_ALL=C sort)
    if [[ -z "$hardware_dirs" ]]; then
        echo "No hardware UT directories found under tests/ut/py" >&2
        exit 1
    fi
    test_paths=()
    while IFS= read -r path; do
        test_paths+=("$path")
    done <<< "$hardware_dirs"
    if [[ "${3:-}" == --skip-host-probes ]]; then
        for probe in "${host_probes[@]}"; do
            test_paths+=("--deselect=${probe}[")
        done
    fi
    # A replacement xdist worker would have an ID beyond the assigned cards.
    worker_options+=(--max-worker-restart=0)
fi

IFS=, read -ra devices <<< "${TASK_DEVICE:?expected task-submit device IDs}"
status=0
python -m pytest "${test_paths[@]}" -m 'requires_hardware and device_count' \
    --platform "$arch" --device "$TASK_DEVICE" -q || status=$?
python -m pytest "${test_paths[@]}" -m 'requires_hardware and not device_count' \
    --platform "$arch" --device "$TASK_DEVICE" -n "${#devices[@]}" "${worker_options[@]}" -q || status=$?

if [[ "$run_cpp" == true ]]; then
    python - <<'PY'
import json
import os
from pathlib import Path

npus = [{"id": device, "slots": 1} for device in os.environ["TASK_DEVICE"].split(",")]
resources = {"version": {"major": 1, "minor": 0}, "local": [{"npus": npus}]}
Path("build/ut-hardware/resources.json").write_text(json.dumps(resources))
PY
    ctest --test-dir build/ut-hardware -L "^requires_hardware_${arch}$" \
        --resource-spec-file "$PWD/build/ut-hardware/resources.json" \
        -j "$(nproc)" --output-on-failure --timeout 300 --no-tests=error || status=$?
fi
exit "$status"
