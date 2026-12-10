#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: $0 CHECKOUT {calendar|aicpu} {stock|rendezvous} NEW_OUTPUT_DIR" >&2
    exit 2
fi

repo=$(cd "$1" && pwd)
shift

case "$1" in
    calendar) runtime=host_build_graph; selector=TestDeepSeekV41K5:: ;;
    aicpu) runtime=host_build_graph_aicpu; selector=TestDeepSeekV41K5Aicpu:: ;;
    *) echo "Unknown scheduler: $1" >&2; exit 2 ;;
esac

probe_dir=$(cd "$(dirname "$0")" && pwd)
case_dir=tests/st/a5/host_build_graph/deepseek_v41_full_model
if [[ ! -f "$repo/$case_dir/test_deepseek_v41_full_model.py" ||
      ! -d "$repo/src/a5/runtime/$runtime" ]]; then
    echo "The selected checkout must contain the DSpark K5 case and $runtime." >&2
    exit 2
fi
export PYTEST_PLUGINS=dspark_parent_timing
case "$2" in
    stock) ;;
    rendezvous)
        library="$repo/build/dspark-rendezvous/$runtime/libhost_runtime.so"
        if [[ ! -f "$library" ]]; then
            echo "Build the benchmark host libraries with build_host_probe.py first." >&2
            exit 2
        fi
        export PYTEST_PLUGINS=dspark_parent_timing,dspark_rendezvous
        ;;
    *) echo "Unknown launch mode: $2" >&2; exit 2 ;;
esac

: "${TASK_DEVICE:?Run through task-submit with two devices}"
output=$3
if [[ "$output" != /* ]]; then
    output="$repo/$output"
fi
output=$(realpath -m -- "$output")
mkdir -p -- "$(dirname "$output")"
mkdir -- "$output"
export DSV41_REPORT_DIR="$output"
export PYTHONPATH="$probe_dir:$repo/python:$repo${PYTHONPATH:+:$PYTHONPATH}"
export SIMPLER_HBG_BIND_BREAKDOWN_ENABLE=1

cd "$repo"
bash .claude/skills/onboard-arch-precheck/check.sh a5
python="$repo/.venv/bin/python"
git rev-parse HEAD
printf 'Physical cards: %s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unknown}"
if ! "$python" -m pytest "$case_dir/test_deepseek_v41_full_model.py" \
    --platform a5 --device "$TASK_DEVICE" --runtime "$runtime" --case "$selector" \
    --manual only --rounds 25 -p no:xdist -sv >"$output/pytest.log" 2>&1; then
    tail -65 "$output/pytest.log"
    exit 1
fi
"$python" "$probe_dir/report.py" "$output" "$2"
