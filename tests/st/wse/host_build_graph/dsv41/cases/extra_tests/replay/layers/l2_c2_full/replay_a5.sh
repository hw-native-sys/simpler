#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Run in the pinned cann-recipes-infer checkout with one visible A5.
set -euo pipefail
out=${1:?usage: bash replay_a5.sh NEW_OUTPUT_DIRECTORY [--compat-unused-indexer-imports] [--decompose-compressor]}
shift
wse=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
pin=2239704f489094605cf6db9bf9d5837841754c1c
if [[ ! -f models/deepseek_v4_1/models/modeling_deepseek.py || $(git rev-parse HEAD) != "$pin" ]]; then
    echo "Run from cann-recipes-infer at $pin" >&2
    exit 2
fi
export PYTHONPATH="$wse:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$(dirname "$out")"
mkdir "$out"
git -C "$wse" rev-parse HEAD > "$out/wse-head.txt"
(cd "$wse" && find tests/st/wse/host_build_graph/dsv41 -name '*.py' -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/sources.sha256"
flags=()
compressor_flags=()
for flag in "$@"; do
    if [[ $flag == --decompose-compressor ]]; then
        compressor_flags+=("$flag")
    else
        flags+=("$flag")
    fi
done
failed=0
replay() {
    local component=$1 fixture output status module
    case "$component" in
        layers.*) module=$component ;;
        c2_retrieval) module=operators.retrieval ;;
        *) module=operators.$component ;;
    esac
    local -a command=(-m "tests.st.wse.host_build_graph.dsv41.cases.$module.golden")
    if [[ $component == c2_retrieval ]]; then
        command+=(c2)
    fi
    shift
    local -a options=("${flags[@]}")
    if [[ $component == c2_compressor || $component == layers.l2_c2_full ]]; then
        options+=("${compressor_flags[@]}")
    fi
    for fixture in "$@"; do
        output="$out/${component##*.}-$fixture"
        if python "${command[@]}" "$fixture" --out "$output" "${options[@]}" > "$output.log" 2>&1; then
            status=PASS
        else
            status=FAIL
            failed=1
        fi
        printf '%s\t%s\t%s\n' "$status" "$component" "$fixture" | tee -a "$out/summary.tsv"
    done
}
replay indexer_qw fixed_batch
replay c2_compressor fixed_batch two_batches even_start
replay c2_retrieval fixed_batch cross_page_top512 history_128k key_midpoints_and_top512_ties \
    score_rounding_top512 ratio_one_history_16401
replay engram fixed_batch masked all_masked
replay layers.l2_c2_full l2_c2_full with_engram cross_page_top512
exit "$failed"
