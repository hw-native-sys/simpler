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

arch=$1
suite=$2
build_dir="build/ut-$suite"
case "$suite" in
    toolkit)  toolkit=ON; hardware=OFF ;;
    hardware) toolkit=OFF; hardware=ON ;;
    *) exit 2 ;;
esac

if command -v ccache >/dev/null && ccache --show-stats >/dev/null 2>&1; then
    export CCACHE_BASEDIR="$PWD"
    # Let CMake keep cached launchers and respect explicit settings, including an empty value.
    compiler=${CXX:-c++}
    if [[ -z ${CMAKE_CXX_COMPILER_LAUNCHER+x} && ! $(command -v "${compiler%% *}") -ef $(command -v ccache) ]]; then
        export CMAKE_CXX_COMPILER_LAUNCHER=ccache
    fi

    # Other jobs can share the cache. Only report calls from this build.
    if [[ $(ccache --help) == *--show-log-stats* ]] &&
        stats=$(mktemp "${RUNNER_TEMP:-/tmp}/simpler-ccache.XXXXXXXX"); then
        export CCACHE_STATSLOG="$stats"
        trap 'ccache --show-log-stats || true; rm -f "$stats" || true' EXIT
    fi
fi

cmake -B "$build_dir" -S tests/ut/cpp \
    -DSIMPLER_ENABLE_TOOLKIT_TESTS="$toolkit" -DSIMPLER_ENABLE_HARDWARE_TESTS="$hardware"
cmake --build "$build_dir" --target "ut_${suite}_${arch}" --parallel 4
