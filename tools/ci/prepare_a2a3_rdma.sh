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

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
deps_root="$repo_root/build/ci-rdma"
hcomm_root="$deps_root/hcomm"
mkdir -p "$deps_root"
rm -f "$deps_root/env.sh"

git_network() {
    if timeout 180 git "$@"; then
        return 0
    fi
    echo "Retrying HCOMM source access without a proxy." >&2
    env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
        timeout 180 git "$@"
}

# CANN does not yet ship the HCCP headers needed by PTO's IN_DIE host provider.
# Fetch the current default branch on every preparation; the checkout supplies
# headers only. HCCP runtime symbols still come from the installed CANN libraries.
if [[ -d "$hcomm_root/.git" ]]; then
    git_network -C "$hcomm_root" fetch --depth 1 origin HEAD
    git_network -C "$hcomm_root" checkout --detach FETCH_HEAD
else
    git_network clone --depth 1 --filter=blob:none --sparse https://github.com/hicann/hcomm.git "$hcomm_root"
fi

printf 'HCOMM headers commit: %s\n' "$(git -C "$hcomm_root" rev-parse HEAD)"
mapfile -t headers < <(git -C "$hcomm_root" ls-tree -r --name-only HEAD | sed -n '\|/hccp\.h$|p')
if [[ ${#headers[@]} != 1 ]]; then
    echo "ERROR: expected exactly one hccp.h in HCOMM; found ${#headers[@]}." >&2
    exit 1
fi
header_dir=$(dirname "${headers[0]}")
git_network -C "$hcomm_root" sparse-checkout set "$header_dir"
if [[ ! -f "$hcomm_root/$header_dir/hccp_common.h" ]]; then
    echo "ERROR: HCOMM's hccp.h directory does not contain hccp_common.h." >&2
    exit 1
fi

printf 'HCCP include directory: %s\n' "$hcomm_root/$header_dir"
printf 'export PTO_HCCP_INCLUDE_DIR=%q\n' "$hcomm_root/$header_dir" > "$deps_root/env.sh"
