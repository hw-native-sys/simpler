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

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${ROOT_DIR}"
source .venv/bin/activate
exec python -m examples.workers.l4.compute_then_tload_mixed_l3.main \
  --local-host "${SIMPLER_COMPUTE_THEN_TLOAD_MIXED_L3_LOCAL_HOST:?set the controller host}" \
  --remote-host "${SIMPLER_COMPUTE_THEN_TLOAD_MIXED_L3_REMOTE_HOST:?set the peer host}" \
  --python "${SIMPLER_COMPUTE_THEN_TLOAD_MIXED_L3_MPI_PYTHON:?set the rank launcher path}" \
  --local-devices "${SIMPLER_COMPUTE_THEN_TLOAD_MIXED_L3_LOCAL_DEVICES:-0}" \
  --remote-devices "${SIMPLER_COMPUTE_THEN_TLOAD_MIXED_L3_REMOTE_DEVICES:-0}" \
  "$@"
