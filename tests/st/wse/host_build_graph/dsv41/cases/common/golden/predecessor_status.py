# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Read a run-specific numerical acceptance without changing the verifier result."""

import hashlib
import json


def accepted_for_handoff(root, report, execution):
    if report["status"] == "PASS":
        return True
    if (
        report.get("execution_status"),
        report.get("protocol_status"),
        report.get("application_status"),
    ) != ("PASS", "PASS", "FAIL"):
        return False
    path = root / "accepted-for-handoff.json"
    if not path.exists():
        return False
    decision = json.loads(path.read_bytes())
    return (
        decision.get("disposition") == "accepted-for-handoff"
        and decision.get("execution_sha256") == hashlib.sha256(execution).hexdigest()
        and decision.get("verification_sha256") == hashlib.sha256((root / "verification.json").read_bytes()).hexdigest()
    )
