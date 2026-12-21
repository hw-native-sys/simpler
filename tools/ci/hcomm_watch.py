# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare HCOMM header trees and report the scheduled A3 compatibility check."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HCOMM = "https://github.com/hicann/hcomm.git"
TITLE = "CI: HCOMM header watch"
MARKER = "<!-- hcomm-watch "


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, timeout=180).rstrip("\n")


def revision(value: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("Expected a full HCOMM commit SHA")
    return value


def header_tree(repo: Path, sha: str) -> tuple[str, str]:
    paths = git("ls-tree", "-rz", "--name-only", sha, cwd=repo).split("\0")
    headers = [name for name in paths if name.endswith("/hccp.h")]
    if len(headers) != 1:
        raise ValueError(f"{sha}: expected one hccp.h, found {len(headers)}")
    directory = headers[0].rsplit("/", 1)[0]
    if f"{directory}/hccp_common.h" not in paths:
        raise ValueError(f"{sha}: missing hccp_common.h next to hccp.h")
    return directory, git("rev-parse", f"{sha}:{directory}", cwd=repo)


def probe() -> None:
    pin = revision(Path("hcomm.pin").read_text().rstrip("\n"))
    with tempfile.TemporaryDirectory() as tmp, Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"pin={pin}", file=output)
        repo = Path(tmp)
        git("init", "--bare", "-q", cwd=repo)
        git("remote", "add", "origin", HCOMM, cwd=repo)
        fetch = ("fetch", "--depth=1", "--filter=blob:none", "--no-tags", "origin")
        git(*fetch, "HEAD", cwd=repo)
        candidate = revision(git("rev-parse", "FETCH_HEAD", cwd=repo))
        print(f"candidate={candidate}", file=output)
        print(f"HCOMM {pin} -> {candidate}")
        if candidate != pin:
            git(*fetch, pin, cwd=repo)
        before = header_tree(repo, pin)
        after = header_tree(repo, candidate)
        print(f"HCCP directory trees: {before!r} -> {after!r}")
        changed = before != after
        key = hashlib.sha256(json.dumps([pin, *after]).encode()).hexdigest()
        print(f"changed={str(changed).lower()}\nheader_key={key}", file=output)
        issue = tracking_issue() if changed else None
        verified = issue is not None and issue["state"] == "OPEN" and issue["body"].startswith(marker("passed", key))
        print(f"verified={str(verified).lower()}", file=output)


def gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], text=True, timeout=90).strip()


def tracking_issue() -> dict | None:
    issues = json.loads(
        gh(
            "issue",
            "list",
            "--app",
            "github-actions",
            "--state",
            "all",
            "--search",
            f'"{TITLE}" in:title',
            "--json",
            "number,title,state,body",
        )
    )
    return next((i for i in issues if i["title"] == TITLE and i["body"].startswith(MARKER)), None)


def marker(stage: str, key: str) -> str:
    return f"{MARKER}{stage} {key} -->"


def report() -> None:
    stage = os.environ["STAGE"]
    changed = os.environ.get("CHANGED") == "true"
    if stage == "skipped" and changed:
        return

    issue = tracking_issue()
    closing = not changed and stage in ("passed", "skipped")
    if closing:
        if not issue or issue["state"] == "CLOSED":
            return
        # A matching tree clears a pending upgrade but cannot confirm recovery from a device failure.
        if stage == "skipped" and issue["body"].startswith((MARKER + "baseline ", MARKER + "candidate ")):
            return

    pin = os.environ.get("PIN") or "unknown"
    candidate = os.environ.get("CANDIDATE") or "unknown"
    key = os.environ.get("HEADER_KEY") or f"{pin} {candidate}"
    status = marker(stage, key)
    if issue and issue["state"] == "OPEN" and issue["body"].startswith(status):
        return

    result = {
        "discovery": "Header discovery failed. Neither revision was tested.",
        "baseline": "Pinned build or RDMA failed. Candidate: not run.",
        "candidate": "Pinned validation passed. Candidate build or RDMA failed.",
        "skipped": "The HCCP headers match the pin. Device validation skipped.",
        "passed": "Pinned validation passed." if pin == candidate else "Pinned and candidate validation passed.",
    }[stage]
    body = f"{status}\n{result} [Workflow run]({os.environ['RUN_URL']})\n\nPin: `{pin}`\n\nCandidate: `{candidate}`"
    if "unknown" not in (pin, candidate):
        body += f"\n\n[Compare revisions](https://github.com/hicann/hcomm/compare/{pin}...{candidate})"
    if changed and stage == "passed":
        body += "\n\nReview CANN compatibility and submit a `hcomm.pin` update from a fork if appropriate."

    if issue:
        endpoint = f"repos/{{owner}}/{{repo}}/issues/{issue['number']}"
        state = "closed" if closing else "open"
        gh("api", "--method", "PATCH", endpoint, "-f", f"state={state}", "-f", f"body={body}", "--silent")
    else:
        print(gh("issue", "create", "--title", TITLE, "--body", body))


if __name__ == "__main__":
    {"probe": probe, "report": report}[sys.argv[1]]()
