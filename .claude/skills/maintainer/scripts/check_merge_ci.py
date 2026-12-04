#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read all current-head check runs and legacy commit statuses before requesting a merge."""

import argparse
import json
import re
import subprocess
import sys

QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      url state isDraft headRefOid reviewDecision mergeStateStatus
      commits(last: 1) { nodes { commit { oid statusCheckRollup {
        state contexts(first: 100, after: $cursor) {
          totalCount pageInfo { hasNextPage endCursor }
          nodes {
            __typename
            ... on CheckRun { id name status conclusion detailsUrl }
            ... on StatusContext { id context state targetUrl }
          }
        }
      } } } }
    }
  }
}
"""

PENDING = {"EXPECTED", "PENDING", "IN_PROGRESS", "QUEUED", "REQUESTED", "WAITING"}
FAILING = {"FAILURE", "ERROR", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STALE", "STARTUP_FAILURE"}


def fetch_pr(args, cursor):
    owner, name = args.repo.split("/")
    cmd = [
        "gh",
        "api",
        "graphql",
        "-f",
        f"query={QUERY}",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-F",
        f"number={args.pr}",
    ]
    if cursor is not None:
        cmd.extend(["-f", f"cursor={cursor}"])
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise ValueError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")
    payload = json.loads(proc.stdout)
    if payload.get("errors"):
        raise ValueError("GitHub returned partial GraphQL data")
    return payload["data"]["repository"]["pullRequest"]


def snapshot(pr, expected):
    head = pr["headRefOid"]
    if not re.fullmatch(r"[0-9a-f]{40}", head) or not head.startswith(expected):
        raise ValueError(f"Unexpected PR head {head}")
    (commit,) = pr["commits"]["nodes"]
    if commit["commit"]["oid"] != head:
        raise ValueError("Check rollup is for a different commit")
    rollup = commit["commit"]["statusCheckRollup"]
    if not rollup or not rollup["contexts"]["totalCount"]:
        raise ValueError("Current head has no CI contexts")
    return head, rollup


def read_contexts(args, report):
    expected = (args.head or "").lower()
    if args.head is not None and not re.fullmatch(r"[0-9a-f]{7,40}", expected):
        raise ValueError("--head requires a SHA or a prefix of at least seven hex digits")
    first = fetch_pr(args, None)
    head, initial = snapshot(first, expected)
    total = initial["contexts"]["totalCount"]
    report.update(head=head, total=total, evidence_url=first["url"] + "/checks")
    contexts = initial["contexts"]
    cursors = set()
    checks = {}
    while True:
        for node in contexts["nodes"]:
            key = node["id"]
            if key in checks:
                raise ValueError("Duplicate CI context across pages; retry")
            checks[key] = node
        page = contexts["pageInfo"]
        if not page["hasNextPage"]:
            break
        cursor = page["endCursor"]
        if not cursor or cursor in cursors:
            raise ValueError("Incomplete CI pagination")
        cursors.add(cursor)
        _, rollup = snapshot(fetch_pr(args, cursor), head)
        contexts = rollup["contexts"]
        if contexts["totalCount"] != total:
            raise ValueError("CI context count changed during pagination; retry")
    if len(checks) != total:
        raise ValueError(f"Collected {len(checks)} of {total} CI contexts")
    final = fetch_pr(args, None)
    _, latest = snapshot(final, head)
    if latest != initial:
        raise ValueError("CI rollup changed during inspection; retry")
    report.update(
        review_decision=final["reviewDecision"],
        merge_state=final["mergeStateStatus"],
        is_draft=final["isDraft"],
        pr_state=final["state"],
        rollup_state=latest["state"],
    )
    return checks.values()


def classify(node):
    if node["__typename"] == "CheckRun":
        name, url = node["name"], node["detailsUrl"]
        state = node["conclusion"] if node["status"] == "COMPLETED" else node["status"]
    elif node["__typename"] == "StatusContext":
        name, url, state = node["context"], node["targetUrl"], node["state"]
    else:
        raise ValueError("Unknown CI context type")
    if state == "SUCCESS":
        bucket = "passing"
    elif state in PENDING:
        bucket = "pending"
    elif state in FAILING:
        bucket = "failing"
    elif state in {"SKIPPED", "NEUTRAL"}:
        bucket = "skipped"
    else:
        raise ValueError(f"{name}: unknown or missing CI state {state}")
    return bucket, {"name": name, "state": state, "url": url}


def audit(args, report):
    # Distinct run IDs may share a name, especially across reruns or workflows.
    # Keep each context GitHub returns so an older success cannot hide a live run.
    for node in read_contexts(args, report):
        bucket, check = classify(node)
        report["counts"][bucket] += 1
        if bucket in {"failing", "pending"}:
            report["blocking"].append(check)
        elif bucket == "skipped":
            report["skipped"].append(check)

    state = report["rollup_state"]
    if state not in {"SUCCESS", "FAILURE", "ERROR", "PENDING", "EXPECTED"}:
        raise ValueError(f"Unknown overall CI state {state}")
    if report["pr_state"] != "OPEN":
        report["result"] = "pr_not_open"
        return 1
    if report["blocking"] or state != "SUCCESS":
        report["result"] = "ci_blocked"
        return 1
    if not report["counts"]["passing"]:
        raise ValueError("No passing check; all CI contexts were skipped or neutral")
    report["result"] = "ci_settled"
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, metavar="OWNER/REPO")
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--head", help="expected head SHA or prefix")
    args = parser.parse_args(argv)
    report = {
        "result": "unverified",
        "counts": dict.fromkeys(("passing", "skipped", "pending", "failing"), 0),
        "blocking": [],
        "skipped": [],
    }
    try:
        code = audit(args, report)
    except (KeyError, IndexError, TypeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
        code = 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
