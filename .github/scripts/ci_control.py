# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Authorize comment CI, pin test revisions, and publish a trusted aggregate status.

Only control jobs run this helper. The publisher reads GitHub job metadata, never
PR files, caches or artifacts. Run titles carry routing data, not authorization:
workflow identity, event, default branch and the current PR are verified too.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any

COMMAND = os.environ.get("CI_COMMAND", "a5")
CONFIG = json.loads((Path(__file__).parents[1] / "ci-commands.json").read_text())[COMMAND]
LABEL = CONFIG["label"]
STATUS_CONTEXT = CONFIG["status_context"]
REQUEST_ID = r"[1-9][0-9]*-[1-9][0-9]*"
COMMENT = re.compile(rf"(?:{'|'.join(map(re.escape, CONFIG['aliases']))})(?: recover ({REQUEST_ID}))?")
PENDING_REQUEST = re.compile(rf"{re.escape(LABEL)} CI requested \(request ({REQUEST_ID})\) base:([0-9a-f]{{40}})")
WORKFLOW = f".github/workflows/{CONFIG['workflow']}"
FULL_WORKFLOWS = {WORKFLOW}
FULL_TITLE = re.compile(
    rf"CI {re.escape(COMMAND)} PR #([1-9][0-9]*) @([0-9a-f]{{40}}) base:([0-9a-f]{{40}})"
    r"(?: request:([1-9][0-9]*-[1-9][0-9]*))?"
)
UNFINISHED = ("queued", "in_progress", "requested", "waiting", "pending")
REQUIRED = {"prepare", *CONFIG["jobs"]}
MERGE_WAIT_SECONDS = 60
MERGE_POLL_SECONDS = 5


class UntrustedRunError(ValueError):
    """Reject unrelated runs without granting them permission to write statuses."""


class MergePendingError(ValueError):
    """The current PR snapshot and GitHub's test merge are not consistent yet."""


def api(path: str, payload: dict[str, Any] | None = None, *, method: str = "POST") -> Any:
    """Use gh's token handling and pass JSON through stdin, never the shell."""
    command = ["gh", "api", "-H", "X-GitHub-Api-Version: 2022-11-28", path]
    if payload is not None:
        command += ["--method", method, "--input", "-"]
    dispatch_post = payload is not None and path.endswith("/dispatches")
    if dispatch_post:
        command.append("--include")
    result = subprocess.run(
        command,
        input=json.dumps(payload) if payload is not None else None,
        text=True,
        capture_output=True,
        check=True,
    )
    body = result.stdout.partition("\n\n")[2] if dispatch_post else result.stdout
    return json.loads(body) if body.strip() else None


def pages(path: str, key: str | None = None) -> list[dict[str, Any]]:
    """Fail closed rather than silently accept a truncated set of jobs or runs."""
    result: list[dict[str, Any]] = []
    separator = "&" if "?" in path else "?"
    # Filtered workflow-run searches stop at 1,000 results on the API side.
    # Do not treat the empty page after that cap as proof of completeness.
    page_limit = 10 if key == "workflow_runs" else 100
    for page in range(1, page_limit + 1):
        response = api(f"{path}{separator}per_page=100&page={page}")
        batch = response[key] if key else response
        result.extend(batch)
        if len(batch) < 100:
            return result
    raise ValueError("CI metadata exceeded the pagination limit")


def report(message: str) -> None:
    print(message)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            stream.write(f"{message}\n\n")


def full_workflow(repo: str, run: dict[str, Any]) -> dict[str, Any]:
    """Verify the registered command workflow, never an arbitrary path or ID."""
    if run.get("path") not in FULL_WORKFLOWS:
        raise UntrustedRunError(f"{LABEL} CI result did not originate from the trusted workflow")
    workflow = api(f"repos/{repo}/actions/workflows/{Path(run['path']).name}")
    if workflow["id"] != run["workflow_id"]:
        raise UntrustedRunError(f"{LABEL} CI result did not originate from the trusted workflow")
    return workflow


def newer_run(candidate: dict[str, Any], run: dict[str, Any]) -> bool:
    """Order runs by workflow sequence or immutable creation identity."""
    if candidate["workflow_id"] == run["workflow_id"]:
        return candidate["run_number"] > run["run_number"]
    # Compare original creation times, not updated_at (which changes on rerun).
    # Unique run IDs break ties between requests created in the same second.
    created = datetime.strptime(candidate["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    previous = datetime.strptime(run["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    return (created, candidate["id"]) > (previous, run["id"])


def newer_request_exists(repo: str, number: int, head: str, run: dict[str, Any]) -> bool:
    """Only main dispatches can supersede a request, including across bases."""
    path = f"repos/{repo}/actions/runs?event=workflow_dispatch&branch=main&created=>={run['created_at']}&per_page=100"
    for page in range(1, 11):
        batch = api(f"{path}&page={page}")["workflow_runs"]
        for candidate in batch:
            match = FULL_TITLE.fullmatch(candidate.get("display_title", ""))
            if (
                match
                and match[2] == head
                and candidate.get("head_branch") == "main"
                and candidate.get("path") in FULL_WORKFLOWS
                and newer_run(candidate, run)
            ):
                if candidate["path"] == run["path"]:
                    if candidate["workflow_id"] != run["workflow_id"]:
                        continue
                else:
                    full_workflow(repo, candidate)
                if run_admitted(repo, candidate):
                    return True
        if len(batch) < 100:
            return False
    raise ValueError("Recent CI requests exceeded the pagination limit")


def newer_status_exists(repo: str, number: int, head: str, run: dict[str, Any]) -> bool:
    """Preserve pending commands or newer writers without searching run history."""
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    status = next((status for status in statuses if status["context"] == STATUS_CONTEXT), None)
    if not status:
        return False
    if status.get("state") == "pending" and re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/pull/[1-9][0-9]*", status.get("target_url") or ""
    ):
        marker = PENDING_REQUEST.fullmatch(status.get("description") or "")
        if marker:
            source = FULL_TITLE.fullmatch(run.get("display_title") or "")
            # A lost dispatch response or binding write must not strand the
            # accepted run. Only that command attempt can recover its marker.
            return not (source and source[4] == marker[1] and source[3] == marker[2])
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)(?:/attempts/([1-9][0-9]*))?",
        status.get("target_url") or "",
    )
    if not target:
        return False
    if (
        status.get("state") == "failure"
        and target[2]
        and status.get("description") == f"{LABEL} CI dispatch rejected (request {target[1]}-{target[2]})"
    ):
        # Late completions cannot replace a rejected request. A later manual
        # run may claim the context after its own admission succeeds.
        return not run.get("created_at") or run["created_at"] <= status["created_at"]
    return newer_bound_run(repo, head, run, int(target[1]), int(target[2]) if target[2] else None)


def newer_bound_run(repo: str, head: str, run: dict[str, Any], owner_id: int, attempt: int | None) -> bool:
    """Compare a published owner with the candidate using trusted Actions metadata."""
    candidate_path = f"repos/{repo}/actions/runs/{owner_id}"
    same_run = owner_id == run["id"]
    if same_run:
        if attempt is None or attempt <= run["run_attempt"]:
            return False
        # A delayed event can predate a completed native rerun. Verify the
        # exact published attempt independently of the failed live-run lookup;
        # the status URL alone cannot establish a newer trusted writer.
        candidate_path += f"/attempts/{attempt}"
    candidate = api(candidate_path)
    if same_run and (
        candidate.get("run_attempt") != attempt
        or candidate.get("run_number") != run["run_number"]
        or candidate.get("display_title") != run["display_title"]
        or candidate.get("path") != run["path"]
        or candidate.get("repository", {}).get("full_name") != repo
        or candidate.get("repository", {}).get("id") != run["repository"]["id"]
        or candidate.get("head_repository", {}).get("id") != run["repository"]["id"]
    ):
        return False
    match = FULL_TITLE.fullmatch(candidate.get("display_title", ""))
    if not (
        match
        and candidate.get("id") == owner_id
        and match[2] == head
        and candidate.get("path") in FULL_WORKFLOWS
        and candidate.get("repository", {}).get("full_name") == repo
        and candidate.get("repository", {}).get("id") == run["repository"]["id"]
        and candidate.get("head_repository", {}).get("id") == run["repository"]["id"]
        and candidate["event"] == "workflow_dispatch"
        and candidate["head_branch"] == "main"
        and (same_run or newer_run(candidate, run))
    ):
        return False
    # Same-workflow ownership remains verifiable from the trusted source even
    # when the workflow lookup itself is the API call that failed publication.
    if candidate["path"] == run["path"]:
        return candidate["workflow_id"] == run["workflow_id"]
    full_workflow(repo, candidate)
    return True


def output(values: dict[str, str]) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        for key, value in values.items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"Multiline output is not allowed: {key}")
            stream.write(f"{key}={value}\n")


def sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Expected a full lowercase commit SHA")
    return value


def pull(repo: str, number: int) -> dict[str, Any]:
    pr = api(f"repos/{repo}/pulls/{number}")
    if (
        pr["state"] != "open"
        or pr["base"]["ref"] != "main"
        or pr["base"]["repo"]["full_name"] != repo
        or not pr["head"]["repo"]
    ):
        raise ValueError("CI commands require an open PR targeting this repository's main branch")
    return pr


def current_base(repo: str) -> str:
    """Read the live target ref; a PR's base.sha can lag behind main indefinitely."""
    ref = api(f"repos/{repo}/git/ref/heads/main")
    if ref.get("ref") != "refs/heads/main" or ref.get("object", {}).get("type") != "commit":
        raise ValueError("Expected main to resolve to a commit")
    return sha(ref["object"]["sha"])


def verify_merge(repo: str, pr: dict[str, Any], head: str, base: str | None, merge: str) -> str:
    """Select an eligible merge base, or verify an already pinned one."""
    for value in (head, merge):
        sha(value)
    if base is not None:
        sha(base)
    if pr["head"]["sha"] != head:
        raise ValueError(f"PR changed; post /run {COMMAND} again for the new revision")
    if pr.get("mergeable") is False:
        raise ValueError(f"PR has merge conflicts; rebase and post /run {COMMAND} again")
    if pr.get("mergeable") is not True:
        raise MergePendingError("GitHub has not confirmed PR mergeability yet")
    if pr.get("merge_commit_sha") != merge:
        raise ValueError(f"merge_sha is not the PR's current test merge; post /run {COMMAND} again")
    commit = api(f"repos/{repo}/git/commits/{merge}")
    parents = [parent["sha"] for parent in commit["parents"]]
    if len(parents) != 2 or parents[1] != head or (base is not None and parents[0] != base):
        raise MergePendingError(f"Test merge {merge} has parents {parents}; expected base {base} and head {head}")
    tested_base = sha(parents[0])
    return tested_base


def unfinished_request_exists(repo: str, title: str, start: datetime, end: datetime) -> bool:
    """Scan status-independent time ranges; split ranges at the API search cap."""
    if start > end:
        raise ValueError("PR creation time is later than the duplicate-check cutoff")
    windows = [(start, end)]
    while windows:
        lower, upper = windows.pop()
        created = f"{lower:%Y-%m-%dT%H:%M:%SZ}..{upper:%Y-%m-%dT%H:%M:%SZ}"
        path = f"repos/{repo}/actions/runs?event=workflow_dispatch&branch=main&created={created}&per_page=100"
        for page in range(1, 11):
            runs = api(f"{path}&page={page}")["workflow_runs"]
            if any(
                re.sub(r" request:[1-9][0-9]*-[1-9][0-9]*$", "", run.get("display_title") or "") == title
                and run.get("head_branch") == "main"
                and run.get("event") == "workflow_dispatch"
                and run.get("path") in FULL_WORKFLOWS
                and run["status"] in UNFINISHED
                and run_admitted(repo, run)
                for run in runs
            ):
                return True
            if len(runs) < 100:
                break
        else:
            # Never treat page 11 as evidence of completeness: filtered queries
            # stop at 1,000. Creation time is immutable across status transitions
            # and native reruns, so disjoint subranges preserve every candidate.
            if lower == upper:
                raise ValueError("Too many CI requests in one second; cannot verify duplicates")
            middle = lower + timedelta(seconds=int((upper - lower).total_seconds()) // 2)
            windows.extend(((lower, middle), (middle + timedelta(seconds=1), upper)))
    return False


def effective_jobs(repo: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Overlay attempts by job name, preserving dependencies omitted by a rerun."""
    attempt = run["run_attempt"]
    if type(attempt) is not int or not 1 <= attempt <= 100:
        raise ValueError("Cannot reconstruct CI jobs: invalid or excessive attempt count")
    latest: dict[str, dict[str, Any]] = {}
    for number in range(1, attempt + 1):
        jobs = pages(f"repos/{repo}/actions/runs/{run['id']}/attempts/{number}/jobs", "jobs")
        names = [job["name"] for job in jobs]
        if len(set(names)) != len(names):
            raise ValueError("CI job names must be unique within an attempt")
        latest.update({job["name"]: job for job in jobs})
    return list(latest.values())


def admission_succeeded(jobs: list[dict[str, Any]]) -> bool:
    """Only a successful authorization step can admit a new status publisher."""
    return any(
        job["name"] == "prepare"
        and any(
            step["name"] == f"Authorize {LABEL} dispatch" and step.get("conclusion") == "success"
            for step in job.get("steps", [])
        )
        for job in jobs
    )


def run_admitted(repo: str, run: dict[str, Any]) -> bool:
    return admission_succeeded(effective_jobs(repo, run))


def bound_to_run(repo: str, head: str, run: dict[str, Any]) -> bool:
    """Only the already bound run may close its own status on a metadata or startup failure."""
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    status = next((item for item in statuses if item["context"] == STATUS_CONTEXT), {})
    url = f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/"
    attempt = re.fullmatch(re.escape(url) + r"([1-9][0-9]*)", status.get("target_url") or "")
    return bool(attempt and int(attempt[1]) <= run["run_attempt"])


def already_running_or_passed(repo: str, pr: dict[str, Any], base: str, recover: str | None = None) -> bool:
    """Honor a verified bound run before consulting eventually indexed history."""
    statuses = pages(f"repos/{repo}/commits/{pr['head']['sha']}/status", "statuses")
    status = next((item for item in statuses if item["context"] == STATUS_CONTEXT), {})
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)/attempts/([1-9][0-9]*)",
        status.get("target_url") or "",
    )
    marker = PENDING_REQUEST.fullmatch(status.get("description") or "")
    pending = (
        status.get("state") == "pending"
        and marker is not None
        and marker[2] == base
        and status.get("target_url") == f"https://github.com/{repo}/pull/{pr['number']}"
    )
    if recover and not (pending and marker and marker[1] == recover):
        raise ValueError(f"Request {recover} is no longer the pending request for this PR and base.")
    if pending and marker:
        title = f"CI {COMMAND} PR #{pr['number']} @{pr['head']['sha']} base:{base} request:{marker[1]}"
        run = find_dispatched_run(repo, title, status["created_at"])
        if run is None:
            if recover:
                if command_attempt(repo, recover).get("status") != "completed":
                    raise ValueError(f"Wait for command request {recover} to finish before recovery.")
                return False
            raise ValueError(
                f"Request {marker[1]} is awaiting confirmation. After its command finishes, "
                f"post /run {COMMAND} recover {marker[1]} to recover the same revision."
            )
    elif target:
        run = api(f"repos/{repo}/actions/runs/{target[1]}")
    else:
        return False
    match = FULL_TITLE.fullmatch(run.get("display_title") or "")
    if (
        (target and run.get("id") != int(target[1]))
        or not match
        or int(match[1]) != pr["number"]
        or match[2] != pr["head"]["sha"]
        or run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or run.get("path") not in FULL_WORKFLOWS
        or run.get("repository", {}).get("full_name") != repo
        or run.get("repository", {}).get("id") != pr["base"]["repo"]["id"]
        or run.get("head_repository", {}).get("id") != pr["base"]["repo"]["id"]
        or type(run.get("run_attempt")) is not int
        or (target and run["run_attempt"] < int(target[2]))
    ):
        return False
    try:
        full_workflow(repo, run)
    except UntrustedRunError:
        return False
    if match[3] != base:
        return False
    if run.get("status") in UNFINISHED:
        # The binding is available before run-list indexing. A native rerun may
        # also have advanced beyond the attempt recorded in the status URL.
        return True
    return completed_run_passed(repo, run)


def completed_run_passed(repo: str, run: dict[str, Any]) -> bool:
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        return False
    jobs = pages(f"repos/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs", "jobs")
    finalizers = [job for job in jobs if job["name"] == CONFIG["result_job"]]
    return len(finalizers) == 1 and finalizers[0]["conclusion"] == "success"


def is_full_command(event: dict[str, Any]) -> bool:
    return (
        event.get("action") == "created"
        and "pull_request" in event.get("issue", {})
        and COMMENT.fullmatch(event.get("comment", {}).get("body", "").strip()) is not None
    )


def authorize(repo: str, actor: str) -> None:
    permission = api(f"repos/{repo}/collaborators/{actor}/permission")
    if permission.get("permission") != "admin" and permission.get("role_name") != "maintain":
        raise ValueError(f"{LABEL} commands require maintain or admin repository permission")


def validated_request(repo: str, event: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    if not is_full_command(event):
        return None
    if os.environ.get("GITHUB_RUN_ATTEMPT", "1") != "1":
        raise ValueError("Post a new command instead of re-running comment admission")
    authorize(repo, event["comment"]["user"]["login"])
    # Keep the first authorized head/base
    # fixed while GitHub refreshes its synthetic merge; never authorize a push
    # that arrives during this wait or while joining the writer queue.
    number = int(event["issue"]["number"])
    deadline = time.monotonic() + MERGE_WAIT_SECONDS
    pr = pull(repo, number)
    head, base = pr["head"]["sha"], current_base(repo)
    observed = "GitHub has not supplied a test merge"
    while True:
        if pr["head"]["sha"] != head or current_base(repo) != base:
            raise ValueError(
                f"PR head or base changed while waiting; wait for the matching merge and post /run {COMMAND} again"
            )
        if pr.get("mergeable") is False:
            raise ValueError(
                f"PR has merge conflicts; update the branch, wait for the matching merge and post /run {COMMAND} again"
            )
        if pr.get("mergeable") is True and pr.get("merge_commit_sha"):
            try:
                verify_merge(repo, pr, head, base, pr["merge_commit_sha"])
                return pr, base
            except MergePendingError as error:
                # Retry an absent or inconsistent merge for the pinned head
                # and live main base; neither revision may move during admission.
                observed = str(error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(
                f"GitHub did not supply a matching test merge within 60 seconds for base {base} and head {head}. "
                f"{observed}. Update the PR branch with the latest main and post /run {COMMAND} again."
            )
        report("Waiting for GitHub to refresh this PR's test merge.")
        time.sleep(min(MERGE_POLL_SECONDS, remaining))
        pr = pull(repo, number)


def command_feedback(repo: str, event: dict[str, Any]) -> None:
    """Report command failures from a separate job with comment-only writes."""
    if not is_full_command(event):
        return
    number = int(event["issue"]["number"])
    run_id, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    if not all(re.fullmatch(r"[1-9][0-9]*", value) for value in (run_id, attempt)):
        raise ValueError("Expected positive command run and attempt IDs")
    marker = f"<!-- ci-command-feedback:{run_id}:{attempt} -->"
    comments = pages(f"repos/{repo}/issues/{number}/comments")
    if any(
        item.get("user", {}).get("login") == "github-actions[bot]" and marker in item.get("body", "")
        for item in comments
    ):
        return
    # Checkout failures and runner failures may produce no script output.
    reason = json.loads(
        os.environ.get("CI_COMMAND_ERROR") or '"Command validation or dispatch failed; see the logs for details."'
    )
    if not isinstance(reason, str):
        raise ValueError("Expected a command failure message")
    url = f"https://github.com/{repo}/actions/runs/{run_id}/attempts/{attempt}"
    api(
        f"repos/{repo}/issues/{number}/comments",
        {
            "body": f"{marker}\nYour `/run {COMMAND}` request could not be completed.\n\n"
            f"<pre>{escape(reason[:2000])}</pre>\n\n[CI Command logs]({url}). "
            "Check whether a run was already created before retrying."
        },
    )


def command_route(repo: str, event: dict[str, Any]) -> None:
    """Validate the PR revision before joining the shared writer queue."""
    snapshot = validated_request(repo, event)
    if snapshot is not None:
        pr, base = snapshot
        head = pr["head"]["sha"]
        output(
            {
                "key": f"{COMMAND}-{head}",
                "command": COMMAND,
                "head": head,
                "base": base,
                "merge": pr["merge_commit_sha"],
            }
        )


def record_dispatch_rejection(repo: str, head: str, request_id: str, marker: dict[str, str]) -> None:
    """Close a rejected request only while its pending marker owns the context."""
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    owner = next((item for item in statuses if item["context"] == STATUS_CONTEXT), {})
    if all(owner.get(k) == v for k, v in marker.items()):
        run, attempt = request_id.split("-")
        api(
            f"repos/{repo}/statuses/{head}",
            {
                "context": STATUS_CONTEXT,
                "state": "failure",
                "description": f"{LABEL} CI dispatch rejected (request {request_id})",
                "target_url": f"https://github.com/{repo}/actions/runs/{run}/attempts/{attempt}",
            },
        )


def find_dispatched_run(repo: str, request_title: str, since: str) -> dict[str, Any] | None:
    # Never repeat an ambiguous POST. Look for this exact request; if the
    # index still lags, its publisher can reconcile the same marker later.
    workflow_path = f"repos/{repo}/actions/workflows/{CONFIG['workflow']}"
    runs = pages(f"{workflow_path}/runs?event=workflow_dispatch&branch=main&created=>={since}", "workflow_runs")
    for run in runs:
        if (
            run.get("path") == WORKFLOW
            and run.get("display_title") == request_title
            and run.get("actor", {}).get("login") == "github-actions[bot]"
            and type(run.get("id")) is int
            and run["id"] > 0
        ):
            full_workflow(repo, run)
            return run
    return None


def dispatch(repo: str, event: dict[str, Any]) -> None:
    snapshot = validated_request(repo, event)
    if snapshot is None:
        return
    pr, base = snapshot
    number = pr["number"]
    head, merge = pr["head"]["sha"], pr["merge_commit_sha"]
    routed = (os.environ.get("CI_ROUTED_HEAD"), os.environ.get("CI_ROUTED_BASE"), os.environ.get("CI_ROUTED_MERGE"))
    if (head, base, merge) != routed:
        raise ValueError(f"PR snapshot changed after queue admission; post /run {COMMAND} again")
    comment = COMMENT.fullmatch(event["comment"]["body"].strip())
    assert comment is not None
    if already_running_or_passed(repo, pr, base, comment[1]):
        report(f"{LABEL} CI is already queued, running, or passed for this PR revision; keeping the existing result.")
        return
    title = f"CI {COMMAND} PR #{number} @{head} base:{base}"
    # A full request cannot predate its PR. Fix the upper bound for pagination;
    # never filter by mutable run status, which can move between queries.
    created = datetime.strptime(pr["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    cutoff = datetime.now(timezone.utc).replace(microsecond=0)
    if unfinished_request_exists(repo, title, created, cutoff):
        report(f"{LABEL} CI for PR #{number} at {head} is already queued or running.")
        return
    # The history scan can overlap a push. Recheck the admitted snapshot
    # immediately before publishing the request and dispatching.
    if current_base(repo) != base:
        raise ValueError(f"Base changed before dispatch; post /run {COMMAND} again")
    verify_merge(repo, pull(repo, number), head, base, merge)
    request_id = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", request_id):
        raise ValueError("Expected positive command run and attempt IDs")
    status_path = f"repos/{repo}/statuses/{head}"
    marker = {
        "context": STATUS_CONTEXT,
        "state": "pending",
        "description": f"{LABEL} CI requested (request {request_id}) base:{base}",
        "target_url": f"https://github.com/{repo}/pull/{number}",
    }
    api(status_path, marker)
    inputs = {
        "pr_number": str(number),
        "head_sha": head,
        "base_sha": base,
        "merge_sha": merge,
        "request_id": request_id,
    }
    workflow_path = f"repos/{repo}/actions/workflows/{CONFIG['workflow']}"
    try:
        response = api(f"{workflow_path}/dispatches", {"ref": "main", "return_run_details": True, "inputs": inputs})
        run_id = response.get("workflow_run_id") if isinstance(response, dict) else None
    except subprocess.CalledProcessError as error:
        # gh --include exposes GitHub's HTTP status on stdout. A transport
        # failure or server error may follow an accepted POST.
        status_line = re.match(r"HTTP/\S+ (4[0-9]{2})\b", error.stdout or "")
        if status_line and status_line[1] != "408":
            record_dispatch_rejection(repo, head, request_id, marker)
            raise
        run_id = None
    except json.JSONDecodeError:
        run_id = None
    if type(run_id) is not int or run_id <= 0:
        recovered = find_dispatched_run(repo, f"{title} request:{request_id}", cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if not recovered or not run_admitted(repo, recovered):
            raise ValueError("Dispatch outcome is unknown; an accepted run can recover its status")
        run_id = recovered["id"]
    # Bind ownership before releasing the shared queue, even if run-history
    # searches have not indexed the new run yet. If this fails, the request ID
    # lets this run's publisher recover the marker while excluding older runs.
    bind_dispatch(repo, head, run_id)
    # A GITHUB_TOKEN dispatch does not reliably emit downstream workflow_run
    # events. Start the observer explicitly, after binding this run's ownership.
    api(
        f"repos/{repo}/actions/workflows/{CONFIG['progress_workflow']}/dispatches",
        {"ref": "main", "inputs": {"run_id": str(run_id), "command": COMMAND}},
    )
    report(f"Requested {LABEL} CI for PR #{number} at {head}; tested base {base}; test merge {merge}.")


def bind_dispatch(repo: str, head: str, run_id: int) -> None:
    api(
        f"repos/{repo}/statuses/{head}",
        {
            "context": STATUS_CONTEXT,
            "state": "pending",
            "description": f"{LABEL} CI dispatched; waiting for results",
            "target_url": f"https://github.com/{repo}/actions/runs/{run_id}/attempts/1",
        },
    )


def claim_dispatch(repo: str, inputs: dict[str, Any]) -> None:
    """A queued child and a replacement must serialize with the comment dispatcher before hardware."""
    head = sha(inputs["head_sha"])
    run_id = int(os.environ["GITHUB_RUN_ID"])
    target = f"https://github.com/{repo}/actions/runs/{run_id}/attempts/1"
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    owner = next((item for item in statuses if item["context"] == STATUS_CONTEXT), {})
    if owner.get("target_url") == target:
        return
    marker = PENDING_REQUEST.fullmatch(owner.get("description") or "")
    if (
        owner.get("state") == "pending"
        and owner.get("target_url") == f"https://github.com/{repo}/pull/{inputs['pr_number']}"
        and marker
        and (marker[1], marker[2]) == (inputs["request_id"], inputs["base_sha"])
    ):
        bind_dispatch(repo, head, run_id)
        return
    # A later command may own the visible status by the time a bound run starts or reruns.
    history = pages(f"repos/{repo}/commits/{head}/statuses")
    if not any(
        item["context"] == STATUS_CONTEXT
        and item.get("target_url") == target
        and item.get("creator", {}).get("login") == "github-actions[bot]"
        and item.get("description") == f"{LABEL} CI dispatched; waiting for results"
        for item in history
    ):
        raise UntrustedRunError("Command request was superseded before this run acquired hardware")


def command_attempt(repo: str, request_id: str) -> dict[str, Any]:
    request = re.fullmatch(r"([1-9][0-9]*)-([1-9][0-9]*)", request_id)
    if request is None:
        raise ValueError("Invalid command request ID")
    parent = api(f"repos/{repo}/actions/runs/{request[1]}/attempts/{request[2]}")
    workflow = api(f"repos/{repo}/actions/workflows/{CONFIG['command_workflow']}")
    if (
        parent.get("id") != int(request[1])
        or parent.get("run_attempt") != int(request[2])
        or parent.get("path") != f".github/workflows/{CONFIG['command_workflow']}"
        or parent.get("workflow_id") != workflow["id"]
        or parent.get("event") != "issue_comment"
        or parent.get("head_branch") != "main"
        or parent["repository"]["full_name"] != repo
        or parent["repository"]["id"] != parent["head_repository"]["id"]
    ):
        raise UntrustedRunError(f"Untrusted {LABEL} command dispatcher")
    return parent


def authorize_dispatch(repo: str, event: dict[str, Any]) -> None:
    inputs = event.get("inputs") or {}
    if os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError(f"{LABEL} CI must use workflow_dispatch on main")
    number = str(inputs.get("pr_number", ""))
    if not re.fullmatch(r"[1-9][0-9]*", number):
        raise ValueError("Expected a positive PR number")
    sender = event.get("sender", {}).get("login", "")
    request_id = inputs.get("request_id", "")
    if sender == "github-actions[bot]" and not request_id:
        raise UntrustedRunError(f"{LABEL} automation requires an authorized command request")
    if request_id:
        parent = command_attempt(repo, request_id)
        authorize(repo, parent["actor"]["login"])
        jobs = pages(f"repos/{repo}/actions/runs/{parent['id']}/attempts/{parent['run_attempt']}/jobs", "jobs")
        expected = f"Dispatch {COMMAND} PR #{number} @{inputs['head_sha']}"
        if not any(job["name"] == "route" and job.get("conclusion") == "success" for job in jobs) or not any(
            job["name"] == expected and job.get("conclusion") not in {"skipped", "cancelled"} for job in jobs
        ):
            raise UntrustedRunError("Command did not admit this PR head")
    if sender != "github-actions[bot]" or not request_id:
        authorize(repo, sender)
    if request_id:
        claim_dispatch(repo, inputs)


def prepare(repo: str, event: dict[str, Any]) -> None:
    inputs = event["inputs"]
    pr = pull(repo, int(inputs["pr_number"]))
    verify_merge(repo, pr, inputs["head_sha"], inputs["base_sha"], inputs["merge_sha"])
    output({"checkout_sha": inputs["merge_sha"]})
    report(f"PR head: {inputs['head_sha']}\nBase: {inputs['base_sha']}\nTested merge: {inputs['merge_sha']}")


def aggregate(needs: dict[str, Any]) -> None:
    """Require successful preparation and all suites registered for this command."""
    if set(needs) != REQUIRED:
        raise ValueError(f"{LABEL} dependency set changed: expected {sorted(REQUIRED)}, got {sorted(needs)}")
    failed = [name for name in REQUIRED if needs[name]["result"] != "success"]
    if failed:
        raise ValueError(f"{LABEL} CI did not pass required jobs: {', '.join(sorted(failed))}")
    report(f"All required {LABEL} CI jobs passed.")


def verified_event_run(repo: str, event: dict[str, Any], *, require_title: bool = True) -> dict[str, Any]:
    """Validate event provenance for routing or invalidation, never to pass a gate."""
    try:
        run, workflow, repository = event["workflow_run"], event["workflow"], event["repository"]
        if (
            event["action"] not in {"requested", "in_progress", "completed"}
            or workflow["path"] not in FULL_WORKFLOWS
            or workflow["id"] != run["workflow_id"]
            or run["path"] != workflow["path"]
            or run["event"] != "workflow_dispatch"
            or run["head_branch"] != "main"
            or repository["full_name"] != repo
            or run["repository"]["full_name"] != repo
            or run["repository"]["id"] != repository["id"]
            or run["head_repository"]["id"] != repository["id"]
            or (require_title and not FULL_TITLE.fullmatch(run.get("display_title", "")))
            or any(
                type(run[key]) is not int or run[key] <= 0 for key in ("id", "workflow_id", "run_number", "run_attempt")
            )
            or type(repository["id"]) is not int
            or repository["id"] <= 0
        ):
            raise UntrustedRunError("Cannot validate workflow_run event provenance")
    except (KeyError, TypeError):
        raise UntrustedRunError("Incomplete workflow_run event provenance") from None
    return run


def resolved_event(repo: str, event: dict[str, Any], *, allow_failure_route: bool = False) -> dict[str, Any] | None:
    """Resolve routing metadata from REST, not the webhook's display title."""
    routing_failed = False
    if "workflow_run" not in event:
        if (
            os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
        ):
            raise UntrustedRunError("Status reconciliation must run from main")
        run_id = (event.get("inputs") or {}).get("run_id", "")
        if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]*", run_id):
            raise ValueError("Expected a positive workflow run ID")
        run = api(f"repos/{repo}/actions/runs/{run_id}")
        if run["id"] != int(run_id):
            raise UntrustedRunError("Unexpected reconciliation run ID")
        workflow = full_workflow(repo, run)
        event = {
            "action": "completed",
            "repository": run["repository"],
            "workflow": workflow,
            "workflow_run": run,
        }
        verified_event_run(repo, event)
    else:
        source = verified_event_run(repo, event, require_title=False)
        # Resolve the event's exact attempt. A delayed event must not select a
        # later attempt for progress; the status writer separately reads live state.
        try:
            run = api(f"repos/{repo}/actions/runs/{source['id']}/attempts/{source['run_attempt']}")
        except subprocess.CalledProcessError:
            if not allow_failure_route:
                raise
            # Event provenance and a complete PR title can identify which old
            # gate to invalidate, but can never establish a successful result.
            run = verified_event_run(repo, event)
            routing_failed = True
            report("Run lookup failed; routing the verified event for failure-only publication.")
        resolved = {**event, "workflow_run": run}
        verified_event_run(repo, resolved, require_title=False)
        for key in ("id", "workflow_id", "run_number", "run_attempt", "head_sha"):
            if run.get(key) != source.get(key):
                raise UntrustedRunError(f"Workflow event and API disagree on {key}")
        if not FULL_TITLE.fullmatch(run.get("display_title", "")):
            report("Ignoring a main CI run without PR command inputs.")
            return None
        event = resolved
    # Pass only routing identity between trusted jobs. Do not carry commit
    # messages or other bulky repository content in Actions job outputs.
    repository = {key: run["repository"][key] for key in ("id", "full_name")}
    identity = {
        key: run[key]
        for key in (
            "id",
            "workflow_id",
            "run_number",
            "run_attempt",
            "path",
            "event",
            "head_branch",
            "display_title",
        )
    }
    # Retain original creation time for cross-workflow ordering even if a later
    # live lookup fails and publication has only this routed identity available.
    if "created_at" in run:
        identity["created_at"] = run["created_at"]
    identity.update(repository=repository, head_repository={"id": run["head_repository"]["id"]})
    return {
        "action": event["action"],
        "repository": repository,
        "workflow": {key: event["workflow"][key] for key in ("id", "path")},
        "workflow_run": identity,
        "routing_failed": routing_failed,
    }


def route(repo: str, event: dict[str, Any]) -> None:
    """Reject unrelated events before they can join the status writer queue."""
    routed = resolved_event(repo, event, allow_failure_route=True)
    if routed is None:
        return
    event = routed
    run = verified_event_run(repo, event)
    match = FULL_TITLE.fullmatch(run["display_title"])
    assert match is not None  # Already validated along with workflow identity.
    output({"key": f"{COMMAND}-{match[2]}", "event": json.dumps(event)})


def publication_run(repo: str, event: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Read the live attempt, or return verified identity that can only invalidate."""
    if routed := os.environ.get("CI_ROUTED_EVENT"):
        # Produced by the read-only router on a separate trusted runner. This
        # also preserves failure invalidation when the live API is unavailable.
        event = json.loads(routed)
        verified_event_run(repo, event)
        if event.get("routing_failed") is True:
            # Retain the failed event's attempt for newer-writer protection. A
            # delayed failed route cannot invalidate a later successful attempt.
            return event["workflow_run"], True
    # Success requires the live attempt: a delayed completion event may describe
    # a previous successful attempt while a native rerun is already in progress.
    try:
        return api(f"repos/{repo}/actions/runs/{int(event['workflow_run']['id'])}"), False
    except (ValueError, subprocess.CalledProcessError):
        return verified_event_run(repo, event), True


def publish(repo: str, event: dict[str, Any]) -> None:
    run, lookup_failed = publication_run(repo, event)
    match = FULL_TITLE.fullmatch(run.get("display_title", ""))
    if not match or run["event"] != "workflow_dispatch":
        return
    if (
        run["path"] not in FULL_WORKFLOWS
        or run["head_branch"] != "main"
        or run["repository"]["full_name"] != repo
        or run["head_repository"]["id"] != run["repository"]["id"]
    ):
        raise ValueError(f"{LABEL} CI result did not originate from the trusted workflow")
    number, head = int(match[1]), match[2]
    failure_reason = None
    # Live metadata or the validated event identifies the expected origin.
    # Lookup failures and obsolete PR revisions invalidate old green statuses;
    # untrusted workflow origins never write.
    try:
        if lookup_failed:
            raise ValueError("Cannot read the live CI attempt; event data cannot prove success")
        full_workflow(repo, run)
        if newer_status_exists(repo, number, head, run):
            report("Preserving a pending command or a verified newer CI writer.")
            return
        if not run_admitted(repo, run):
            if run["status"] != "completed":
                return
            raise ValueError(f"{LABEL} run ended before admission completed")
        pr = api(f"repos/{repo}/pulls/{number}")
        if (
            pr["state"] != "open"
            or pr["head"]["sha"] != head
            or pr["base"]["ref"] != "main"
            or pr["base"]["repo"]["full_name"] != repo
        ):
            # The PR may later return to this SHA (or reopen/retarget). Keep its
            # old success from surviving a failed rerun while it was ineligible.
            # Use the guarded invalidation path to preserve a verified newer writer.
            raise ValueError("PR no longer targets the tested revision")
        # New requests supersede old runs before their first event arrives.
        # Old native reruns cannot overwrite a newer request's status either.
        try:
            superseded = newer_request_exists(repo, number, head, run)
        except (ValueError, subprocess.CalledProcessError):
            report("Could not check for newer admitted requests; preserving the existing status.")
            return
        if superseded:
            report(f"Ignoring a superseded {LABEL} CI request.")
            return
        state = "pending"
        if run["status"] == "completed":
            # Use the current attempt's finalizer. Its needs includes successful
            # earlier jobs as well as rerun jobs; never count only the failed subset.
            state = "success" if completed_run_passed(repo, run) else "failure"
    except UntrustedRunError:
        raise
    except (ValueError, subprocess.CalledProcessError) as error:
        # An unavailable lookup cannot establish ownership of another run's status.
        # Let the workflow fail visibly if even the binding cannot be read.
        if not bound_to_run(repo, head, run):
            report(f"Preserving the existing {LABEL} status; this run could not establish ownership.")
            return
        if isinstance(error, ValueError):
            failure_reason = str(error)
            report(failure_reason)
        report(f"Cannot verify {LABEL} CI metadata; invalidating {STATUS_CONTEXT}. Post /run {COMMAND} again.")
        state = "failure"
    api(
        f"repos/{repo}/statuses/{head}",
        {
            "context": STATUS_CONTEXT,
            "state": state,
            "description": failure_reason[:140]
            if failure_reason
            else f"{LABEL} CI: {state} (attempt {run['run_attempt']})",
            "target_url": f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}",
        },
    )
    report(f"PR #{number} at {head}: {STATUS_CONTEXT} = {state}.")


def main() -> None:
    command = sys.argv[1]
    try:
        if command == "aggregate":
            aggregate(json.loads(os.environ["CI_NEEDS"]))
            return
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        repo = os.environ["GITHUB_REPOSITORY"]
        commands = {
            "command-route": command_route,
            "command-feedback": command_feedback,
            "dispatch": dispatch,
            "authorize-dispatch": authorize_dispatch,
            "prepare": prepare,
            "route": route,
            "publish": publish,
        }
        commands[command](repo, event)
    except (ValueError, subprocess.CalledProcessError) as error:
        detail = error.stderr or str(error) if isinstance(error, subprocess.CalledProcessError) else str(error)
        # GitHub errors may contain repository-controlled text. Escape markup,
        # redact the token, and indent log lines so they cannot be commands.
        for key in ("GH_TOKEN", "GITHUB_TOKEN"):
            if token := os.environ.get(key):
                detail = detail.replace(token, "[REDACTED]")
        if command in {"command-route", "dispatch"} and os.environ.get("GITHUB_OUTPUT"):
            # Only send a public error to the comment job; raw API stderr may
            # include repository-controlled text or authentication diagnostics.
            reason = (
                f"GitHub API validation or dispatch failed; check the logs and existing {LABEL} runs before retrying."
                if isinstance(error, subprocess.CalledProcessError)
                else detail
            )
            output({"command_error": json.dumps(reason)})
        print(f"{command} failed:\n" + "\n".join(f"  {line}" for line in detail.splitlines()))
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(summary).open("a") as stream:
                stream.write(f"{escape(command)} failed:<pre>{escape(detail)}</pre>\n")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
