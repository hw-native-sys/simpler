# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Authorize comment CI, pin test revisions, and publish a trusted aggregate status.

Only trusted steps run this helper. The publisher reads GitHub job metadata, never
PR files, caches or artifacts. Run titles carry routing data, not authorization:
workflow identity, event, default branch and the current PR are verified too.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any, NamedTuple

COMMAND = os.environ.get("CI_COMMAND", "a5")
CONFIG = json.loads((Path(__file__).parents[1] / "ci-commands.json").read_text())[COMMAND]
LABEL = CONFIG["label"]
STATUS_CONTEXT = CONFIG["status_context"]
REQUEST_ID = r"[1-9][0-9]*-[1-9][0-9]*"
COMMENT = re.compile(rf"(?:{'|'.join(map(re.escape, CONFIG['aliases']))})(?: (recover|abandon) ({REQUEST_ID}))?")
PENDING_REQUEST = re.compile(
    rf"{re.escape(LABEL)} CI requested \(request ({REQUEST_ID})\) base:([0-9a-f]{{40}}) ci:([1-9][0-9]*)"
)
WORKFLOW = f".github/workflows/{CONFIG['workflow']}"
FULL_WORKFLOWS = {WORKFLOW}
FULL_TITLE = re.compile(
    rf"CI {re.escape(COMMAND)} PR #([1-9][0-9]*) @([0-9a-f]{{40}}) base:([0-9a-f]{{40}}) ci:([1-9][0-9]*)"
    rf"(?: request:({REQUEST_ID}))?"
)
UNFINISHED = ("queued", "in_progress", "requested", "waiting", "pending")
REQUIRED = {"prepare", *CONFIG["jobs"]}
CI_WAIT_SECONDS = 60
CI_POLL_SECONDS = 5
MERGE_CHECK_DEPTH = 100
# Leave time for snapshot polling, API calls and feedback.
MERGE_CHECK_SECONDS = 180


class UntrustedRunError(ValueError):
    """Reject unrelated runs without granting them permission to write statuses."""


class MissingDetectorError(ValueError):
    """GitHub has not yet registered this run's change detector."""

    def __init__(self, run_id: int):
        super().__init__(f"PR CI run {run_id} is missing the change detector")
        self.run_id = run_id


def api(path: str, payload: dict[str, Any] | None = None, *, method: str = "POST", timeout: float = 20) -> Any:
    """Use gh's token handling and pass JSON through stdin, never the shell."""
    command = ["gh", "api", "-H", "X-GitHub-Api-Version: 2022-11-28", path]
    if payload is not None:
        command += ["--method", method, "--input", "-"]
    dispatch_post = payload is not None and path.endswith("/dispatches")
    if dispatch_post:
        command.append("--include")
    try:
        result = subprocess.run(
            command,
            input=json.dumps(payload) if payload is not None else None,
            text=True,
            capture_output=True,
            check=True,
            timeout=timeout if payload is None else None,
        )
    except subprocess.TimeoutExpired as error:
        raise subprocess.CalledProcessError(1, command, stderr="GitHub API timed out") from error
    body = result.stdout.partition("\n\n")[2] if dispatch_post else result.stdout
    return json.loads(body) if body.strip() else None


def pages(path: str, key: str | None = None, *, read: Callable | None = None) -> list[dict[str, Any]]:
    """Fail closed rather than silently accept a truncated set of jobs or runs."""
    result: list[dict[str, Any]] = []
    separator = "&" if "?" in path else "?"
    # Filtered workflow-run searches stop at 1,000 results on the API side.
    # Do not treat the empty page after that cap as proof of completeness.
    page_limit = 10 if key == "workflow_runs" else 100
    for page in range(1, page_limit + 1):
        response = (read or api)(f"{path}{separator}per_page=100&page={page}")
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


def command_status(repo: str, head: str) -> dict[str, Any]:
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    return next((item for item in statuses if item["context"] == STATUS_CONTEXT), {})


def closed_request(status: dict[str, Any], target: re.Match) -> bool:
    """A terminal command links to the dispatcher, not a hardware run."""
    return bool(
        status.get("state") == "failure"
        and target[2]
        and status.get("description")
        in {f"{LABEL} CI dispatch {reason} (request {target[1]}-{target[2]})" for reason in ("rejected", "abandoned")}
    )


def newer_status_exists(repo: str, number: int, head: str, run: dict[str, Any]) -> bool:
    """Preserve pending commands or newer writers without searching run history."""
    status = command_status(repo, head)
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
            return not (
                source
                and status["target_url"] == f"https://github.com/{repo}/pull/{number}"
                and (source[5], source[3], source[4]) == (marker[1], marker[2], marker[3])
            )
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)(?:/attempts/([1-9][0-9]*))?",
        status.get("target_url") or "",
    )
    if not target:
        return False
    if closed_request(status, target):
        # Late completions cannot replace a closed request. A later manual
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
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Expected a full lowercase commit SHA")
    return value


def pull(repo: str, number: int, *, read: Callable | None = None) -> dict[str, Any]:
    pr = (read or api)(f"repos/{repo}/pulls/{number}")
    if pr["state"] != "open":
        state = "merged" if pr.get("merged") else "closed"
        raise ValueError(f"PR #{number} is {state}. CI commands require an open PR.")
    if pr["base"]["ref"] != "main" or pr["base"]["repo"]["full_name"] != repo:
        raise ValueError(f"CI commands require an open PR targeting {repo}'s main branch")
    if not pr["head"]["repo"]:
        raise ValueError(f"PR #{number} has no source repository. CI commands require an open PR with a source.")
    return pr


def current_base(repo: str, *, read: Callable | None = None) -> str:
    """Read the live target ref; a PR's base.sha can lag behind main indefinitely."""
    ref = (read or api)(f"repos/{repo}/git/ref/heads/main")
    if ref.get("ref") != "refs/heads/main" or ref.get("object", {}).get("type") != "commit":
        raise ValueError("Expected main to resolve to a commit")
    return sha(ref["object"]["sha"])


class Snapshot(NamedTuple):
    """The exact merge used by one ordinary pull_request workflow run."""

    head: str
    base: str
    merge: str
    ci_run_id: str


def ci_source(pr: dict[str, Any], workflow_id: int, run: dict[str, Any]) -> bool:
    """Narrow to this head before considering incomplete GitHub metadata."""
    branch = pr["head"].get("ref")
    pulls = run.get("pull_requests") or []
    return (
        run.get("event") == "pull_request"
        and run.get("path") == ".github/workflows/ci.yml"
        and run.get("workflow_id") == workflow_id
        and (run.get("repository") or {}).get("id") == pr["base"]["repo"]["id"]
        and (run.get("head_repository") or {}).get("id") == pr["head"]["repo"]["id"]
        and run.get("head_sha") == pr["head"]["sha"]
        and (not branch or not run.get("head_branch") or run["head_branch"] == branch)
        and (not pulls or any(item.get("number") == pr["number"] for item in pulls))
    )


def ci_merge(repo: str, pr: dict[str, Any], run: dict[str, Any], expected: str | None = None) -> str | None:
    """For forks pull_requests may be empty. Require GitHub's exact reusable workflow ref."""
    ref = f"refs/pull/{pr['number']}/merge"
    local = [
        entry
        for entry in run.get("referenced_workflows") or []
        if entry.get("ref") == ref and entry.get("path", "").startswith(f"{repo}/.github/workflows/")
    ]
    if not local:
        if not run.get("referenced_workflows"):
            raise MissingDetectorError(run["id"])
        return None
    merge = sha(local[0]["sha"])
    if (expected and merge != expected) or any(entry.get("sha") != merge for entry in local):
        raise ValueError("Inconsistent merge revisions in PR CI metadata")
    detector = f"{repo}/.github/workflows/_detect-changes.yml@"
    paths = {entry["path"] for entry in local if entry["path"].startswith(detector)}
    if not paths:
        raise MissingDetectorError(run["id"])
    if paths != {f"{detector}{merge}"}:
        raise ValueError("Cannot verify the merge used by PR CI's change detector")
    return merge


def snapshot_time_left(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError(
            f"No matching PR CI snapshot within {CI_WAIT_SECONDS} seconds. Check CI approval and availability, "
            f"then post /run {COMMAND} again."
        )
    return remaining


def snapshot_read(path: str, deadline: float) -> Any:
    """Only snapshot discovery retries reads. Progress manages its own polling budget."""
    for attempt in range(2):
        try:
            result = api(path, timeout=min(20, snapshot_time_left(deadline)))
        except subprocess.CalledProcessError as error:
            remaining = snapshot_time_left(deadline)
            if attempt or re.search(r"HTTP 4[0-9]{2}", error.stderr or ""):
                raise
            time.sleep(min(1, remaining))
        else:
            snapshot_time_left(deadline)
            return result


def listed_ci_run(
    repo: str, pr: dict[str, Any], workflow_id: int, read: Callable, waiting_for: int | None
) -> dict[str, Any] | None:
    head = sha(pr["head"]["sha"])
    path = f"repos/{repo}/actions/workflows/ci.yml/runs?event=pull_request&head_sha={head}"
    runs = pages(path, "workflow_runs", read=read)
    for candidate in sorted(runs, key=lambda item: item["run_number"], reverse=True):
        if waiting_for is not None and candidate["id"] != waiting_for:
            continue
        # A fork run can have an empty pull_requests array even when its refs identify another PR.
        if ci_source(pr, workflow_id, candidate) and ci_merge(repo, pr, candidate):
            return candidate
        if waiting_for is not None:
            raise ValueError("Pending PR CI run does not match this repository, PR and head")
    return None


def ci_snapshot(
    repo: str, pr: dict[str, Any], run_id: str, *, listed: dict[str, Any] | None = None, read: Callable | None = None
) -> Snapshot:
    """Only attempt one can supply the merge, including for native reruns."""
    read = read or api
    head = sha(pr["head"]["sha"])
    workflow_id = listed["workflow_id"] if listed else read(f"repos/{repo}/actions/workflows/ci.yml")["id"]
    if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError("Invalid PR CI run ID")
    try:
        run = read(f"repos/{repo}/actions/runs/{run_id}/attempts/1")
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Cannot read the original PR CI run {run_id}. Check its availability and retry.") from error
    if run.get("id") != int(run_id) or run.get("run_attempt") != 1 or not ci_source(pr, workflow_id, run):
        raise ValueError("PR CI run does not match this repository, PR and head")
    expected = ci_merge(repo, pr, listed) if listed and listed["run_attempt"] == 1 else None
    merge = ci_merge(repo, pr, run, expected)
    if not merge:
        raise ValueError("PR CI run does not match this repository, PR and head")
    try:
        commit = read(f"repos/{repo}/git/commits/{merge}")
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Cannot read merge {merge} from PR CI run {run_id}. Check its availability and retry."
        ) from error
    parents = [parent["sha"] for parent in commit["parents"]]
    if commit.get("sha") != merge or len(parents) != 2 or parents[1] != head:
        raise ValueError(f"PR CI merge {merge} has unexpected parents for head {head}")
    return Snapshot(head, sha(parents[0]), merge, run_id)


def check_pr_head(pr: dict[str, Any], head: str) -> None:
    if pr["head"]["sha"] != head:
        raise ValueError(f"PR snapshot changed; post /run {COMMAND} again for the new revision")
    if pr.get("mergeable") is False:
        raise ValueError(
            f"GitHub reports merge conflicts. Resolve them and post /run {COMMAND} again. "
            "If already resolved, wait for GitHub to refresh the PR and retry."
        )


def fetch_merge_history(git: Callable, head: str, base: str, live: str, directory: str) -> None:
    """Deepen if truncation could hide a better merge base or the pinned parent."""
    args = ("origin", live, head)
    shallow = Path(directory, "shallow")
    for depth in (MERGE_CHECK_DEPTH, MERGE_CHECK_DEPTH * 10):
        git("fetch", "--no-tags", "--filter=blob:none", f"--depth={depth}", *args)
        if not shallow.exists():
            return
        common = git("merge-base", live, head, check=False)
        if common.returncode or git("merge-base", "--is-ancestor", base, live, check=False).returncode:
            continue
        # A shallow edge below a known common ancestor cannot affect the merge.
        ancestor = common.stdout.strip().decode()
        if all(
            git("merge-base", "--is-ancestor", edge, ancestor, check=False).returncode == 0
            for edge in shallow.read_text().splitlines()
        ):
            return
    git("fetch", "--no-tags", "--filter=blob:none", "--unshallow", *args)


def merge_conflicts(git: Callable, directory: Path, env: dict[str, str], live: str, head: str) -> bool:
    """Return conflicts only when Git produced a merge result, independent of message language."""
    usage = git("merge-tree", "-h", check=False)
    if b"--write-tree" in usage.stdout + usage.stderr:
        result = git("merge-tree", "--write-tree", "--no-messages", "-z", live, head, check=False)
        # Some Git versions also return 1 for an invalid object, without a tree.
        completed = bool(re.match(rb"[0-9a-f]{40}\x00", result.stdout))
    else:
        # Network1 uses Git 2.33, which supports ort but lacks merge-tree --write-tree.
        # Keep the index and any conflict files in disposable storage. Exclude all
        # ordinary files from checkout, including files changed only by the PR.
        work = directory / "scratch"
        work.mkdir()
        env.update(GIT_WORK_TREE=str(work), GIT_DIR=str(directory))
        (directory / "info").mkdir(exist_ok=True)
        (directory / "info" / "sparse-checkout").write_text("!/*\n")
        git("config", "core.sparseCheckout", "true")
        git("config", "user.name", "CI")
        git("config", "user.email", "ci@example.invalid")
        git("update-ref", "HEAD", live)
        git("read-tree", "-mu", live)
        result = git("merge", "--quiet", "--no-commit", "--no-ff", "--no-edit", "-s", "ort", head, check=False)
        completed = (directory / "MERGE_HEAD").is_file()
    if result.returncode == 1 and completed:
        return True
    result.check_returncode()
    return False


def check_live_merge(repo: str, head: str, base: str, live: str) -> None:
    """Check the live branch in disposable storage without executing any PR code."""
    if live == base:
        return  # This pair was already merged by GitHub or verified by prepare.
    # GitHub can report mergeable=true for an older main. Work in a fresh bare repo
    # and fetch file contents only as the merge needs them.
    # Never load hooks, custom merge drivers or filters from a runner's Git configuration.
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    command = ["git", "-c", "core.hooksPath=/dev/null"]
    if token := env.get("GH_TOKEN"):
        # Keep credentials out of argv, repository config and error output.
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["CI_GIT_AUTH"] = f"AUTHORIZATION: basic {auth}"
        command.append("--config-env=http.https://github.com/.extraheader=CI_GIT_AUTH")
    try:
        with tempfile.TemporaryDirectory() as directory:
            deadline = time.monotonic() + MERGE_CHECK_SECONDS

            def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, MERGE_CHECK_SECONDS)
                return subprocess.run(
                    [*command, *args],
                    env=env,
                    cwd=directory,
                    capture_output=True,
                    check=check,
                    timeout=min(90, remaining),
                )

            git("init", "--quiet", "--bare", "--template=")
            git("remote", "add", "origin", f"https://github.com/{repo}.git")
            fetch_merge_history(git, head, base, live, directory)
            git("cat-file", "-e", f"{base}^{{commit}}")
            ancestry = git("merge-base", "--is-ancestor", base, live, check=False)
            if ancestry.returncode == 1:
                raise ValueError("The verified base is no longer an ancestor of main. Check for a history rewrite.")
            ancestry.check_returncode()
            if merge_conflicts(git, Path(directory), env, live, head):
                raise ValueError(f"PR has merge conflicts with main {live}; resolve them and post /run {COMMAND} again")
    except (subprocess.SubprocessError, OSError) as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            detail = "Git timed out. Check connectivity to github.com and the runner proxy."
        elif isinstance(exc, subprocess.CalledProcessError) and "fetch" in exc.cmd:
            detail = "Git fetch failed. Check GitHub access, the proxy and availability of both commits."
        else:
            detail = "Check runner Git support (Git 2.33+ with ort) and repository access."
        raise ValueError(f"Could not verify mergeability against main {live}. {detail}") from exc


def verify_snapshot(repo: str, pr: dict[str, Any], snapshot: Snapshot) -> None:
    check_pr_head(pr, snapshot.head)
    if ci_snapshot(repo, pr, snapshot.ci_run_id) != snapshot:
        raise ValueError("Requested revision differs from the original PR CI merge or its parents")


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
    status = command_status(repo, head)
    url = f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/"
    attempt = re.fullmatch(re.escape(url) + r"([1-9][0-9]*)", status.get("target_url") or "")
    return bool(attempt and int(attempt[1]) <= run["run_attempt"])


def pending_request(repo: str, pr: dict[str, Any], status: dict[str, Any]) -> re.Match | None:
    if status.get("state") != "pending" or status.get("target_url") != f"https://github.com/{repo}/pull/{pr['number']}":
        return None
    return PENDING_REQUEST.fullmatch(status.get("description") or "")


def pending_run(repo: str, pr: dict[str, Any], marker: re.Match, since: str) -> dict[str, Any] | None:
    request, base, ci_run_id = marker.groups()
    title = f"CI {COMMAND} PR #{pr['number']} @{pr['head']['sha']} base:{base} ci:{ci_run_id} request:{request}"
    return find_dispatched_run(repo, title, since)


def already_running_or_passed(
    repo: str, pr: dict[str, Any], base: str, ci_run_id: str, recover: str | None = None
) -> bool:
    """Honor a verified bound run before consulting eventually indexed history."""
    status = command_status(repo, pr["head"]["sha"])
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)/attempts/([1-9][0-9]*)",
        status.get("target_url") or "",
    )
    marker = pending_request(repo, pr, status)
    if recover and not (marker and marker.groups() == (recover, base, ci_run_id)):
        raise ValueError(f"Request {recover} is no longer the pending request for this PR and base.")
    if marker:
        # A newer automatic CI run cannot confirm or replace an unbound dispatch.
        request, original_base, original_ci = marker.groups()
        run = pending_run(repo, pr, marker, status["created_at"])
        if run is None:
            if recover:
                if command_attempt(repo, recover).get("status") != "completed":
                    raise ValueError(f"Wait for command request {recover} to finish before recovery.")
                return False
            raise ValueError(
                f"Request {request} is awaiting confirmation. After its command finishes, "
                f"post /run {COMMAND} recover {request} to recover the same revision. "
                f"If that revision is unavailable, post /run {COMMAND} abandon {request} to close the request."
            )
        if (original_base, original_ci) != (base, ci_run_id) and run.get("status") != "completed":
            raise ValueError(f"Wait for request {request} to bind its original CI snapshot before requesting another.")
    elif target and not closed_request(status, target):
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
    if match[3] != base or match[4] != ci_run_id:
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


def validated_request(repo: str, event: dict[str, Any]) -> dict[str, Any] | None:
    if not is_full_command(event):
        return None
    if os.environ.get("GITHUB_RUN_ATTEMPT", "1") != "1":
        raise ValueError("Post a new command instead of re-running comment admission")
    authorize(repo, event["comment"]["user"]["login"])
    return pull(repo, int(event["issue"]["number"]))


def select_snapshot(repo: str, pr: dict[str, Any], recover: str | None) -> Snapshot:
    head = pr["head"]["sha"]
    check_pr_head(pr, head)
    if recover:
        marker = pending_request(repo, pr, command_status(repo, head))
        if not marker or marker[1] != recover:
            raise ValueError(f"Request {recover} is no longer the pending request for this PR")
        return ci_snapshot(repo, pr, marker[3])

    deadline = time.monotonic() + CI_WAIT_SECONDS

    def read(path: str) -> Any:
        return snapshot_read(path, deadline)

    workflow = read(f"repos/{repo}/actions/workflows/ci.yml")
    candidate = None
    waiting_for = None
    while True:
        try:
            if candidate is None:
                candidate = listed_ci_run(repo, pr, workflow["id"], read, waiting_for)
            if candidate:
                return ci_snapshot(repo, pr, str(candidate["id"]), listed=candidate, read=read)
        except MissingDetectorError as error:
            # A temporarily absent candidate cannot authorize an older base.
            waiting_for = error.run_id
        report(f"Waiting for PR CI to register the merge for {head}.")
        time.sleep(min(CI_POLL_SECONDS, snapshot_time_left(deadline)))
        pr = pull(repo, pr["number"], read=read)
        check_pr_head(pr, head)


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
    pr = validated_request(repo, event)
    if pr is None:
        return
    comment = COMMENT.fullmatch(event["comment"]["body"].strip())
    assert comment is not None
    if comment[1] == "abandon":
        head = sha(pr["head"]["sha"])
        output({"key": f"{COMMAND}-{head}", "command": COMMAND, "head": head})
        return
    snapshot = select_snapshot(repo, pr, comment[2])
    live = current_base(repo)
    check_live_merge(repo, snapshot.head, snapshot.base, live)
    check_pr_head(pull(repo, pr["number"]), snapshot.head)
    output({"key": f"{COMMAND}-{snapshot.head}", "command": COMMAND, "checked_main": live, **snapshot._asdict()})


def close_request(repo: str, head: str, request_id: str, marker: dict[str, Any], reason: str) -> bool:
    """Only the current unbound marker can transition to a terminal failure."""
    owner = command_status(repo, head)
    if not all(owner.get(k) == v for k, v in marker.items()):
        return False
    run, attempt = request_id.split("-")
    api(
        f"repos/{repo}/statuses/{head}",
        {
            "context": STATUS_CONTEXT,
            "state": "failure",
            "description": f"{LABEL} CI dispatch {reason} (request {request_id})",
            "target_url": f"https://github.com/{repo}/actions/runs/{run}/attempts/{attempt}",
        },
    )
    return True


def abandon_request(repo: str, pr: dict[str, Any], request_id: str) -> None:
    """Retire an unbound request in the writer queue without needing its CI snapshot."""
    head = pr["head"]["sha"]
    if head != os.environ["CI_ROUTED_HEAD"]:
        raise ValueError("PR head changed while waiting to abandon the request")
    status = command_status(repo, head)
    marker = pending_request(repo, pr, status)
    if not marker or marker[1] != request_id:
        raise ValueError(f"Request {request_id} is no longer the pending request for this PR")
    if command_attempt(repo, request_id).get("status") != "completed":
        raise ValueError(f"Wait for command request {request_id} to finish before abandoning it.")
    if run := pending_run(repo, pr, marker, status["created_at"]):
        raise ValueError(f"Request {request_id} already has hardware run {run['id']}. Check that run instead.")
    if not close_request(repo, head, request_id, status, "abandoned"):
        raise ValueError(f"Request {request_id} changed while checking for a hardware run.")
    report(f"Abandoned request {request_id}. Post /run {COMMAND} to request a new test.")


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
    pr = validated_request(repo, event)
    if pr is None:
        return
    number = pr["number"]
    comment = COMMENT.fullmatch(event["comment"]["body"].strip())
    assert comment is not None
    if comment[1] == "abandon":
        abandon_request(repo, pr, comment[2])
        return
    snapshot = Snapshot(*(os.environ[f"CI_ROUTED_{key.upper()}"] for key in Snapshot._fields))
    head, base, merge, ci_run_id = snapshot
    verify_snapshot(repo, pr, snapshot)
    if already_running_or_passed(repo, pr, base, ci_run_id, comment[2]):
        report(f"{LABEL} CI is already queued, running, or passed for this PR revision; keeping the existing result.")
        return
    title = f"CI {COMMAND} PR #{number} @{head} base:{base} ci:{ci_run_id}"
    # A full request cannot predate its PR. Fix the upper bound for pagination;
    # never filter by mutable run status, which can move between queries.
    created = datetime.strptime(pr["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    cutoff = datetime.now(timezone.utc).replace(microsecond=0)
    if unfinished_request_exists(repo, title, created, cutoff):
        report(f"{LABEL} CI for PR #{number} at {head} is already queued or running.")
        return
    # The history scan can overlap a push. Recheck the admitted snapshot
    # immediately before publishing the request and dispatching.
    live = current_base(repo)
    if live != os.environ.get("CI_ROUTED_CHECKED_MAIN"):
        check_live_merge(repo, snapshot.head, snapshot.base, live)
    check_pr_head(pull(repo, number), head)
    request_id = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", request_id):
        raise ValueError("Expected positive command run and attempt IDs")
    status_path = f"repos/{repo}/statuses/{head}"
    marker = {
        "context": STATUS_CONTEXT,
        "state": "pending",
        "description": f"{LABEL} CI requested (request {request_id}) base:{base} ci:{ci_run_id}",
        "target_url": f"https://github.com/{repo}/pull/{number}",
    }
    api(status_path, marker)
    inputs = {
        "pr_number": str(number),
        "head_sha": head,
        "base_sha": base,
        "merge_sha": merge,
        "ci_run_id": ci_run_id,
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
            close_request(repo, head, request_id, marker, "rejected")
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
    report(
        f"Requested {LABEL} CI for PR #{number} at {head} using PR CI run {ci_run_id}, base {base} and merge {merge}."
    )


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
    owner = command_status(repo, head)
    if owner.get("target_url") == target:
        return
    marker = PENDING_REQUEST.fullmatch(owner.get("description") or "")
    if (
        owner.get("state") == "pending"
        and owner.get("target_url") == f"https://github.com/{repo}/pull/{inputs['pr_number']}"
        and marker
        and (marker[1], marker[2], marker[3]) == (inputs["request_id"], inputs["base_sha"], inputs["ci_run_id"])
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
        expected = f"Dispatch {COMMAND} PR #{number} @{inputs['head_sha']} ci:{inputs['ci_run_id']}"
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
    snapshot = Snapshot(inputs["head_sha"], inputs["base_sha"], inputs["merge_sha"], inputs["ci_run_id"])
    verify_snapshot(repo, pr, snapshot)
    live = current_base(repo)
    check_live_merge(repo, snapshot.head, snapshot.base, live)
    check_pr_head(pull(repo, pr["number"]), snapshot.head)
    report(f"PR CI: https://github.com/{repo}/actions/runs/{snapshot.ci_run_id}\nChecked main: {live}")
    output({"checkout_sha": snapshot.merge, "checked_main": live})
    report(f"PR head: {inputs['head_sha']}\nBase: {inputs['base_sha']}\nTested merge: {inputs['merge_sha']}")


def runner_proxy_defaults() -> None:
    """Use only local Network1 proxy settings, scoped to this process and its Git children."""
    if COMMAND not in {"a3-network1", "a5-network1"}:
        return
    # The runner service normally exports .env itself. A custom machine file
    # may only be loaded later, after the target checkout.
    settings = dict(os.environ)
    source = settings.get("NETWORK1_ENV_FILE") or settings.get("POD_ENV_FILE")
    if not source and settings.get("RUNNER_WORKSPACE"):
        default = Path(settings["RUNNER_WORKSPACE"]).parent.parent / ".env"
        if default.is_file():
            source = default
    if source:
        try:
            lines = Path(source).read_text().splitlines()
        except (OSError, UnicodeError) as error:
            raise ValueError("Cannot read the Network1 runner proxy settings. Check the machine file.") from error
        for line in lines:
            key, sep, value = line.strip().partition("=")
            if sep and re.fullmatch(r"(NETWORK1|POD)_(HTTP_PROXY|HTTPS_PROXY|NO_PROXY)", key):
                settings[key] = value.strip().strip("\"'")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
        if key in os.environ or key.lower() in os.environ:
            continue
        value = settings.get(f"NETWORK1_{key}") or settings.get(f"POD_{key}")
        if value:
            os.environ[key] = value


def runner_http_failure(error: urllib.error.HTTPError) -> str:
    if error.code == 429 or (error.headers or {}).get("X-RateLimit-Remaining") == "0":
        return "GitHub API rate limit reached. Wait for the quota to reset."
    if error.code in (401, 403):
        return f"GitHub API HTTP {error.code}. Check token permissions for contents and pull requests."
    if error.code == 404:
        return "GitHub resource not found (HTTP 404). Check PR, main ref and repository access."
    return f"GitHub API HTTP {error.code}. Check service availability."


def runner_read(path: str) -> Any:
    """Run the queued PR check on hardware runners without depending on gh."""
    request = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/{path}",
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if attempt or error.code < 500:
                raise ValueError(runner_http_failure(error)) from error
        except OSError as error:
            if attempt:
                raise ValueError(
                    "Cannot reach the GitHub API. Check the runner proxy, DNS and TLS settings."
                ) from error
        time.sleep(1)


def preflight(repo: str, event: dict[str, Any]) -> None:
    """Check after hardware queueing, including native reruns that skip prepare."""
    number = int(os.environ["CI_PR_NUMBER"])
    # An empty ref would make the shared Daily checkout fall back to github.sha.
    sha(os.environ["CI_CHECKOUT_SHA"])
    head = sha(os.environ["CI_HEAD_SHA"])
    checked = sha(os.environ["CI_CHECKED_MAIN"])
    runner_proxy_defaults()
    live = current_base(repo, read=runner_read)
    check_pr_head(pull(repo, number, read=runner_read), head)
    if live != checked:
        check_live_merge(repo, head, checked, live)
        check_pr_head(pull(repo, number, read=runner_read), head)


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
            "preflight": preflight,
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
