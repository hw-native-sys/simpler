# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Mirror trusted command-run jobs onto the PR without executing PR code.

Each suite gets a commit status with its job-log URL.
A separate workflow serializes monitors per command/head, including reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import ci_control as control

INTERVAL_SECONDS = 60
API_RESERVE = 200
POLL_REQUESTS_PER_HOUR = 500
MONITOR_SECONDS = 5 * 60 * 60
HIDDEN_JOBS = {"prepare", control.CONFIG["result_job"]}
STATUS_SOURCE = re.compile(
    rf"{re.escape(control.LABEL)} CI ([1-9][0-9]*) attempt ([1-9][0-9]*)"
    r"(?: \(workflow ([1-9][0-9]*) #([1-9][0-9]*)\))?: .+"
)


def latest_statuses(existing: list[dict[str, Any]]) -> dict[str, Any]:
    """Read the latest visible state; combined statuses omit the creator field."""
    latest: dict[str, Any] = {}
    for item in existing:
        context = item.get("context", "")
        if not context.startswith(f"{control.STATUS_CONTEXT} / "):
            continue
        if context not in latest or item["id"] > latest[context]["id"]:
            latest[context] = item
    return latest


def older_suite_record(repo: str, run: dict[str, Any], status: dict[str, Any], source: re.Match[str]) -> bool:
    """A deleted run must still have a matching job URL and independently ordered status."""
    if not re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/{source[1]}/job/[1-9][0-9]*",
        status.get("target_url") or "",
    ):
        return False
    if source[3]:
        return int(source[3]) == run["workflow_id"] and int(source[4]) < run["run_number"]
    # GitHub timestamps are UTC. A suite published before this run was created is strictly older.
    return bool(status.get("created_at") and run.get("created_at") and status["created_at"] < run["created_at"])


def newer_suite_owner(
    repo: str, head: str, run: dict[str, Any], statuses: dict[str, Any], aggregate: dict[str, Any]
) -> bool:
    """The serialized monitor inherits the newest owner of these command checks."""
    owners: dict[tuple[int, int], list[tuple[dict[str, Any], re.Match[str]]]] = {}
    for status in statuses.values():
        source = STATUS_SOURCE.fullmatch(status.get("description") or "")
        if source:
            owners.setdefault((int(source[1]), int(source[2])), []).append((status, source))
    for (owner_id, attempt), records in owners.items():
        if owner_id == run["id"]:
            if attempt > run["run_attempt"]:
                return True
            continue
        try:
            if control.newer_bound_run(repo, head, run, owner_id, attempt):
                return True
        except subprocess.CalledProcessError as error:
            target = f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}"
            if (
                not (error.stderr or "").strip().endswith("(HTTP 404)")
                or aggregate.get("target_url") != target
                or not all(older_suite_record(repo, run, status, source) for status, source in records)
            ):
                raise
    return False


def job_context(name: str) -> str:
    """Keep matrix legs distinct even when a long name must be shortened."""
    name = next((label for label, job in control.CONFIG["jobs"].items() if job == name), name)
    context = f"{control.STATUS_CONTEXT} / {name}"
    if len(context) <= 100:
        return context
    digest = hashlib.sha256(name.encode()).hexdigest()[:12]
    # Keep the matrix suffix readable and hash the full name so differences in
    # the omitted middle still produce distinct contexts within 100 characters.
    return f"{context[:60]}...{context[-24:]} {digest}"


def job_status(job: dict[str, Any]) -> tuple[str, str]:
    """Commit statuses share pending for queued/running and describe the phase."""
    if job["status"] != "completed":
        return "pending", "Running" if job["status"] == "in_progress" else "Queued"
    conclusion = job.get("conclusion") or "unknown result"
    state = {"success": "success", "skipped": "error", "neutral": "error"}.get(conclusion, "failure")
    label = str(conclusion).replace("_", " ").capitalize()
    return state, label


def sync_jobs(repo: str, head: str, run: dict[str, Any], statuses: dict[str, Any], max_writes: int = 50) -> bool:
    jobs = control.effective_jobs(repo, run)
    if not control.admission_succeeded(jobs):
        # Nothing to publish until authorization succeeds. Active runs continue polling.
        return True
    writes = 0
    for job in jobs:
        if job["name"] in HIDDEN_JOBS:
            continue
        context = job_context(job["name"])
        state, label = job_status(job)
        # Actions GITHUB_TOKEN check runs cannot select a check suite and their
        # details_url is overridden. Commit statuses preserve target_url and
        # appear independently in the PR's checks list, just like the aggregate status.
        payload = {
            "context": context,
            "state": state,
            "target_url": f"https://github.com/{repo}/actions/runs/{run['id']}/job/{job['id']}",
            "description": (
                f"{control.LABEL} CI {run['id']} attempt {run['run_attempt']} "
                f"(workflow {run['workflow_id']} #{run['run_number']}): {label}"
            ),
        }
        # Status history is append-only, but GitHub displays its latest value
        # once per context. Avoid writes when neither state nor provenance moved.
        previous = statuses.get(context)
        if previous is not None and all(previous.get(k) == v for k, v in payload.items()):
            continue
        if writes >= max_writes:
            return False
        result = control.api(f"repos/{repo}/statuses/{head}", payload)
        if any(result.get(key) != value for key, value in payload.items()):
            raise ValueError("GitHub did not preserve the full-job status or log URL")
        statuses[context] = result
        writes += 1
    return True


def poll_budget(repo: str, attempt: int) -> tuple[int, int]:
    """Share the repository quota and reserve capacity for gate/status writers."""
    # GitHub exempts GET /rate_limit from the primary REST request limit.
    quota = control.api("rate_limit")["resources"]["core"]
    remaining = quota["remaining"] - API_RESERVE
    reset_in = max(1, quota["reset"] - time.time())
    if remaining <= 0:
        return math.ceil(reset_in) + 1, 0
    monitors = control.api(
        f"repos/{repo}/actions/workflows/{control.CONFIG['progress_workflow']}/runs?status=in_progress&per_page=1"
    )
    active = max(1, monitors["total_count"])
    # Include per-attempt job reads, provenance/status reads and startup lookup
    # overhead. Spread a shared 500-request/hour polling budget across monitors.
    cost = 7 + attempt
    writes = max(0, min(50, remaining // active - cost))
    if writes == 0:
        # A positive quota may still be too small for a poll and one write.
        # Waiting proportionally can outlast the monitor; reset replenishes it.
        return math.ceil(reset_in) + 1, 0
    interval = math.ceil(
        max(
            INTERVAL_SECONDS,
            active * cost * 3600 / POLL_REQUESTS_PER_HOUR,
            active * cost * reset_in / remaining,
        )
    )
    return interval, writes


def monitor(repo: str, event: dict[str, Any]) -> None:
    resolved = False
    source = control.verified_event_run(repo, event, require_title=False) if "workflow_run" in event else None
    deadline = time.monotonic() + MONITOR_SECONDS
    statuses = None
    workflow = None
    errors = 0
    while time.monotonic() < deadline:
        delay = INTERVAL_SECONDS
        try:
            # Manual dispatch has no webhook identity. Resolve it within the
            # same bounded retry window as later REST reads, before using it.
            if not resolved:
                routed = control.resolved_event(repo, event)
                if routed is None:
                    return
                event = routed
                source = event["workflow_run"]
                resolved = True
                # The always() fallback may publish only an identified PR command
                # source. Ordinary manual main CI is intentionally ignored.
                # Record this before polling so subsequent failures still get
                # a status reconciliation request.
                if os.environ.get("GITHUB_OUTPUT"):
                    control.output({"source_run": str(source["id"])})
            assert source is not None
            delay, max_writes = poll_budget(repo, source["run_attempt"])
            if max_writes == 0:
                time.sleep(min(delay, max(0, deadline - time.monotonic())))
                continue
            match = control.FULL_TITLE.fullmatch(source["display_title"])
            assert match is not None
            number, head = int(match[1]), match[2]
            run = control.api(f"repos/{repo}/actions/runs/{source['id']}")
            control.verified_event_run(repo, {**event, "workflow_run": run})
            # A delayed event may belong to an old attempt. Never project it onto a
            # later attempt or allow an unrelated run to select the PR check target.
            if any(
                run.get(key) != source.get(key)
                for key in (
                    "id",
                    "workflow_id",
                    "run_number",
                    "run_attempt",
                    "display_title",
                    "path",
                    "event",
                    "head_branch",
                )
            ):
                return
            if workflow is None:
                workflow = control.full_workflow(repo, run)
            if run["workflow_id"] != workflow["id"]:
                raise control.UntrustedRunError("Unexpected CI workflow identity")
            pr = control.pull(repo, number)
            # Job results describe this tested head even when main advances.
            # The aggregate publisher validates the tested base.
            if pr["head"]["sha"] != head:
                return
            if control.newer_status_exists(repo, number, head, run):
                return
            if statuses is None:
                existing = control.pages(f"repos/{repo}/commits/{head}/status", "statuses")
                statuses = latest_statuses(existing)
                # A newer projection also invalidates a stale REST snapshot.
                # Never overwrite it or create a competing older record.
                aggregate = next((item for item in existing if item["context"] == control.STATUS_CONTEXT), {})
                if newer_suite_owner(repo, head, run, statuses, aggregate):
                    return
            synced = sync_jobs(repo, head, run, statuses, max_writes=max_writes)
            if run["status"] == "completed" and synced:
                return
            errors = 0
        except subprocess.CalledProcessError:
            # A create may have succeeded before its response was lost. Read
            # back persisted records before retrying instead of creating again.
            statuses = None
            errors += 1
            if errors >= 5:
                raise
            delay = min(300, INTERVAL_SECONDS * 2 ** (errors - 1))
            control.report("Progress API unavailable; backing off before retrying.")
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
    control.report("Live progress window ended; the completion event will reconcile final job results.")


def route(repo: str, event: dict[str, Any]) -> None:
    """Resolve a trusted PR/head key before entering the progress writer queue."""
    for attempt in range(5):
        try:
            control.route(repo, event)
            return
        except subprocess.CalledProcessError:
            if attempt == 4:
                raise
            time.sleep(min(300, INTERVAL_SECONDS * 2**attempt))


if __name__ == "__main__":
    command = route if sys.argv[1:] == ["route"] else monitor
    command(os.environ["GITHUB_REPOSITORY"], json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()))
