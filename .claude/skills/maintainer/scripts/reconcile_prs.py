#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Audit the persistent PR action table against the current GitHub base branch."""

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote


def run(args):
    result = subprocess.run(args, check=False, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stderr.strip()[:400] or f"{args[0]} exited {result.returncode}")
    return result.stdout


def markdown_prs(path, active_heading, sources):
    group = None
    found = False
    rows = defaultdict(dict)
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if line.startswith("## "):
            heading = line[3:].strip()
            group = None
            if active_heading.fullmatch(heading):
                group = "active"
                found = True
            elif heading == "Archived PRs":
                group = "archive"
            elif re.match(r"(?:PRs to other base branches|Other base)\b", heading, re.I):
                group = "other"
            elif heading == "Merged / closed follow-ups":
                group = "followup"
        elif group == "followup" and (bullet := re.match(r"\s*[-*]\s+#(\d+)\b\s*[:–-]?\s*(.*)", line)):
            if re.search(r"\w", bullet[2]):
                rows[group].setdefault(int(bullet[1]), []).append(bullet[2])
        elif group and line.lstrip().startswith("|"):
            cell = line.strip().strip("|").split("|", 1)[0].strip()
            if cell.lower() == "pr" or re.fullmatch(r":?-+:?", cell):
                continue
            number = re.fullmatch(r"#([1-9]\d*)", cell)
            if not number:
                if group == "active":
                    raise ValueError(f"{path.name}:{line_no}: unrecognized active PR cell {cell!r}")
                continue
            pr = int(number[1])
            if group != "followup" or re.search(r"\w", line.strip().strip("|").partition("|")[2]):
                rows[group].setdefault(pr, []).append(line)
            if group == "active":
                sources[pr].append(f"{path.name}:{line_no}")
    if not found:
        raise ValueError(f"{path.name}: active PR section missing")
    return rows


def pending_prs(checkpoint, sources):
    # Free-text wakes mix Issues, post-merge checks and dependencies. Only the
    # leading subject(s) of an explicit pre-merge action are candidates.
    pending = checkpoint.get("pending_wakes", [])
    if not isinstance(pending, list):
        raise ValueError("checkpoint.json: expected a list in pending_wakes")
    actions = defaultdict(set)
    shared = []
    for index, entry in enumerate(pending):
        if not isinstance(entry, str):
            raise ValueError(f"checkpoint.pending_wakes[{index}]: expected text")
        match = re.match(r"^(?:PR\s+)?#?(\d+)(?:-#?(\d+))?\s+(.+)", entry.strip(), re.I)
        if not match:
            continue
        action = match[3]
        if re.search(r"post[- ]?merge|\b(?:merged|retired)\b", action, re.I):
            continue
        if not re.search(r"\bre-?review|\breview|\brebase\b|\bCI\b|mark ready", action, re.I):
            continue
        first = int(match[1])
        last = int(match[2] or first)
        if not first <= last <= first + 100:
            raise ValueError(f"checkpoint.pending_wakes[{index}]: unexpected subject range")
        signature = " ".join(re.findall(r"\w+", action.casefold()))
        if last != first:
            shared.append((set(range(first, last + 1)), signature))
        for number in range(first, last + 1):
            sources[number].append(f"checkpoint.pending_wakes[{index}]")
            actions[number].add(signature)
    return actions, shared


class Ledger:
    def __init__(self, directory, base):
        self.sources = defaultdict(list)
        headings = {
            "action-table.md": re.compile(r"PRs targeting " + re.escape(base) + r"(?:\s+\(.*\))?"),
            "watchlist.md": re.compile(r"PRs \(active\)"),
        }
        self.rows = {name: markdown_prs(directory / name, heading, self.sources) for name, heading in headings.items()}
        self.checkpoint = json.loads((directory / "checkpoint.json").read_text())
        self.wakes = self.checkpoint["active_pr_wakes"]
        if not isinstance(self.wakes, dict):
            raise ValueError("checkpoint.json: expected a mapping in active_pr_wakes")
        for key in self.wakes:
            if not re.fullmatch(r"[1-9]\d*", key):
                raise ValueError(f"checkpoint.json: invalid active_pr_wakes key {key!r}")
            self.sources[int(key)].append(f"checkpoint.active_pr_wakes.{key}")
        self.pending, self.shared = pending_prs(self.checkpoint, self.sources)

    def has_open_handoff(self, number):
        if self.pending.get(number):
            return True
        for rows in self.rows.values():
            for row in rows["active"].get(number, []):
                cells = row.strip().strip("|").split("|")[1:]
                if any(re.search(r"\w", cell) for cell in cells[-2:]):
                    return True
        return False

    def has_postmerge_details(self, number):
        if any(rows["followup"].get(number) for rows in self.rows.values()):
            return True
        subject = re.compile(rf"^(?:PR\s+)?#?{number}\s+(.+)", re.I)
        for index, entry in enumerate(self.checkpoint.get("pending_wakes", [])):
            match = subject.match(entry.strip())
            source = f"checkpoint.pending_wakes[{index}]"
            if match and re.search(r"\w", match[1]) and source not in self.sources.get(number, []):
                return True
        return False


def terminal_prs(repo, numbers, base):
    """Query all differences directly, including PRs moved to a different base."""
    owner, name = repo.split("/")
    for offset in range(0, len(numbers), 50):
        chunk = numbers[offset : offset + 50]
        fields = "number state baseRefName mergedAt closedAt mergeCommit { oid }"
        prs = " ".join(
            f"p{n}:issueOrPullRequest(number:{n}){{__typename ... on PullRequest{{{fields}}}}}" for n in chunk
        )
        query = (
            "query($owner:String!, $name:String!, $ref:String!)"
            "{repository(owner:$owner,name:$name){ref(qualifiedName:$ref){target{oid}} " + prs + "}}"
        )
        result = json.loads(
            run(
                [
                    "gh",
                    "api",
                    "graphql",
                    "-f",
                    f"query={query}",
                    "-f",
                    f"owner={owner}",
                    "-f",
                    f"name={name}",
                    "-f",
                    f"ref=refs/heads/{base}",
                ]
            )
        )
        repository = result["data"]["repository"]
        tip = repository["ref"]["target"]["oid"]
        for number in chunk:
            yield number, repository[f"p{number}"], tip


def on_branch(repo, sha, tip, checkout):
    if checkout:
        result = subprocess.run(
            ["git", "-C", str(checkout), "merge-base", "--is-ancestor", sha, tip],
            check=False,
            capture_output=True,
            timeout=20,
        )
        if result.returncode == 0:
            return True
    status = run(["gh", "api", f"repos/{repo}/compare/{sha}...{tip}?per_page=1", "--jq", ".status"]).strip()
    return status in ("identical", "ahead")


def dispositions(checkpoint, number):
    """Find PR-specific history; a bare number in a list supplies no evidence."""
    records = []
    for key, items in checkpoint.items():
        if not re.search(r"archiv|retir|reconcil|disposition", key, re.I):
            continue
        if isinstance(items, dict) and str(number) in items:
            records.append(items[str(number)])
        if isinstance(items, list):
            records.extend(
                item
                for item in items
                if isinstance(item, dict) and str(item.get("number", item.get("pr"))) == str(number)
            )
    return records


def documented_outcome(checkpoint, number, old_action=None):
    for record in dispositions(checkpoint, number):
        text = json.dumps(record, ensure_ascii=False).casefold()
        if old_action:
            if old_action not in " ".join(re.findall(r"\w+", text)):
                continue
        elif not re.search(r"post[- _]?merge", text):
            continue
        if isinstance(record, dict):
            outcome = any(record.get(key) for key in ("outcome", "disposition", "resolution", "handoff_to"))
            evidence = any(record.get(key) for key in ("evidence", "commit", "test", "receipt", "url"))
            if outcome and evidence:
                return True
        outcome = re.search(r"completed|resolved|accepted|superseded|handed off", text)
        evidence = re.search(r"https?://|\b[0-9a-f]{7,40}\b|test|evidence|receipt", text)
        if outcome and evidence:
            return True
    return False


def archived(rows, item):
    for row in rows:
        text = row.casefold()
        if item.get("reason"):
            if item["base"].casefold() in text and ("base" in text or re.search(r"open/|merged|closed", text)):
                return True
        elif item["state"] == "MERGED" and "merged" in text:
            hashes = re.findall(r"\b[0-9a-f]{7,40}\b", text)
            if any(item["merge_commit"].startswith(prefix) for prefix in hashes):
                return True
        elif item["state"] == "CLOSED" and "closed" in text:
            if item["closed_at"][:10] in text or re.search(rf"/pull/{item['number']}\b", text):
                return True
    return False


def removed_rows(before, after):
    removed = defaultdict(list)
    for filename, rows in before.rows.items():
        for group in ("active", "other"):
            for number in rows[group].keys() - after.rows[filename][group].keys():
                removed[number].append((filename, group))
    return removed


def verify_archive(before, after, removed, opened, terminals, errors):
    for number, locations in removed.items():
        for filename, group in locations:
            rows = after.rows[filename]
            if number in opened:
                if group == "other" and number in rows["active"]:  # Retargeted into scope
                    continue
                errors.append(f"#{number}: restore open PR row in {filename}")
            elif number in terminals:
                evidence = rows["archive"].get(number, []) + rows["other"].get(number, [])
                if not archived(evidence, terminals[number]):
                    errors.append(f"#{number}: retain {group} row or verified archive in {filename}")

    for number in before.sources.keys() - after.sources.keys():
        if number not in terminals:
            continue
        evidence = [json.dumps(record, ensure_ascii=False) for record in dispositions(after.checkpoint, number)]
        for rows in after.rows.values():
            evidence.extend(rows["archive"].get(number, []))
            evidence.extend(rows["other"].get(number, []))
        if not archived(evidence, terminals[number]):
            errors.append(f"#{number}: retired PR lacks a durable terminal or scope-exit record")


def verify_handoffs(before, after, opened, terminals, errors):
    for key in before.wakes.keys() - after.wakes.keys():
        number = int(key)
        if number not in opened or after.has_open_handoff(number):
            continue
        action = before.wakes[key]
        if isinstance(action, dict):
            action = action.get("action") or action.get("wake")
        signature = " ".join(re.findall(r"\w+", str(action or "").casefold()))
        if signature and not documented_outcome(after.checkpoint, number, signature):
            errors.append(f"#{number}: restore the open PR handoff or record its disposition")

    for subjects, action in before.shared:
        if not any(action not in after.pending.get(n, set()) for n in subjects & terminals.keys()):
            continue
        for number in subjects & opened:
            if action not in after.pending.get(number, set()) and not documented_outcome(
                after.checkpoint, number, action
            ):
                errors.append(f"#{number}: retain pending action or document its disposition: {action}")

    independent = {int(n) for n in before.checkpoint.get("independent_post_merge_wakes", [])}
    remaining = {int(n) for n in after.checkpoint.get("independent_post_merge_wakes", [])}
    for number in independent:
        lost_details = before.has_postmerge_details(number) and not after.has_postmerge_details(number)
        if (number not in remaining or lost_details) and not documented_outcome(after.checkpoint, number):
            errors.append(f"#{number}: preserve independent post-merge follow-up or document its outcome")


def audit(args, report):
    after = Ledger(args.ledger, args.base)
    before = Ledger(args.baseline, args.base) if args.baseline else None
    query = f"repos/{args.repo}/pulls?state=open&base={quote(args.base, safe='')}&per_page=100"
    numbers = run(["gh", "api", "--paginate", query, "--jq", ".[].number"])
    opened = {int(number) for number in numbers.splitlines()}
    report.update(tracked=len(after.sources), open_on_base=len(opened))
    removed = removed_rows(before, after) if before else {}
    tracked = set(after.sources)
    if before:
        tracked.update(before.sources, removed)
    missing = sorted(tracked - opened)
    terminals = {}
    for number, pr, tip in terminal_prs(args.repo, missing, args.base):
        sources = after.sources.get(number, [])
        previous = before.sources.get(number, []) if before else []
        if (
            pr
            and pr["__typename"] == "Issue"
            and all(source.startswith("checkpoint.pending_wakes[") for source in sources + previous)
            and number not in removed
        ):
            continue
        if not pr or pr.get("number") != number:
            report["unknown"].append(f"#{number}: PR unavailable")
            continue
        state, base = pr["state"], pr["baseRefName"]
        item = dict(number=number, state=state, base=base, sources=sources)
        if base != args.base:
            item["reason"] = "outside selected base"
        elif state == "MERGED" and pr["mergedAt"] and pr["mergeCommit"]:
            sha = pr["mergeCommit"]["oid"]
            if not on_branch(args.repo, sha, tip, args.checkout):
                report["unknown"].append(f"#{number}: merge {sha} not verified on {args.base}@{tip}")
                continue
            item.update(merge_commit=sha, merged_at=pr["mergedAt"], base_tip=tip)
        elif state == "CLOSED" and pr["closedAt"]:
            item["closed_at"] = pr["closedAt"]
        else:
            report["unknown"].append(f"#{number}: membership changed or terminal evidence missing")
            continue
        terminals[number] = item
        if sources:
            report["stale"].append(item)
    if before:
        verify_archive(before, after, removed, opened, terminals, report["preservation_errors"])
        verify_handoffs(before, after, opened, terminals, report["preservation_errors"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--repo", required=True, metavar="OWNER/REPO")
    parser.add_argument("--base", default="main")
    parser.add_argument("--checkout", type=Path, help="local clone for faster merge ancestry checks")
    parser.add_argument("--baseline", type=Path, help="frozen ledger directory captured before this pass")
    args = parser.parse_args()
    report = {"stale": [], "unknown": [], "preservation_errors": []}
    try:
        if args.baseline and args.ledger.samefile(args.baseline):
            raise ValueError("--baseline must be a separate pre-pass snapshot")
        audit(args, report)
    except (KeyError, TypeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        report["unknown"].append(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["unknown"]:
        return 2
    return int(bool(report["stale"] or report["preservation_errors"]))


if __name__ == "__main__":
    sys.exit(main())
