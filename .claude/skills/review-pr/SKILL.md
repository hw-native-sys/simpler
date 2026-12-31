---
name: review-pr
description: Review or re-review a GitHub PR, a fixed commit range, or commits on the current branch. Requires an active persistent Goal before collecting review evidence. Read-only by default. Compare with the baseline and self-audit code quality, feature requirements, and repository standards.
---

# Review PR

## Mandatory rules for the reviewing agent

1. **Require an active persistent Goal before starting review work.** Follow
   [the Goal prerequisite](#goal-prerequisite) before collecting evidence or
   inspecting the change, including read-only reviews.
2. **Preserve the requester's review intent.** Derive scope and stopping
   conditions from their instructions and prior context. A short invocation
   such as `review 3305` invokes the full workflow for that target. Clarify
   material ambiguity about when to stop or whether to cover later revisions.
3. **Repeat the full review.** Follow the [stopping rule](#review-self-audit)
   for the initial review and each agreed re-review, even after a Must-fix.
4. **Report every review item to the requester.** Give each item an explicit
   satisfaction status and its evidence or verification limit. Give each
   unsatisfied item a concrete suggested change. State whether the review Goal
   was achieved and why. If work remains, name the open items and the blocker.
5. **Deliver the complete [review report](references/review-report.md).** For
   every verdict, write a self-contained background explanation and separate,
   detailed walkthroughs of the baseline and reviewed head. Explain the design,
   benefits, and costs after establishing how both versions work. When
   publication is authorized, submit the same report as the GitHub Review body
   and verify the stored text.

**Code quality takes priority over completing the feature as proposed.**

### Mandatory review checklist

One pass examines the entire checklist at the pinned revisions. Reassess
every item on each pass, including those previously marked satisfied.

- **Spec and behavior.** Trace the requirements and material cases from entry
  to outcome at both revisions. Identify missing or extra behavior.
- **Quality.** Apply every [quality dimension](references/quality-review.md#review-dimensions)
  and triggered check. Consider the next supported change.
- **[Architecture optimization](references/quality-review.md#architecture-optimization).**
  Look for further improvements even when the change is correct and improves
  the baseline. Propose worthwhile changes or justify retaining the design.
- **[Prior concerns and fix design](#recheck-prior-feedback).** Recheck each
  original issue and judge the fix independently, end to end.
- **[Standards and integration](#check-repository-rules).** Check repository
  requirements, applicable CI evidence and merge risks.

## Start the review

### Scope and permissions

- Accept a PR number (with or without `#`), an explicit `A..B` or `A...B`,
  or the current branch when the target is omitted. With both a PR number and
  an explicit range, the range defines the diff and the PR supplies context.
- Parse target and option tokens before the user's goal text. The first other
  token starts that text, including any target-like words that follow it.
  `scope:<path>` limits findings to the change under that path. Read direct
  callers and dependencies as needed to verify them.
- `codex` and `claude` opt in to the named external CLI. `subagents` opts in to
  native read-only subagents. Load [independent review](references/independent-review.md)
  only when one of those options is requested. Record `gemini` as unsupported
  if supplied.
- Once the Goal is active, read code and GitHub evidence and fetch refs as
  needed. Checkout, edits, builds, tests, hardware runs, publication, and merge
  require separate authorization. For requested verification use
  [testing](../testing/SKILL.md).
  Route maintainer follow-through to [process-pr](../process-pr/SKILL.md) and
  author-side repairs to [fix-pr](../fix-pr/SKILL.md).

### Goal prerequisite

Before activation, only read workflow instructions, interpret the request,
and check Goal state. Defer GitHub queries, revision resolution, fetches,
source and diff inspection, and delegation until this review Goal is active.

- **Matching active Goal.** Reuse it and restore its checkpoint. Apply the
  current checklist even if the original objective used shorter wording.
- **New Goal.** The `review-pr` invocation authorizes direct creation, including
  a requested re-review after a completed Goal. Use the following objective
  in the requester's language, adapting the target, agreed scope and any
  authorized publication. Verify the Goal is active with this obligation.

  > Complete the agreed review of [target] using the current `review-pr`
  > mandatory checklist. In the initial review and each re-review, return to
  > the source after the first pass and review every item again at the same
  > revisions. Fill gaps and challenge prior conclusions, including items
  > that passed. Look for missed problems and better ways to implement the
  > change or fix each issue. Repeat the full checklist until a complete
  > repeat pass uncovers no further omissions, problems, worthwhile
  > improvements or corrections and no gap remains that available evidence
  > can close. Verify through self-audit that the review meets all applicable
  > requirements of the skill.

- **Matching paused or blocked Goal.** Wait for the requester to resume the
  Goal before continuing the review.
- **Goal cannot become active.** If tooling is unavailable, creation fails or
  another unfinished Goal prevents creation, report the specific blocker and
  stop before collecting evidence.

Keep a checkpoint of scope, stopping conditions, pinned base/head SHAs, call
paths, requirements, quality and repository checks, evidence and open work.
Retain prior concerns and decisions across context changes. For each pass
record what was rechecked, supporting evidence, new findings, alternatives
and revised conclusions. Use a task-specific directory under `~/tmp/` for
scratch files.

### Pin the diff

| Target | Action |
| ------ | ------ |
| Explicit range | Resolve both endpoints to commits. The right endpoint is the reviewed head even when a PR supplies context. Use the supplied range semantics and require a nonempty diff. For a diverged two-dot range, record the divergence and identify base-side reversals before assigning authorship. |
| GitHub PR | Read the base branch, head SHA, body, linked records, discussion, and checks. Fetch the current base and `pull/<number>/head` from upstream, verify the fetched head against GitHub, and diff from their merge-base. This also works for fork PRs. |
| Current branch | Fetch its intended upstream base and diff committed changes from the merge-base to the pinned `HEAD`. Record any excluded uncommitted changes in Review limits. |

Use the repository's [GitHub setup](../../lib/github/setup.md) when remote
resolution needs it. A failed fetch, invalid range, empty diff, or inconsistent
head must be resolved before analysis proceeds. Use the commit log for the
pinned range to check the actual commits and exclude unrelated base-side history.
Inspect existing context at the pinned revisions via `git show <sha>:<path>`
and `git grep <pattern> <sha>`. A clean checkout at the exact SHA can supply
that revision's files. Read large diffs by subsystem.

Use [change breakdown](references/repository-checks.md#change-breakdown) to
classify churn and flag the burden of reviewing and merging a large change.

## Inspect the change

### Read the baseline and requirements

Establish why the change is needed, how the affected subsystem fits into the
larger workflow, and what success would change for the caller or maintainer.
Gather background from relevant design docs, investigations, linked Issues,
and baseline callers. Identify concrete cases to carry through the review,
such as a failing input or interleaving, a newly supported use case, or a
maintenance operation.

Read stated requirements in this order:

1. The user's goal and constraints.
2. Linked Issues and design contracts.
3. The PR title and body.
4. The commits in the pinned range.

Record material disagreements between sources. For example, if the user expects
end-to-end retry and the PR only supplies a helper, preserve both scopes and
explain the unmet behavior. If no coherent spec is available, record that limit.

Trace each material path at both pinned revisions, starting from the same
case and following its inputs and decisions through to the observable result.
Read surrounding callers and dependencies that determine the behavior, including
code outside the diff. Preserve the sequence and supporting locations for both
walkthroughs in the working checkpoint. Check functional and performance
effects, including those of refactors, configuration, or documentation changes.
Compare the resulting behavior with the stated goal in both directions.
Capture unmet requirements and extra behavior or obligations in the
[review checklist](references/review-report.md#implementation-and-evidence).
Record independently observed quality improvements within the agreed scope.

### Recheck prior feedback

Collect every in-scope concern from earlier reviews and supplied reports. For
PRs, use the [feedback query](../../lib/github/fetch-comments.md#one-query-for-all-three)
and paginate all threads, replies, review bodies, and conversation comments.
Include open, resolved, and outdated threads. Skip the unresolved-only filter.
Trace explanations and decisions across the discussion.

Reconstruct each concern's trigger and expected behavior. Follow moved code
and judge outcome and fix design independently at the [pinned review SHA](#pin-the-diff).
If the verified PR head differs, assess relevant changes there separately.

1. **Outcome.** Does the original problem still occur? Check the relevant
   contract and regression evidence against the original case.
2. **Fix design.** Trace the fix from entry through the layer responsible for
   the invariant to the caller-visible result. Check other paths sharing the
   cause, including failure, retry, and cleanup. Look for special cases,
   duplicated checks, or hidden state that leave the cause intact or shift
   the failure elsewhere. Reject such workarounds even if the repro passes.
   A small fix at the responsible layer can be sufficient.

Record both judgments in [prior feedback and fixes](references/review-report.md#prior-feedback-and-fixes).
Apply the merge criteria regardless of thread status.

### Inspect the code and callers

Start with the highest-risk changed paths. Apply **every applicable dimension**
and [additional check](references/quality-review.md#additional-checks-for-affected-paths)
in the [quality guide](references/quality-review.md). Compare both revisions,
cite evidence, and state each benefit, cost, or lack of material change.
Explain any inapplicable dimension. Derive further criteria from the diff,
callers, supported configurations, and deployment boundaries even when the
request omits them. Verify unfamiliar or version-specific external contracts
against primary sources, link the evidence and apply repository constraints.

For incremental changes, check [reuse and consolidation](references/quality-review.md#review-dimensions)
even when the new logic is correct. Find existing implementations, compare
their contracts, and evaluate where common behavior belongs. Check whether
[a bounded refactor is necessary](references/quality-review.md#when-an-extension-spreads-a-rule)
when an extension spreads an invariant across call sites or exposes a weak
type or interface. Independently check whether newly introduced types enforce
their intended constraints, including when their design was previously agreed.

Follow normal entry points and failure, cancellation, retry, and cleanup paths.
For shared code and protocols, check affected producers and callers, including
existing variants. Verify that new work fits their contracts under locks, on
hot or nonblocking paths, and at handoffs between layers. For concurrency and
ownership, identify who publishes and observes each state, the happens-before
relations, and when reuse and release are allowed. Tie a race or resource finding
to a specific interleaving or allocation and cleanup path.

Use the [before and after walkthroughs](references/review-report.md#before-the-change)
to explain the mechanism, including the interactions and contracts found in
the source. Explain the costs and benefits with the same cases used for the
baseline. Include a practical review order when readers need one to follow
changes across commits or subsystems.

Apply the checks that match the change:

- **Bugfix:** Verify the trigger, why existing coverage missed it, and how the
  fix restores correctness. Check for a regression test that fails before the
  fix and passes after it. Name the evidence source.
- **Feature:** Check the real use case, reuse opportunities, affected runtimes
  and platforms, and unfinished paths. For stable external contracts, review
  layout, validation of reserved fields, and evolution rules. Apply the
  repository's current-only contract for internal formats. Trace error codes
  to callers and check coverage of concurrency and contention.
- **Refactor:** Verify caller-visible behavior preservation. Treat any
  behavior change as part of the review's actual scope.

Distinguish CI status from tests that actually ran. Verify the PR's test claims
against selected cases, platform, revision, and skips. Qualify performance
claims using the baseline and candidate, workload, metric, timing boundary,
and data. Record the missing evidence and its effect on the verdict when an
important claim remains open.

### Check repository rules

Record **Standards** separately from **Spec**. Check the relevant
[repository rules](../../rules/), [CLAUDE.md](../../../CLAUDE.md),
[developer guide](../../../docs/developer-guide.md), and
[testing guide](../../../docs/testing.md). Keep quick checks scoped to the
changed files. Cite the rule, changed line, and impact for each violation.
Hard contract violations are Must-fix. Tool-enforced formatting can rely on
the relevant check. Record when the standards inspection is clean.

Apply these repository checks alongside the source review:

| Check | Trigger and evidence |
| ----- | -------------------- |
| [CI and intervening merges](references/repository-checks.md#ci-and-intervening-merges) | Before recommending **Approve** on an open PR, verify current checks and assess changes between the base CI tested and the latest target tip. |
| [PTO-ISA pin](references/repository-checks.md#pto-isa-pin) | Read the pin at the reviewed head. Record the advisory or recommendation, the added or relocated includes, and any pin change. |
| [Feature coverage](references/repository-checks.md#feature-coverage) | A scene case, coverage implementation, or onboard/framework workflow changes. Verify declarations, actual selection, and applicable execution evidence. |
| [A5 stack realignment](references/repository-checks.md#a5-device-stack-realignment) | A device source under `src/a5/` changes. Use matching scanner evidence or record the limit. The scanner compiles device translation units and needs build authorization. |

## Review self-audit

After the first pass, return to the pinned source and repeat the
[entire checklist](#mandatory-review-checklist) even when coverage is complete.
Reviewing the report alone does not count as a pass.

1. **Close gaps.** Reconcile changed paths, requirements, quality dimensions,
   Standards and triggered checks against the pinned evidence. Investigate
   missing coverage and evidence within the agreed permissions.
2. **Challenge every conclusion.** Seek counterexamples even for checks that
   passed. Trace another caller, boundary case, failure or interleaving where
   relevant. Verify the changed lines, effect and severity of each finding,
   including independent reviewers' findings. Correct unsupported conclusions.
3. **Reconsider implementations and fixes.** Compare feasible alternatives to
   the code and to your own recommendations under the same constraints. Look
   for simpler ownership, fewer exceptions and fixes that cover the root cause
   across paths. Report better options with evidence and trade-offs.

Update the checkpoint and [audit the report](references/review-report.md#audit-the-report)
after each pass. Repeat the full review whenever a pass uncovers a missed
check, new problem, better implementation or fix, or material correction.
Stop only when a complete repeat pass adds none and all gaps that available
evidence can close are resolved. Record remaining verification limits and
their effect on the verdict. A Must-fix settles the [recommendation](references/review-report.md#merge-recommendation)
while the review continues.

### Refresh PR evidence

Before delivery and again immediately before authorized publication, recheck
the PR head and target branch and [refetch all feedback](#recheck-prior-feedback).
If the head moved or the PR was retargeted, [reconcile the diff](#pin-the-diff)
and restart within scope, preserving any fixed range. If blocked, identify
the reviewed SHA and unverified conclusions.

Even at the same SHA, compare all pages with the last pass for new or edited
feedback and changes in thread status. Assess the outcome and fix design for
each new or changed concern. Update the report. For material changes, repeat the
[full review](#review-self-audit) until the stopping rule holds, then refresh again.

## Deliver the review

Give the requester the complete [review report](references/review-report.md).
When requested and authorized, follow the
[publication and verification steps](references/review-report.md#publish-an-authorized-review).
Mark the Goal complete only after the [stopping rule](#review-self-audit) is
met for every agreed review, the final report passes all applicable skill
and reference checks, and any requested publication is verified.

State **Review Goal achieved** or **Review Goal not achieved** and give the
reason. A fully substantiated **Request changes** verdict can satisfy the
review Goal. If work remains, give the confirmed findings and name the open
items and the blocker.
