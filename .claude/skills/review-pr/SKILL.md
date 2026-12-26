---
name: review-pr
description: Review a GitHub PR, a fixed commit range, or commits on the current branch. Requires an active persistent Goal before collecting review evidence. Read-only by default. Compare with the baseline and self-audit code quality, feature requirements, and repository standards.
---

# Review PR

## Mandatory rules for the reviewing agent

1. **Require an active persistent Goal before starting review work.** Follow
   [the Goal prerequisite](#goal-prerequisite) before collecting evidence or
   inspecting the change, including read-only reviews.
2. **Preserve the requester's review intent.** Use their instructions and prior
   context to establish the scope and stopping conditions. A short invocation
   such as `review 3305` sets the target, invokes the full review workflow, and
   authorizes direct creation of its persistent Goal.
   Base any decision to stop after one pass on the agreed completion conditions.
   Ask the requester to resolve any material ambiguity about when the review
   ends, including whether the review covers later revisions.
3. **Complete the agreed review scope.** Treat a first pass and any early
   finding as interim results while required work remains. Continue through
   the required checks and agreed follow-ups, and run the review self-audit
   before delivery.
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
Verify functional correctness and judge how the design affects the next
supported change. When a routine feature needs extensive coordination,
trace the complexity to the requirements or the existing structure. Evaluate
a bounded refactor when the change compounds avoidable complexity. Use the
[quality guide](references/quality-review.md), baseline, repository rules,
and CI evidence.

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

Before the Goal is active, read workflow instructions, interpret the request,
and check Goal state. Wait to query PR metadata, discussion, or CI, resolve or
fetch revisions, inspect source or diffs, or delegate any review work until a
Goal for this review is active.

- **Matching active Goal.** Reuse it for work within the agreed scope. Restore
  its checkpoint and continue with the next unfinished item.
- **New Goal.** The `review-pr` invocation itself grants standing authorization
  to create its review Goal. Establish the target and completion conditions
  from the request and existing context, then create the Goal directly and
  verify that it is active.
- **Matching paused or blocked Goal.** Wait for the requester to resume the
  Goal before continuing the review.
- **Goal cannot become active.** If Goal tooling is unavailable, creation fails,
  or another unfinished Goal prevents creation, report the specific blocker and
  stop before collecting evidence. Only an active persistent Goal satisfies this
  prerequisite.

Keep the Goal objective to the target identifier and the obligation to confirm
that the review satisfies every applicable requirement of this skill. For
example, use “Complete the review of PR #3305 and verify through self-audit that
it satisfies every applicable requirement of the `review-pr` skill.”
Include authorized publication in the completion conditions when requested.

Maintain a working checkpoint with the agreed scope and stopping conditions,
pinned base/head SHAs, changed call paths, feature requirements, quality
dimensions, and repository checks. Record evidence and unresolved review items
as you trace the change. Keep the checkpoint current through follow-ups and
context changes. Use a task-specific directory under `~/tmp/` for scratch files
as required by the workspace instructions.

### Pin the diff

| Target | Action |
| ------ | ------ |
| Explicit range | Resolve both endpoints to commits and use the supplied range semantics. Require a nonempty diff. For a diverged two-dot range, record the divergence and identify base-side reversals before assigning authorship. |
| GitHub PR | Read the base branch, head SHA, body, linked records, discussion, and checks. Fetch the current base and `pull/<number>/head` from upstream, verify the fetched head against GitHub, and diff from their merge-base. This also works for fork PRs. |
| Current branch | Fetch its intended upstream base and diff committed changes from the merge-base to the pinned `HEAD`. Record any excluded uncommitted changes in Review limits. |

Use the repository's [GitHub setup](../../lib/github/setup.md) when remote
resolution needs it. A failed fetch, invalid range, empty diff, or inconsistent
head must be resolved before analysis proceeds. Use the commit log for the
pinned range to check the actual commits and exclude unrelated base-side history.
Inspect existing context at the pinned revisions via `git show <sha>:<path>`
and `git grep <pattern> <sha>`. A clean checkout at the exact SHA can supply
that revision's files. Read large diffs by subsystem.

Before delivery, recheck the PR head, target branch and discussion, including
new replies and resolutions. If the head moved or the PR was retargeted,
reconcile the diff and recheck affected paths and resolved feedback. If blocked,
identify the reviewed SHA and conclusions still unverified for the current PR.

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

### Recheck resolved PR feedback

For PRs, use the [feedback query](../../lib/github/fetch-comments.md#one-query-for-all-three)
and paginate all threads, replies, review bodies, and conversation comments.
Use all of `reviewThreads.nodes`. Skip the example's unresolved-only filter
so threads with `isResolved: true` are included even when outdated. Trace
related explanations and decisions across the discussion.

For each closed concern, reconstruct the original trigger and check it against
the latest verified PR head. Follow moved code and other affected paths.
Determine whether the problem still exists, whether the response was justified,
and whether a fix removes the root cause or only masks the symptom. Cite the
current code, contract, or regression evidence. Keep the PR head distinct from
an explicitly requested review range when they differ.

Record each conclusion in the [review report](references/review-report.md#resolved-pr-feedback).
Apply the usual finding and merge criteria to remaining problems regardless
of thread status.

### Inspect the code and callers

Start with the highest-risk changed paths. Apply **every applicable dimension**
in the [quality guide](references/quality-review.md), covering architecture,
coupling, reuse, performance and resources, data and ABI, concurrency and
lifetime, failure paths, tests, and documentation. Also assess simplicity,
naming, compatibility and change scope, and operability.
For each, compare the before and after, cite the evidence, and state the
benefit, cost, or lack of material change. Give a reason for each dimension
that is inapplicable.

Apply the guide's checks for **security and privacy, build and dependency
integrity, rollout and data migration, numerical correctness, and
accessibility and internationalization** when they affect the change. Derive
further relevant criteria from the diff, callers, supported configurations,
and deployment boundaries even when the request omits them. Verify unfamiliar
or version-specific external contracts against primary sources and link the
evidence. Apply the repository's own constraints to the result.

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

After each pass, audit the review against every applicable requirement of this
skill and its required references. Use the findings and checkpoint as evidence.

- Reconcile all changed call paths, goals, quality dimensions, Standards,
  and triggered checks. Verify the baseline comparison and each conclusion
  against pinned evidence. For PR approval, verify the CI and merge assessment.
- Verify the changed lines behind each finding, its concrete effect, and its
  severity. Apply the same check to findings from any independent reviewer.
- Match every closed concern to its assessment at the verified PR head or
  an explicit verification limit. Check that the report highlights each
  explanation or deferral and gives the reviewer's independent judgment.
- Audit the [narrative in the deliverable](references/review-report.md#background-and-goal)
  from the perspective of a reader encountering the change for the first time.
  Check that the reader can reconstruct why the work is needed and follow the
  same material cases from trigger to outcome in the separate baseline and
  reviewed-head sections. Verify the steps and citations against each revision,
  including branches and handoffs that determine the outcome. Expand one-sentence
  explanations or missing steps before delivery, even for an approval. Connect
  the design rationale and all substantiated findings to the explained behavior.
- Check that benefits and costs use the same cases and explain who gains or
  pays and when. Distinguish observed results, author claims, and inferences.
  State which verification gaps affect the verdict.
- Check that every item has a visible
  [status](references/review-report.md#implementation-and-evidence), that each
  status follows from the evidence, and that each **Unsatisfied** row gives a
  concrete suggested change. State the open judgment for each evidence or
  inspection limit.

Investigate every gap that available evidence can close, update the conclusion,
and repeat the self-audit before delivery. Finding a blocker settles the
recommendation under the [merge rules](references/review-report.md#merge-recommendation).
Finish the remaining in-scope review and report all substantiated findings
together.

## Deliver the review

Give the requester the complete [review report](references/review-report.md).
When requested and authorized, follow the
[publication and verification steps](references/review-report.md#publish-an-authorized-review).
Mark the Goal complete when the final self-audit passes, the report accounts
for every review item, and any requested publication is verified.

State **Review Goal achieved** or **Review Goal not achieved** and give the
reason. A fully substantiated **Request changes** verdict can satisfy the
review Goal. If work remains, give the confirmed findings and name the open
items and the blocker.
