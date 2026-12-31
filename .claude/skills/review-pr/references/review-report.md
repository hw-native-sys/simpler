# Review report and publication

## Report

Use all sections below for every review. Explain the change and its trade-offs
for every verdict, including approvals and requests for changes. Keep the
overview in **Summary** and develop the background and both implementation
walkthroughs in the report itself. Use paragraphs and ordered steps as needed
to let a reader understand the change from the report alone.
Expand the explanation to cover every material path and decision the evidence
supports. Group related paths by behavior or subsystem for larger changes.

### Summary

Lead with the verdict and the evidence or trade-offs driving it. Name the
reviewed base and head and summarize coverage of **Quality**, **Spec**, and
**Standards**, including material evidence limits.

### Prior feedback and fixes

Include this section immediately after **Summary** for every PR and every
re-review, including approvals. Cover [all prior concerns](../SKILL.md#recheck-prior-feedback)
within scope, regardless of thread status. Link each source where available.
Give both [statuses](#implementation-and-evidence) and their evidence at the
[pinned review SHA](../SKILL.md#pin-the-diff). For a fixed range ending at H1,
report any relevant fix or regression at a different PR head H2 separately.
Label both SHAs and keep H2 changes out of the H1 verdict.

- **Original issue.** State the trigger, expected behavior and current outcome.
  Cite the relevant code, contract or regression evidence.
- **Fix design.** Explain the root cause, who owns the invariant and how the
  fix works from entry to result. Cover other affected paths, new maintenance
  costs and residual risks. Link the walkthrough and any finding. A passing
  regression case alone cannot establish that the fix is sound.

**Highlight each closure by explanation or deferral**, even when you agree.
This includes concerns dismissed as a non-issue, deemed outside scope, or
left for later. Give both perspectives for each item.

- **Reason given at the time.** Attribute and link the original explanation
  and any agreed follow-up. Say when no reason was recorded.
- **Reviewer assessment.** State whether you agree and why, citing the
  current behavior or contract. Explain any residual risk, whether it can
  wait, and how it affects the verdict. Link any corresponding finding.

When no fix was attempted, explain why the design assessment is **Not applicable**
and assess the response independently. If prior feedback or evidence is
incomplete, identify the gap and mark the affected assessment **Not verified**.
Report no prior concerns only after checking the available review history
and full PR discussion where applicable.

### Background and goal

Explain what the affected component does and where it sits in the larger
workflow. Identify the callers, users, or maintainers affected, and describe
the relevant inputs, environments, and existing contracts. Explain why the
change was needed. Give the conditions that expose the defect, limit the use
case, or make a maintenance operation difficult, and explain the consequences.
For a refactor, describe the existing design pressure and the behavior callers
rely on. Cite linked Issues, design docs, investigations, and baseline source
as applicable. Attribute stated motivations and label inferences when intent
is undocumented.

State the intended outcome, scope, and acceptance criteria. Identify material
disagreements or gaps in the requirements. Introduce at least one concrete
case with inputs and starting conditions that readers can follow through both
implementations. Add cases for materially different paths or outcomes.

### Before the change

Walk through the implementation at the pinned baseline for each case. Start
with the real entry point and name the callers and functions or components in
execution order. At each consequential step, explain the input or state read,
the condition evaluated, and the data or state passed to the next step. Follow
the path to the result seen by the caller, user, or operator. Identify exactly
where the limitation, failure, or cost described in the background arises.
For a newly supported operation, show how the baseline handled the triggering
input or which prerequisite prevented that path from existing.

### After the change

Replay the same cases at the pinned reviewed head. Use comparable inputs,
starting conditions, and path labels so the sequence and outcome of each case
can be compared directly. Trace each affected path from entry to result,
showing where the change intervenes, what it executes and in which order, and
how the result follows. Name concrete functions, data fields, and conditions
when they determine the outcome. Include the surrounding calls or stages a
reader needs to see how added, removed, moved, or reused work fits together.

In both walkthroughs, cover the relevant normal path and materially different
branches, including error handling, fallback, retries, and cleanup as
applicable. For code crossing a thread or layer boundary, explain who owns the
data, who writes and reads it, and what guarantees the required ordering and
lifetime. Use a timeline or sequence diagram when the result depends on an
interleaving that is hard to follow in prose. For CI, configuration, or
documentation changes, trace the workflow, consumer, or documented procedure
and its resulting effect. Cite the corresponding source locations at each
pinned revision and identify steps whose behavior remains unverified.

### Actual changes and design rationale

Give each material design change its own item. Point to the relevant steps in
the walkthroughs and explain why the mechanism changes the outcome, or why
the outcome is expected to be preserved for a refactor. Explain the allocation
of responsibilities, interfaces and invariants that affect correctness, and
any material alternatives supported by the evidence. Relate the implemented
scope and results to the acceptance criteria and call out remaining gaps.

### Benefits and costs

Use the baseline case to explain each material benefit and cost separately.

- **Benefits.** Explain who benefits, which behavior or quality improves, and
  when the improvement applies. Cover functionality, performance, resource use,
  or maintainability where affected.
- **Costs.** Explain who bears the additional work or obligations and when.
  Check latency, throughput, memory, shifted work, coupling, operational burden,
  and caller obligations where affected.

Tie both assessments to the baseline and reviewed head. Distinguish observed
results, author-reported measurements, and effects inferred from the code.
For a performance claim, give the workload, platform, metric, and timing
boundary. When a reviewed dimension has no material change, state the
evidence. When an effect is unverified, name the missing evidence and its
effect on the verdict.

### Implementation and evidence

Use Markdown tables under **Quality**, **Spec**, and **Standards** with the
columns **Item**, **Status**, **Evidence or verification limit**, and
**Suggested change**. Give each quality dimension, acceptance criterion, and
repository check its own row, including items with no findings. Use the
requester's language for column headings and explicit status labels.

In **Quality**, give [Architecture optimization](quality-review.md#architecture-optimization)
its own row on every pass. Record the proposal, scope and trade-offs or the
evidence for keeping the design. A **Satisfied** row can still recommend an
optional improvement. Give **Prior concerns and fix design** a separate row
linking to the individual judgments above or explaining why none apply.

| Status | Meaning |
| ------ | ------- |
| **Satisfied** | Evidence establishes that the criterion is met within the reviewed scope. |
| **Partially satisfied** | Evidence establishes part of the criterion. Name the parts that still need verification. |
| **Unsatisfied** | Evidence establishes a defect or a required condition that the change fails to meet. |
| **Not verified** | Evidence is insufficient. Name what is missing and mark any source or behavior that could not be inspected as **Not reviewed** in the evidence column. |
| **Not applicable** | The criterion does not apply to the reviewed change. Give the reason. |

For each row, cite the source and revision of the evidence or name what is
missing. Identify source inspection, actual CI execution, independent
verification, or author-reported results as applicable. Explain the material
impact and the difference from the baseline. For each **Unsatisfied** row,
give at least one actionable change and the behavior or condition it should
restore. Link to the detailed finding when more context is needed.

### Findings and risks

Include all substantiated findings, uncovered cases, introduced risks, and
worthwhile follow-ups in severity order. For Must-fix and Should-fix include
`file:line`, evidence level, triggering case or affected contract, impact,
and a concrete suggestion. Tie defects to behavior introduced or worsened
by the diff or a requirement it leaves unmet. State explicitly when there
are no findings.

- **Must-fix** includes confirmed defects, security or hard-contract
  violations, unresolved requirement gaps, and demonstrated budget breaches.
  Reject a workaround that masks the symptom while leaving the defect reachable
  or shifting it to another supported path. Show the failing condition,
  interleaving, violated rule, or measured breach.
- **Should-fix** includes material test and doc gaps, avoidable coupling or
  duplication with a concrete cost, and missing evidence for important claims.
- **Consider** includes optional improvements and hypotheses with a named
  verification gap. An opportunity to further simplify a sound design alone
  does not block approval.

### Merge recommendation

Explain how the evidence and trade-offs justify the verdict.

- **Approve** when the change meets the goals and contracts and the residual
  costs and risks are acceptable. For an open PR, require a **Satisfied**
  [CI and intervening merges](repository-checks.md#ci-and-intervening-merges)
  check. A target branch advance alone does not block approval. List applicable
  follow-ups.
- **Request changes** for a confirmed integration break, any other Must-fix,
  unexplained scope mismatch, or unresolved missing requirement. The first
  confirmed Must-fix settles the recommendation. Finish the agreed scope,
  close gaps from the [self-audit](../SKILL.md#review-self-audit), and report
  all substantiated findings together.
- **Needs discussion** when the method can work and a contested design choice,
  deliberate scope reduction, or extra obligation needs agreement. Unless
  **Request changes** applies, use **Needs discussion** if required checks
  have yet to pass or the risk of combining the changes remains unresolved.

### Review limits and appendices

- **Review limits** state the scope and pinned revisions, material coverage or
  validation limits, and any opted-in reviewer or verification that could not
  run. State whether the review is partial or complete within those limits.
- **A. Change breakdown** shows the categories, totals, and applicable
  [size warnings](repository-checks.md#change-breakdown).
- **B. PTO-ISA pin** records the result specified by the
  [pin check](repository-checks.md#pto-isa-pin).
- **C. Independent reviewers** records what ran or was skipped and which
  findings were confirmed or dropped when requested. Follow the
  [synthesis instructions](independent-review.md#synthesize-the-results).

## Audit the report

Update the same report after each [review pass](../SKILL.md#review-self-audit).
In **Summary**, state how many full passes covered the reviewed revisions,
what changed on re-examination and why the stopping rule is met or still open.

- Verify a new reader can follow the motivation and the same cases, trigger
  to outcome, in separate baseline and head walkthroughs. Check steps, branches,
  handoffs and citations against each revision. Expand one-sentence explanations
  or missing steps even on approval. Connect design choices and findings to the
  behavior. Explain who gains or pays and when.
- Verify each checklist status against the evidence, distinguishing observations,
  author claims and inferences. Check the separate architecture recommendation
  or rationale and both judgments for each prior concern. Highlight explanations
  and deferrals. Give an actionable change for every **Unsatisfied** item.
- Include all substantiated findings, better implementations and fixes. Check
  how remaining limits affect the verdict. Verify CI and merge evidence before
  recommending approval.

## Publish an authorized review

Use the same audited report for the requester and the GitHub Review body.
Write it to a temporary Markdown file (`REPORT_FILE`) and check that it
includes all report sections, checklist rows, findings and suggestions,
evidence links, and applicable appendices. Use evidence links that PR readers
can open and keep private work notes out of the report. Use separate temporary
files for the request, creation response, readback, and recovery listing.

1. Confirm the repository, PR, posting account (`REVIEW_AUTHOR`), and
   authorized action. Choose `REVIEW_EVENT` and its expected `REVIEW_STATE`
   together.

   | Authorized action | `REVIEW_EVENT` | `REVIEW_STATE` |
   | ----------------- | -------------- | -------------- |
   | Comment or Needs discussion | `COMMENT` | `COMMENTED` |
   | Approve | `APPROVE` | `APPROVED` |
   | Request changes | `REQUEST_CHANGES` | `CHANGES_REQUESTED` |

2. Immediately before posting, [refresh PR evidence](../SKILL.md#refresh-pr-evidence),
   including all feedback. For approval, refresh CI and merge evidence too.
   After any change, audit the updated report and regenerate `REPORT_FILE`.
   Stop if the authorized verdict no longer applies. Create the Review through
   the REST API with `commit_id` set to the pinned review SHA, even if the head
   advances after the check. Include the complete Markdown body, including
   when also leaving inline feedback.
   [Create a review](https://docs.github.com/en/rest/pulls/reviews#create-a-review-for-a-pull-request)

   ```bash
   REVIEW_ENDPOINT="repos/$REPO/pulls/$PR/reviews"
   REVIEW_STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ) &&
     jq -n --arg head "$REVIEWED_HEAD" --arg event "$REVIEW_EVENT" \
       --rawfile body "$REPORT_FILE" \
       '{commit_id: $head, event: $event, body: $body}' > "$REVIEW_REQUEST" &&
     gh api --method POST "$REVIEW_ENDPOINT" --input "$REVIEW_REQUEST" > "$REVIEW_CREATED"
   ```

3. Use the numeric `id` from `REVIEW_CREATED` as `REVIEW_ID`. Fetch that
   Review and compare its raw body, commit, and state with the report file,
   reviewed SHA, and expected state. Give the requester the verified URL and
   reviewed SHA.
   [Get a review](https://docs.github.com/en/rest/pulls/reviews#get-a-review-for-a-pull-request)

   ```bash
   gh api "$REVIEW_ENDPOINT/$REVIEW_ID" > "$REVIEW_JSON" &&
     jq -e --rawfile report "$REPORT_FILE" --arg head "$REVIEWED_HEAD" \
       --arg state "$REVIEW_STATE" \
       '.body == $report and .commit_id == $head and .state == $state' "$REVIEW_JSON" &&
     jq -er '.html_url' "$REVIEW_JSON"
   ```

If the creation response is missing or ambiguous, list all review pages.
Find the unique review submitted since the attempt by the posting account at
the reviewed commit with the expected state and the entire Markdown body.
Use its ID for step 3. With zero or multiple matches, report that publication
is unverified and stop retries and edits.
[List reviews](https://docs.github.com/en/rest/pulls/reviews#list-reviews-for-a-pull-request)

```bash
gh api --paginate --slurp "$REVIEW_ENDPOINT" > "$REVIEW_LIST" &&
  REVIEW_ID=$(jq -er --arg author "$REVIEW_AUTHOR" --arg head "$REVIEWED_HEAD" \
    --arg state "$REVIEW_STATE" --arg started "$REVIEW_STARTED_AT" \
    --rawfile body "$REPORT_FILE" '
      [ .[][] | select(.user.login == $author and .commit_id == $head
        and .state == $state and .body == $body and .submitted_at >= $started) ]
      | if length == 1 then .[0].id else empty end
    ' "$REVIEW_LIST")
```

If a review identified by the creation response has the expected commit and
state but the body differs, update that review's body when authorized and
verify it again. If publication or verification remains blocked, give the
requester the complete report and the specific blocker. Keep the draft
available if GitHub rejects its length or content.
