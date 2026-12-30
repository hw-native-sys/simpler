---
name: wse-application-review
description: Review Simpler WSE Host Build Graph application code for design conformance. Use for audits or re-reviews of new and refactored operators, compositions, layers, models, PRs, commits or diffs, including DSv4.1. Excludes general PR administration and implementation work.
---

# Review a WSE application

Judge the implementation independently. Reconstruct what a real submission does, including
what its kernels read and write. Author claims, development instructions, names, migration
status, passing tests and existing examples cannot establish conformance. Review only,
unless the user also asks for edits or publication.

## Establish the claim and the boundary

- For a PR or range, identify the intended base, merge base and exact head. For a commit
  identify the comparison parent. For a patch or local changes distinguish supplied,
  staged, unstaged and new files. Inspect both revisions, including deletions, moved
  logic and unchanged consumers. Use e.g. `git diff --find-renames <base>...<head>`
  for a PR and `git show <rev>:<path>` to read that revision without switching branches.
  With only a snippet, name the missing context and limit attribution.
- For a named function, operator, composition, Layer or MultiLayer, audit the whole
  requested behavior even without a diff. For new code, find its integration and
  independently specify the required result. For a refactor, compare responsibilities
  and observable effects before and after, including errors and last use.
- Identify actual entry points, graph cuts, variants, Worker level, devices and intended
  endpoints. Count submissions, waits and consumers. A call, a layer and a preparation
  batch can each span a different scope from a Run. State exclusions and uncertainty.
- For a re-review, pin the new revision, map each old finding to current code and
  evidence (fixed, open, partial, superseded or unverified). For deleted calls trace
  the old interface to its actual consumers. Verify each obligation was retired or
  preserved in a replacement. Recheck moved violations, lost guarantees and regressions.

## Choose checks for the code path

Use the linked rules for every responsibility crossed by the traces. Expand as new
evidence appears. A leaf review normally crosses its caller, build and execution paths.
A complete application review needs all relevant paths, even ones missing from the diff.

| When checking | Read |
| ------------- | ---- |
| Ownership, composition, signatures, hidden wrappers and migration | [Module boundaries](references/boundaries.md) |
| Program selection, build, Host, Entry, batches, failures or handoff | [Program and Run](references/program.md) |
| Tensor placement, Workspace, Graph Pool, groups or peers | [Resources](references/resources.md) |
| Task submission, dependencies, transfers, device accesses and completion | [Execution](references/execution.md) |
| WO, HC FFN, C1, C2 or other DSv4.1 model paths | [DSv4.1 cases](references/dsv41.md) |

**Design** marks a required application contract under the stated conditions.
**Path** marks a framework capability or restriction. Follow the selected API to
its implementation and guards in the reviewed revision. Verify platform, Worker
level and topology. Separate a capability gap from application misuse. If the path
cannot be verified, state the gap. **Advice** is a preference, **Example** illustrates
a choice, and **Proposal** describes future work. Never enforce example names,
sizes, IDs, file trees or proposed APIs. Accept equivalent guarantees with evidence.

## Prove or disprove each contract

1. **Trace forward.** Start with real callers, build registrations and the selected
   Run. Follow imports, includes, generated mappings, templates, callbacks, aliases,
   conditionals and wrappers into Entry, child calls, concrete submission, actual
   kernel or transfer, and all downstream reads through release. Search both definitions
   and callers, e.g. `git grep -n -e '<symbol>' <rev> --`. Resolve indirect dispatch by
   matching the submitted ID to the registered binary. Inspect bodies and error exits.
2. **Trace backward.** From every relevant output, mutation, notification and release,
   identify the writer, all readers and forwarders, required version, storage owner,
   initialization, last use and exact event permitting each action. From each leaf
   access, including table lookups and remote side effects, recover the original
   allocation and authority. Reconcile actual bytes and direction with declarations
   at *each* call. Include resources acquired before dispatch and retained after return.
3. **Compare the two traces.** For each distinct path keep a compact record such as
   `field/version → root + endpoint + byte ranges → declared/actual accesses →
   ordering/visibility evidence → last user/release`. Trace decisions too. Who sets a
   private offset, variant, predecessor or group order, and which other modules must
   know it? Inspect hidden helpers and crossing points outside the edited files.
   Compare each Host-side handoff with the real C++ connection, including unused
   bindings. Record ownership per value and reader set, separating physical backing
   from logical targets. Cover reachable variants or justify equivalence and mark gaps.
4. **Try to break your conclusion.** Change one legal assumption at a time, e.g. nest
   a standalone leaf, swap a private algorithm, remap ranks, shorten the valid prefix,
   add a reader, delay a DMA, run twice or replace a binding after failure. Remove
   observation outputs and re-evaluate target ownership in every branch. Identify
   the first invalid read, unauthorized decision or lost guarantee. Seek contrary
   evidence such as a guard, alias proof, earlier dependency or a path that is actually
   unreachable. Distinguish demonstrated defects from tests worth adding.
5. **Check evidence.** Compare with golden results computed independently from logical
   inputs. Inspect actual graph edges, memory ranges, IDs, rejection sites and explicit
   completion events. Use isolated positive and negative cases where practical within
   scope. Timing, sleeps, an unchanged default mapping and a downstream reference fed
   from the tested output cannot establish correctness. Separate performance evidence.
   State which checks ran, revision, configuration and limits. Never infer a run
   from source, CI status or a design example.

Before concluding a complex review, compare standalone and composed paths and key
branches. Give separate evidence or gaps for each handoff, actual leaf reuse through
submission, ownership and safety of resource layouts, data versions and execution
exits including failures. A finding in one category cannot settle another.

## Report the decision

Lead with the important findings and decision in the user's language. Give separate
**structural conformance** and **execution correctness** judgments. Use **Conforms**
(positive evidence for applicable obligations), **Needs correction** (proven violation),
**Cannot confirm** (missing decisive evidence) or **Not applicable** (show why).
Distinguish static proof, observed runtime results and untested claims. A green run can
coexist with a structural blocker. Missing test execution alone proves no defect.

- For each issue give severity and blocking status, scope and origin, exact revision
  and file:line or symbol, a short decisive code excerpt, and the applicable rule
  under its heading in this skill. Show the caller-to-effect chain, trigger, mechanism,
  concrete impact, minimal repair at the responsible layer and how to verify it.
  Include a small illustrative change only if useful. Label sketches as such.
- Separate **new or worsened**, **pre-existing within the requested scope**, and
  **unknown origin**. Mark **hidden wrapping** and **cross-module leakage** wherever
  they occur, naming both ends. Keep unrelated historical observations separate and
  non-blocking. Explain when a changed caller newly exposes an old defect.
- Prioritize high severity for wrong results, invalid access, hangs or premature reuse.
  Mandatory boundary violations can block design acceptance even at medium severity.
  Keep optional improvements separate. State whether an inherited issue blocks the
  requested target, the change itself or neither. Do not turn uncertainty into a pass.
- Give a verdict and source location or explicit evidence gap for each applicable
  area. List each distinct misplaced handoff and target with its correct owner,
  even if they share one helper. Summarize the smallest
  decisive checks. For a clean result show the traced path and the counterexamples
  ruled out. For a re-review include disposition and fresh evidence per prior finding.
