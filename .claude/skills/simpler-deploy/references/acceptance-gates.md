# Acceptance gates

## S4–S6. Before implementation

Keep each trial in a separate source tree. Use only authorized inputs.
Exclude history, prior solutions, evaluator fixtures, feedback and sibling
outputs from blind author contexts. Baseline builds and measurements may
precede design. Keep their caches and logs separate from candidate runs.
Save the first design before receiving feedback. Link the source revision,
input and interface digests, proposed [placement](placement-design.md),
handoff rows, per-role resource ledger and applicable
[replica proofs](sram-initialization.md#reusing-static-replicas).
Use a named self-review or an independent reviewer for complex work.
For a blind trial self-review until both first snapshots are frozen.

Record one verdict and evidence location per check below. PASS requires
a concrete witness. FAIL or UNVERIFIED blocks implementation for that edge.
Global optimization bounds are reported separately from per-edge feasibility.
Use N/A only with a reason tied to the agreed scope. Proposed addresses
may use allocation-relative ranges before execution. Runtime measurements
are separate obligations and cannot be marked passed from a plan.

1. Every active role and operand has an owner, shard and execution site.
2. Maps cover all required shards and preserve arithmetic and order.
3. Every retained transfer has independent evidence. Compare the current
   subset and [full role domain](placement-design.md#compare-role-domains).
   Reject a zero-excess result if its slot inventory or exclusions lack proof.
4. Weight placement, replicas, failure handling and last-reader lifetime agree.
5. Every reservation serves a role or documented alignment requirement.
6. Freeze dependencies, ABI, returned fields, cleanup ownership and test
   import boundaries. Record original node IDs via the public test launcher.
7. Each applicable acceptance check has a planned positive and negative control.

Resolve failures and retain revisions. Freeze the first complete source
including untracked source before the first candidate build or test.
Use write-once snapshots with recorded hashes. Store evidence outside
source paths and verify digests before independent review. Save the original
command, exit status, logs and source digest for every attempt. Distinguish
author corrections, outside hints and independent review findings.

## S7. Before accepting results

Run each control against the same checker used for the real invocation.
Run collection and execution from the normal repository entry without
import shims. Compare collected and executed node IDs including added
composition tests. Reject missing nodes, collection errors, child failures
and unexpected skips even if the parent exits successfully. Keep direct
calls as supplemental evidence.
Start from a passing fixture. Change only the target property and require a
diagnostic identifying the injected fault. An unrelated exception, collection
failure or a checker that accepts both samples invalidates that check.

| Check | Mutation that must fail |
| ----- | ----------------------- |
| Physical locality | Move a compute operand to a peer with the same offset. |
| Shard coverage | Substitute a different local shard with identical shape. |
| Delivery | Inject an avoidable copy and a locally optimal subset that excludes a cheaper legal slot. |
| Replica | Change content at the same address, reuse a released range, fail initialization, end ownership early or switch Workers. Exercise each independently. |
| Resource use | Reserve an inactive role's unused payload. |
| Dependencies | Add a path between independent branches in either direction. |
| Lifetime | Recycle an indirect input before the final consumer drains. |

Include successful reuse, replay and changed-input rebind against a fresh
invocation. Reconstruct actual mappings independently and compare with
the frozen design. Reconcile every divergence and rerun the affected
[acceptance matrix](deployment.md#acceptance-matrix). Keep first-pass
results separate from corrected results. Do not certify unobserved paths.
