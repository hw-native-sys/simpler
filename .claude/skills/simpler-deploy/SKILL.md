---
name: simpler-deploy
description: Refactor and compose deployment of existing Simpler operators and layers while preserving their in-core computation, native ABI and numerical acceptance. Use for single-submit composition, WSE SRAM initialization, placement, dependencies and removing static preparation tasks.
---

# Deploy existing Simpler operators

## Before editing application code

For version 2.2 read [placement design](references/placement-design.md) and
[acceptance gates](references/acceptance-gates.md). Steps 1–3 produce a
saved design. Pass the design gate before step 4, including for a pilot.
Read the target application's README and any deployment acceptance
document it links, including `DEPLOYMENT_ACCEPTANCE.md` when present.
Add its required modes, numerical checks and graph targets to the
acceptance matrix. In a blind trial the evaluator owns any withheld
case-specific checks and reports them separately after the freeze.

Derive the physical universe independently of any existing rank map.
Before coding, run the [assignment check](references/placement-design.md#compare-role-domains)
and save its input, result and witness for each resident edge in scope.
Use an executable constrained alternative for coupled or fanout costs
that cannot be represented by independent one-to-one assignments.
A scope limited to one chain still needs real producer and consumer evidence
at its boundaries. Record excluded callers and do not claim full-layer coverage.
Keep evidence outside the application unless the caller requests otherwise.

## Plan from the actual invocation

Use the selected operator and numerical contract throughout. A comparison
implementation can itself contain deployment defects. Before editing, record
the target branch and merge base, ordered dependency tips, application HEAD,
comparison revision, numerical reference and available source deployment.
Verify each required ancestor with `git merge-base --is-ancestor`. For a port
or squash, verify the equivalent API and behavior on the integration tree.
Diff from the dependency tip to isolate application changes. Parallel PRs
explain intent but do not excuse a defect in imported code. Trace source
binding behavior without importing obsolete interfaces or instructions.
In blind trials the coordinator performs these history and diff checks.
Authors use the supplied provenance record and verify the current tree
without reading history.

Work in this order. Keep evidence per entry, mode and placement. Return to
the indicated step on failure and repeat every affected downstream check.

| Step | Inputs and required result | Retry |
| ---- | -------------------------- | ----- |
| 1. Freeze | From public entries, source and CPU cases, record active standalone, composed, layer and cross-layer paths, input hashes and [baseline observations](references/deployment.md#whole-case-acceptance). Inventory task roles, mixed kernels, Blocks, placements and dependencies. | Resolve missing modes, mismatched inputs or ambiguous references before comparing. |
| 2. Plan handoffs | Using the source graph, follow each operand to its actual access. Write the [physical handoff table](references/deployment.md#physical-handoff-check) before choosing which tasks to remove. Preserve logical shards, reductions and output order. | Return here for remote computation, wrong shards, missing payloads or unintended ordering. |
| 3. Plan resources | From those consumers assign work, weights, outputs, communication, per-role reservations and lifetimes. Reconcile the [resource ledger](references/sram-initialization.md#role-and-interface-audit) with the ABI. | Replan for unexplained space, stale state or unsafe reuse. Revisit step 2 if placement changes. |
| 4. Implement | From the approved design and both tables build one deployment. For each removed task or embedded operation identify its former bytes, new delivery path and completion edge. Delete dead interfaces throughout the call chain. | Restore any lost behavior through steps 2–3. |
| 5. Exercise | Run the [acceptance matrix](references/deployment.md#acceptance-matrix) on independent operators, real resident chains, full layers and affected callers in that order. Use actual submissions for validation. | Fix selection leaks at test ownership, discrepancies at their first failing stage. Rerun the matrix. |

For local L3 WSEsim HBG with fixed SRAM, read the
[SRAM initialization guide](references/sram-initialization.md) before planning
storage. Apply these boundaries to standalone and composed calls.

| Stage | Responsibility |
| ----- | -------------- |
| Host preparation | Resolve logical shards, placement, actual views, future outputs and ordered peer addresses from one layout. |
| H2D initialization | Write static inputs, weights, bias, scales, metadata, tables and stable padding to final consumer SRAM before launch. |
| Native orchestration | Use the same views to construct tasks, Groups and true data and reuse dependencies. |
| Device execution | Compute, communicate, synchronize and handle values that depend on runtime results. |

Require a compute, communication or runtime dependency for each retained
task. Remove static Directory, Bind, Copy, Zero, Padding and address
publication work, including equivalent code inside compute kernels. Keep
necessary conversions with the producer or consumer. Do not move model
work or transfers of computed values into Host preparation.

## File structure and naming conventions

Trace the requested root through Python bindings and C++ calls recursively.
Distinguish child operators from local helpers and independently schedulable
stages. Read [deployment contracts](references/deployment.md) before editing.

| Path relative to an operator or layer | Responsibility |
| ------------------------------------- | -------------- |
| `program.py` | Own input encoding, allocation, the outer initialization batch, compilation, registration and root launch. |
| `kernels/incore/kernel.cpp` | Keep existing computation, communication and device ABI here when the component owns compute. |
| `kernels/orchestration/deploy.py` | Expose `prepare()` to bind inputs, protect live storage and reserve outputs and workspace. Register child initialization in the caller’s batch without transferring or launching independently. |
| `kernels/orchestration/deploy.h` | Define `<name>::deploy()` for the complete reusable deployment. Expose `deploy_<stage>()` only where callers need finer scheduling. |
| `kernels/orchestration/orchestration.cpp` | Export the existing runtime configuration and entry symbols for independent launch. Create the root graph and invoke the shared deployment or compose children directly at the layer root. |
| `kernels/orchestration/layout.h`, `layout.py` | Optional private layout and ABI definitions. Add only the sides needed and keep shared offsets consistent. |

Keep `kernels/` limited to `incore/` and `orchestration/`. Choose files by role.

- A leaf operator owns its partitioning, placement, Groups and task submissions.
- A composite operator exposes the same public contract and wires children's
  views and dependencies. Keep any computation it owns in its own `incore/`.
- A layer owns the outer submission boundary. Add a layer `deploy.h` only for
  reusable composition. Keep single-use wiring local to the root. Pure
  composition needs no `incore/` or placeholder kernel.

Keep case setup, references and tests in the existing case hierarchy using
`application.py`, `golden.py` and `test_<name>.py` for their respective roles.

## One computation and one deployment

Refactor the existing `deploy.py`, `orchestration.cpp` and necessary `program.py`
in place. Each operator has one computation implementation and one deployment
implementation shared by its standalone entry and compound callers. Include
`deploy.h` directly from both callers. Do not add a second `native_deploy.py`,
`native_entry.cpp`, in-core wrapper implementation or parallel `native_*` API.
Moving two deployment algorithms into one file or selecting them by a mode flag
does not satisfy this rule.

Normalize complete Host inputs and upstream resident views at the binding
boundary. Both forms share the same deployment operations. The standalone
entry calls `deploy()`. A parent may call it or interleave the same
[`deploy_<stage>()` functions](references/deployment.md#stage-level-composition)
with other work according to actual dependencies. Preserve active mathematical
modes and caller semantics.

When consolidating an existing draft, remove its newly introduced duplicate
paths and update every affected caller. Compare against the pinned baseline
before deleting files: independently supported baseline operators and genuinely
shared framework components are not duplicate paths merely because their names
contain `native`. Keep deployment policy in the operator and generic transport,
argument packaging and composition in the shared framework.

Read the selected checkout's AGENTS.md, CLAUDE.md, rules and public runtime APIs.
Record writable paths, platform, runtime, topology, public entry and validation
owner. Resolve imports in that checkout and reuse its native operators.

## Establish the existing execution contract

Read the caller, public program and orchestration together with its in-core
entry and cases. Record actual argument order/dtypes/shapes/strides, selected
compile modes, mathematical partitions, placement, communication, intermediate
storage, output owner order and launch/wait boundaries. A standalone case may
select different modes from the layer: preserve each active caller explicitly.

Preserve the algorithm, reduction order, quantization, rounding, conversions
and original thresholds. Loads, address resolution, layout transforms and
communication may change. List the actual instruction changes and demonstrate
numerical equivalence with independent CPU references.

Derive the new graph from the existing Simpler graph, including its real
producer/consumer and reuse edges. Reuse public computational components;
reshape their deployment boundaries rather than reconstructing their mathematics.

## Author, review and verify

Use one writer per operator/layer scope. A delegated author receives this skill,
the specified existing Simpler source and native framework APIs, without other
implementations as a specification. When reviewing an existing draft, establish
the baseline contract first, then treat the draft as an untrusted patch. The
main agent owns shared framework fixes, integration acceptance and skill updates;
operator/layer corrections remain with delegated authors when requested.
For delegated restructuring, use a fresh author with only this skill, its
reference, the selected existing Simpler source and public framework APIs.

Keep changes local to the requested dependency chain and retain active callers.
Prefer ordinary named functions and direct bindings over wrappers, mode flags
or implicit alternate algorithms. A compound failure must stay visible.

## Required acceptance for every public invocation

For a single-submit target, each operator, composite or layer must issue **one L3
Run and one NEXT_LEVEL computation node**, with exactly one Chip dispatch per
participating Device (or one direct L2 dispatch on a single Device). For N Devices in a grouped L3 submission, the synchronous counts are one root
submission, one grouped node, N dispatches and one final wait. Async
callers may own the final wait. Keep all runtime stages, children and payload transfers
in that graph. Count static H2D separately. No intermediate Host wait, intermediate readback for
resubmission, or fallback to staged execution. Record independent external
predecessors separately. Check each layer of a chain individually.

Use the [deployment checks](references/deployment.md#whole-case-acceptance)
as release criteria for every affected case and mode.

1. Replace in place. Migrate callers, then delete redundant entry points,
   unused parameters, aliases and test-only deployments. Extend existing tests.
2. Keep work together. Reuse upstream views. Resolve static work before
   launch and justify each dynamic task against the original data flow.
3. Preserve math and precision. Record changed instructions and verify output
   order, storage types, reductions and rounding against the original checks.
4. Require zero direct remote reads and writes by WSE application computation.
   Deliver cross-Core payloads through verified shared communication primitives.
   A visible address, an ordered producer and a local operand are separate checks.
5. Apply WSE kernel rules to all Device code, including transport kernels.
   Use available TileOps for contiguous tiles of at least 64 bytes. Avoid
   redundant stores and explain PE0-only work. Use TMOV where applicable,
   never GMOV. Restrict CellReg to M32, M16 and N8.
6. Derive every physical address, participant list and launch from one
   logical Block mapping. Test reordered Devices, non-contiguous Cores and
   different producer and consumer placements.
7. Protect live inputs and fixed regions before dynamic allocations. Check
   actual ownership and ranges through the last reader.
8. Trace every affected caller and supported mode. Verify ABI, lifetimes,
   invocation counts and independent CPU Golden separately. Compare the
   complete case before and after, including replay and changed inputs.

Compile and simulate the changed standalone operators, real composite
paths and any full layer in scope. Follow the caller’s review and commit boundaries. Record missing
measurements as unverified and keep numerical failures visible. Do not certify
the migration while a required check is failing or lacks evidence.
