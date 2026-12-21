---
name: simpler-deploy
description: Refactor and compose deployment of existing Simpler operators and layers while preserving their in-core computation, native ABI and numerical acceptance. Use for restructuring an existing Simpler library's preparation, placement, dependencies and launch boundaries.
---

# Deploy existing Simpler operators

The specified Simpler revision is the sole baseline for computation,
deployment and numerical acceptance. Trace its kernels, active callers, public
interfaces, fixtures and CPU references. Record a separate runtime revision
only when the integration branch differs. Use the same operator variant
throughout the comparison.

## File structure and naming conventions

Trace the requested root through Python bindings and C++ calls recursively.
Distinguish child operators from local helpers and independently schedulable
stages. Read [deployment contracts](references/deployment.md) before editing.

| Path relative to an operator or layer | Responsibility |
| ------------------------------------- | -------------- |
| `program.py` | Encode complete Host inputs, allocate and upload them, compile, register and launch the root. |
| `kernels/incore/kernel.cpp` | Keep existing computation, communication and device ABI here when the component owns compute. |
| `kernels/orchestration/deploy.py` | Expose `prepare()` to bind inputs, protect live storage and reserve outputs and workspace. Compose child preparations without uploading, launching or slicing by rank. |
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
The invocation supplies source revision, writable operator/layer paths, platform,
runtime, topology, public entry and validation owner. Resolve
imports within that Simpler revision, including independently reusable native
operators already available there. Pin operator reference and runtime integration
base separately when they differ. Compare their relevant kernels/callers/cases;
a newer runtime capability does not authorize replacing the selected operator
variant or numerical contract.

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

An independent operator, composite operator or full layer must issue **one L3
Run and one NEXT_LEVEL computation node**, with exactly one Chip dispatch per
participating Device. For four Devices the synchronous counts are one root
submission, one grouped node, four dispatches and one final wait. Async
callers may own the final wait. Keep every internal stage, child and transfer
inside the same graph. No intermediate Host wait, intermediate readback for
resubmission, or fallback to staged execution. Record independent external
predecessors separately. Check each layer of a chain individually.

Use the [deployment checks](references/deployment.md#whole-case-acceptance)
as release criteria for every affected case and mode.

1. Replace in place. Migrate callers, then delete redundant entry points,
   unused parameters, aliases and test-only deployments. Extend existing tests.
2. Keep work together. Bind logical shards, addresses, strides and Core
   placement in orchestration. Load, initialize and transform in the consuming
   kernel. Never submit per-field copy, bind or zero tasks.
3. Preserve math and precision. Record changed instructions and verify output
   order, storage types, reductions and rounding against the original checks.
4. Prefer public collectives. State source, destination, payload bytes and why
   each remaining direct peer access requires point-to-point semantics.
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

Compile and simulate the changed standalone operators, their real composite
paths and the full layer. Commit each accepted milestone. Record missing
measurements as unverified and keep numerical failures visible.
