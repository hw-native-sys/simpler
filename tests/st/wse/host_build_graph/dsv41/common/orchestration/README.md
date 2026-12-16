# Native orchestration composition

These test-library helpers compose existing native operator orchestration entries.
They neither compute payloads nor choose an operator algorithm, partition,
physical placement, Group membership, kernel ID or layer order.

## Files

- `composition.h`: `Composition`, `CompositionConfig`, `joined`, explicit
  `call`/`fence` and source-preserving `step`/`transfer`/`gather` conveniences.
- `submission.h`: real task submission, argument/dependency preservation and
  completion dependencies between tasks reusing a Core.
- `native_arguments.py` / `native_arguments.h`: capture original Host argument
  builders without dispatching; generate direct C++ Args constructors in the
  caller's build directory. Preserve Tensor tags, shapes, strides and scalar
  bits using root windows plus relative offsets. Each constructor verifies its
  arguments against the original Host fingerprint before calling the operator.
- `prepared.py`: pending logical outputs paired with the original native deployment.
- `sram_reservation.py`: aligned, permanent reservations on each actual physical
  Device/Core. Operators identify proven unused prefixes; common checks the resulting
  reservations. Adopt original GM allocation cursors; do not reuse lifetimes.
- `counter_fence.cpp`: one arrive per participating Device, followed by a wait
  whose threshold is passed as a scalar by the composing orchestration.

## Ownership and configuration

Create a fresh `Composition` for each Device-native invocation. Its Core tails
and control-task chain belong to that object; a scoped thread-local pointer only
routes an imported operator's submission back to the active call. Normal returns
and exceptions clear that pointer. No Worker or device allocation is owned here.

The layer supplies physical counter participants, a one-PE control placement,
fence kernel ID and namespace, transfer/gather entry callbacks and argument
constructors. Python supplies the ordered physical Core windows, bounded GM
window and additional root scalars. Common contains no L0 topology,
control Core, fixed four-Device threshold or operator registration list.

The layer keeps its concrete imports, ID remapping, deployment policy, explicit
branch/join graph and synchronization sites. Each operator prepare owns its
source partition, private placement/layout, allocation requests and actual bindings.
Producers expose logical output keys; consumers resolve them without requiring
the layer to decode physical owner numbers. Reserved prepare returns a thin
`Prepared(native, outputs)` record; active explicit-offset interfaces retain their
native deployment objects. Neither form executes compute or proves completion.
L0 is a consumer at `layers/l0_swa`, not a prescribed model layout.

Generated constructors are build inputs, not uploaded parameter tables or a
stage interpreter. Their cache identity includes relative bindings, layout,
scalar bits, declarations and family mappings; the layer also keys compilation
by source closure, toolchain, native signature and registered child binaries.
Changing weight values alone does not require rebuilding unchanged bindings.
Generate empty argument lists for absent optional communication phases while
preserving their required dependencies and fences.

Reserve SRAM from actual per-Core cursors, selecting a safe aligned base on all
participating Cores. An upstream alias avoids a duplicate input allocation only
when all original access ranges and initialization allow it. Keep fixed internal
holes, required staging, peer regions and observations. Do not subtract tensor
size from an arena cursor or reclaim a live producer. Continue original GM
allocation cursors, including communication payloads and metadata.

## Synchronization contract

`call()` submits the existing native orchestration and returns its real TaskIds.
It preserves incoming and source dependencies, selected PEs, Block arguments,
Group bindings, predicates and early-resolution settings. Merge dependency lists
before the single allowed `set_dependencies()` call on a fresh Args object.

Tasks reusing a Core depend on its previous native task, including common transfer
and control kernels. Disjoint Core branches remain independent. Cooperating tasks
that must meet at one Group barrier require disjoint Core placements and runnable
members; do not add completion edges between those peers.

`fence()` submits the shared counter kernel with exactly one PE per Device and a
threshold equal to the explicitly configured participant count. Every participant
must reach the matching boundary. The control-task chain preserves fence order.
It uses independent counters, outside the eight Device-local Group IDs. It does
not make a missing member ready or establish a barrier at every `call()`.

Keep the original publication/consumption/reuse edges. `step()` is `call()` plus
`fence()`; two-phase helpers retain publication and consumption fences. Choosing
these convenience methods must follow the source dependency graph rather than
adding synchronization to make a numerical test pass.

## Acceptance

The full-size L0 case runs the same binding twice and checks the original golden,
communication observations, actual Core/PE placement, complete native barriers,
Q/KV independence and ordering of every pair of tasks sharing a Core. It checks
disjoint SRAM reservations, the omitted residual prefix, original Host binding
fingerprints, stable compilation identity and zero GM argument-table bytes. Compare
normalized task dependencies and synchronization bindings with the validated
pre-extraction recording; Host durations are observations, not hardware cycles.
