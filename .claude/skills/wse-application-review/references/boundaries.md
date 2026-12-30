# Module boundaries

## Assign each decision to its owner

**Design.** Distinguish business decomposition from the five execution roles. Python
Application builds programs and runs them. C++ Orchestration builds the graph on the
Host, even with an `aicpu` entry name. Host Runtime validates placement, analyzes
dependencies, plans managed storage and schedules the Calendar. Device Runtime advances
ready work, synchronization and managed transfers. Device Kernels perform tile work,
local cooperation and algorithm-private communication. A C++ return ends graph-building
work only. It gives no device completion guarantee.

Follow public headers, signatures, call sites and actual framework calls. Business
calls form an acyclic graph. Entry depends on business modules, each module on direct
children's public contracts. Shared computation belongs behind its own interface.
An include of another layer's private entry to reuse retrieval leaks that layer's
execution contract. Check the duties performed even if several roles share a file.

| Role | Decisions to find there | Counterexample |
| ---- | ----------------------- | -------------- |
| Entry | Decode and validate once, bind public resources, invoke root business logic | Traverses every descendant to assign scratch offsets |
| MultiLayer | Sequence and branches, activation sources, cache identities, selection generations and resources across children | One ready set substitutes for independent data sources |
| Layer | Select layer algorithm, connect operators, plan local intermediates and boundary transfers | Knows preceding layer number to locate a cache or chooses the future consumer |
| Composite operator | Own a coherent calculation's internal connections, expose consumed results | Forwards root argument numbers or private offsets |
| Leaf operator | Validate targets and deployment, choose algorithm, tasks, blocks, PEs, private communication and computation submissions | Parent constructs the child's compute launch or orders its private tasks |

Composers may submit transfers between direct children, including an Entry actually
performing composition. Only the leaf part constructs compute tasks. Entry is a role
selected once per independently submitted Chip program, once in each participating
child context for grouped execution. Nested calls share the graph and its runtime
Auto Scope. No subprogram registration, Host submit, wait, pool rebind or nested
`ChipTaskArgs`. Verify that standalone and nested calls reuse the same business
implementation by tracing shared logic for Block/PE assignment, argument slots
and submission at each leaf under the same contract, allowing justified protocol
differences and treating kernel IDs alone as inconclusive.
Different signatures, selected endpoints, variant choices and program-local IDs are
legal. Make the selected result explicit. A child probing whether it is top-level to
pick its output is evidence of leakage.

**Advice.** Extract a composition when it has a meaningful result, stable inputs and
outputs and benefits reuse, independent verification or local lifetime management.
Direct calls, loops, typed dispatch, nested MultiLayer and varied depths are all
reasonable. Avoid empty forwarding layers. No required base class, directory depth,
recursive implementation, code generator or separate class per layer.

## Check the business signature

**Design.** Check the root business function too. Follow the ordered categories below,
omitting unused ones. Implementation syntax can vary.

1. Inputs are read-only activations, weights, prior candidates, selections or caches.
2. Outputs are caller-supplied targets. Write the promised range without depending on
   old contents or rebinding to private storage. A target can still lack a physical
   address until planning.
3. Inouts read and update existing contents. Trace aliases, ranges and versions.
   Persistence describes lifetime, never a separate State argument or automatic write
   permission. A persistent cache can be an Input and temporary normalization an Inout.
4. Params contain typed algorithm values such as token counts and lengths.
5. Pass authorized placement, per-core Workspace views and necessary explicit sync
   group IDs separately as needed. Expose only topology and co-location constraints,
   byte/alignment/lifetime needs and membership, order, PE and sharing requirements.
   Reject a generic or recursively nested resource bag containing descendant internals.

Look for named framework Tensors, legal views and ordered arrays of independent
Tensors. A stable, reusable, inseparable field group of one direction is valid, e.g.
compressed data plus its immutable interpretation when both are read. Avoid arbitrary
maps, custom TensorList or cross-SRAM DistributedTensor, all-layer optional contexts,
untyped pointers, physical addresses, kernel IDs, counter pointers, predecessor lists,
Host bindings or executable contexts smuggled through data or resources. A descriptor's
`const` gives no proof of device direction. Follow each argument to actual accesses.

Computations write explicit targets. Returning business Tensors or Tasks hides placement
or scheduling. Pure helpers may return views, resource requirements or layouts. Local
task handles needed for a particular protocol stay local. Check fatal errors propagate
before more construction or submission.

## Find the owner of each result

**Design.** The innermost composer containing the producer and *all* consumers
supplies a graph-internal target. For external data the Host supplies storage and
Entry binds it. Distinguish the physical owner of a window from the composer that
chooses a named logical target within it. An external backing allocation gives no
authority to wire its internal results from the Host.

For each value and version, compare standalone observation, nested execution with
observation on and off, and optional sibling consumers enabled and disabled where
supported. Mark hypothetical changes separately. Record one row per distinct case,
accepting preauthorized aliases and valid external ranges without requiring a
preassigned physical address, but never infer prior authorization from a result
filled in afterward.

`producer | actual readers including observers | first common composer or external
caller | physical backing | actual declaration | target authorized by the caller before
the call | actual leaf write | was the output rebound afterward?`

Walk up from the producer until the first scope covers every reader. Trace each
descriptor through aliases to the submitted view and actual store. Check whether a
claimed observer reads it. Distinguish an unused output from a required side effect.
If two results are produced together but only one gains a sibling reader, only that
result may need to move outward. A separate observation copy can leave the original
local. Budget any extended lifetime. Report each mismatch and its correct boundary.

A producer declares accepted count, shape, dtype, stride, shard order, valid length,
alignment, placement and delivery capabilities. Compare the caller's target with
both ends. Share fixed constants or simple formulas. Complex formulas can be pure
helpers. No mandatory per-operator inference API.

Track capacity, actual writes, reads and notified ranges independently. An upper-bound
Top-K target plus produced count can work if every reader honors that count and the
delivery protocol covers its claim. A reader of the whole allocation needs proof for
the tail. Try a shared legal layout first, then a supported transfer or explicit
conversion. Moving bytes alone cannot cast, reorder or reduce.

**Change probes.** A private tile change should affect leaf implementation and possibly
published requirements. A row-to-column output change can legitimately affect the
public contract, direct composer and downstream readers. A new reader may require
longer retention. A new graph boundary changes external binding and wiring. A new
permutation should flow from deployment. Locate duplicated decisions when more code
must change, then verify whether a public guarantee actually changed.

## Detect wrappers by effects

**Design.** Expand renamed functions, aliases, macros, constructors, decorators and
indirect calls. Ask what application decision remains if the framework call is
inlined. Check the following migration pairs in both directions.

| Pattern to remove from application code | Direct responsibility and evidence to preserve |
| --------------------------------------- | ---------------------------------------------- |
| Frame or Workspace allocator wrappers such as `allocate_frames` and `allocate_workspaces` | Host allocation, borrowed ranges, initialization, C++ layout and release |
| Per-child `prepare`, `arguments`, `NativeBindings` | External Host preparation and TaskArgs, named internal calls with directions, variants, shard order and validation |
| `Composition`, `graph.call`, per-core tail chains or blanket manual dependencies | Ordinary calls, Auto Scope and accurate accesses, including indirect effects and genuine control |
| `orchestration::submit` or `orchestration::define_group` forwarding | Native task and group calls, same variant, block arguments, member order, coordinated IDs, rebinding and errors |
| Host execution enumerating descendant kernels, mutable layer-index ID rewriting | Module build contributions and verified bindings per call, including weight format and precision |
| Child register, submit or wait | Outer Run management and real handoff across graphs |

A renamed forwarding API still violates the boundary. Weight sharding, validating
placement or candidate provenance, calculating layouts and composing algorithms add
domain meaning. Operator-local `prepare_tables()` may still prepare private collective
tables. Inspect whether it also allocates or manages an entire deployment. Removing an
old wrapper or ordering edge requires equivalent visibility, cleanup, publication and
last-reader proof. If the runtime cannot express a required guarantee, report the gap
instead of assuming automatic equivalence or recommending a compatibility branch.
