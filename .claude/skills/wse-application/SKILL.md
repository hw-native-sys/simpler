---
name: wse-application
description: Design, implement, refactor or review Simpler WSE host_build_graph (HBG) applications. Use for new and existing operators, standalone and composed execution, layers and multi-layer graphs including DSv4.1.
---

# Design WSE applications

Use this skill for design decisions on both paths. An unmigrated WSE implementation can establish behavior, numerical requirements and real constraints. Never use its structure as a template. Check framework support against the target revision's APIs.

## Follow one Run

```text
Host
  Python Application   Build: collect child Kernels, compile one Entry per program
    |                  Host: register the program, deploy data and storage
    | submit one Run
    v
  Host Runtime  ---- invoke ---->  C++ Orchestration
    |           <---- Tasks -----    Entry → parent → child compositions or leaves
    | infer dependencies             Parent: choose destinations and transfers
    | plan managed storage           Leaf: bind Views, assign Blocks and PEs
    | send each Core its Calendar
    v
Simulated device
  Device Runtime   Check readiness and waits, advance managed transfers
    | dispatch according to the local Calendar
    v
  Device Kernel    Compute on Core PEs, cooperate and communicate as needed
```

Build can run ahead of time. Entry validates and decodes arguments once per submission, binds any Graph Pool and coordinates shared groups. Parents call direct children as ordinary C++ functions and may submit transfers between them. Leaves submit compute Tasks.

Returning from a child or Entry ends only that part of graph construction. Device work may not have started. WSEsim simulates device execution with Host threads. The Python Host waits for Run completion before checking outputs and handing off or reclaiming storage.

## Derive the dataflow before writing code

**New operator.** Start from the requested outputs and state changes. Work backwards through the equations to the inputs. Mark branches that can start independently and where their results meet. Establish numerical order, precision, valid lengths and placement constraints. If there is no fixed Kernel ABI, derive it after deciding where the work runs. A supplied Kernel constrains only the interfaces and behavior it actually fixes.

**Refactor.** Trace standalone and nested callers forward, and actual reads, writes and waits back to their producers. Preserve observable semantics, public contracts and explicitly fixed ABIs. Identify which private signatures, intermediate layouts and task boundaries can change. Redraw the flow without old wrappers or submission order. Identify hidden consumers, aliases and publication guarantees before removing anything.

**Before coding on either path**, [check ownership and reuse](references/migration.md). Repack private storage within budget, change a Kernel slot or remove a debug read. Each change should stay with its owner. Trace one concrete request through the graph.

- Map each value to a producer, generation, dtype, shape, strides, valid bytes, direction and last reader. Track mutable state separately. A later layer can consume an earlier cache and a more recent selection.
- For each communication domain, derive one ordered `rank → (device, core)` mapping. Map shard and replica indices to consumers explicitly across different rank spaces. N shards across Cores are N Tensors. A logical rank need not equal a Core ID.
- Decide which results escape the Run. For each internal edge, choose a destination, access permissions, readiness condition and safe reuse point. Check per-Core peaks and alignment. Then define the operator arguments, leaf slots and external signature. Implement a leaf and connect it through its real caller. The [two-shard example](references/example.md) works through these decisions.

## Choose boundaries that preserve reuse and overlap

**Split where the choice changes.** Keep operations together when the same PEs can consume register or Tile results immediately. A reusable result, different placement or independently ready work can justify a function boundary. Make a separate Task when the scheduler needs to see that independence or a handoff. Weigh that benefit against a launch and materializing the result in SRAM. Group uniform shards into Blocks of one Task when a shared completion point is acceptable. Avoid a wrapper per launch.

**Let the caller choose destinations.** A standalone caller can supply an external result where a parent would supply a graph temporary. Place an intermediate in the narrowest scope covering its producer and all readers. Give only direct children their named Views. Keep each private layout with its owner and Kernel slots in the leaf.

```cpp
// Avoid reaching into a child, even through a shared launcher.
submit(child::detail::Stage(frame.slice(0, begin, end), stage_id));
// Choose a named algorithm. The child owns its stages and slots.
project(in, out, Algorithm::Standard, placement);
if (rt_is_fatal()) return;
```

Composable C++ computations, including the root under Entry, must take `Inputs → Outputs → Inouts → Params → Placement → Workspace → Sync group IDs` in that order. Omit absent categories. Pass named Views and typed Scalars directly or group data by direction. Across the whole call, inputs are read-only, outputs overwrite caller targets without reading old values or rebinding, and inouts read then update, even within one Run. Pass placement, authorized Workspace and group IDs separately. Private tables and staging are Workspace. Declare actual access at Host and Task boundaries. This order excludes pure layout and slicing helpers and framework or device Kernel ABIs.

**Make readiness follow the data.** Write directly into compatible local Views. Across Cores, use a framework transfer when ordinary local Kernels suffice. Consider notified direct writes when the producer supports them and early arrival helps. Use a private protocol only with a concrete need and explicit visibility and lifetime guarantees. Implement required conversion, reordering or reduction. A copy alone preserves bytes.

```cpp
// A common input does not order the branches.
left(in, a);
if (rt_is_fatal()) return;
right(in, b);
if (rt_is_fatal()) return;
join(a, b, out);
if (rt_is_fatal()) return;
```

The join must read both results. Declare a whole frame only for whole-frame access or an indivisible ABI. Slice independently accessed fields to avoid false overlap. Passing a completion ID from left to right would serialize independent work. Operator functions never take or return Tasks, Task IDs or their collections, and never return operator Tensors. Never smuggle raw addresses, Kernel IDs or predecessors through nested context or resource objects. Keep necessary control IDs local to the protocol that owns them. Validate inferred edges against the actual tracking mode.

**Give storage to the owner that knows its lifetime.** Keep stable and cross-Run data under an external owner. Prefer managed roots for graph-local handoffs when supported. Use explicit Workspace for prefilled address tables, special alignment or proven manual reuse. A consumer becoming ready does not release a source still being forwarded.

## Review the design with evidence

Give separate **functional** and **architectural** verdicts. Before passing an affected boundary, show both standalone and nested call paths to the actual leaf submission and trace internal values to their owning composition. Include generated code and downstream callers. A shared name or a passing graph cannot prove reuse.

Cite revision, paths and symbols or lines for passes and failures. Mark uncovered paths unverified. Explain what a change would affect. Block new violations and those in scope. A new call into an old mechanism is a new dependency. Report untouched neighboring debt separately.

For the external ABI, cross-Run ownership and runtime evidence see [signatures and acceptance](references/boundary.md). For allocation, placement, waits and transfers see [Tasks and communication](references/tasks.md). Never invent framework APIs. Report the missing guarantee and affected paths. Supply runnable sources, independent references and graph evidence. Distinguish compilation, simulation and accuracy.
