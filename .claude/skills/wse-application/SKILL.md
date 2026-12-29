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

**Refactor.** Trace standalone and nested callers forward, and actual reads, writes and waits back to their producers. Preserve observable semantics, public contracts and explicitly fixed ABIs. Identify which private signatures, intermediate layouts and task boundaries can change. Redraw the flow without old wrappers or submission order. Use the [migration checks](references/migration.md) to find hidden consumers, aliases and publication guarantees before removing anything.

**For either path**, trace one concrete request all the way through the graph.

- Map each value to a producer, generation, dtype, shape, strides, valid bytes, direction and last reader. Track mutable state separately. A later layer can consume an earlier cache and a more recent selection.
- For each communication domain, derive one ordered `rank → (device, core)` mapping. Map shard and replica indices to consumers explicitly across different rank spaces. N shards across Cores are N Tensors. A logical rank need not equal a Core ID.
- Decide which results escape the Run. For each internal edge, choose a destination, access permissions, readiness condition and safe reuse point. Check per-Core peaks and alignment. Then define the operator arguments, leaf slots and external signature. Implement a leaf and connect it through its real caller. The [two-shard example](references/example.md) works through these decisions.

## Choose boundaries that preserve reuse and overlap

**Split where the choice changes.** Keep operations together when the same PEs can consume register or Tile results immediately. A reusable result, different placement or independently ready work can justify a function boundary. Make a separate Task when the scheduler needs to see that independence or a handoff. Weigh that benefit against a launch and materializing the result in SRAM. Group uniform shards into Blocks of one Task when a shared completion point is acceptable. Avoid a wrapper per launch.

**Let the caller choose destinations.** A standalone caller can supply an external result where a parent would supply a graph temporary. Place an intermediate in the narrowest scope covering its producer and all readers. Give only direct children their named Views. Keep private layout and Kernel slots in the leaf.

```cpp
// Avoid making a parent understand the child's standalone launch.
run_child(make_child_args(host_bindings, slots), kernel_ids);
// Reuse the same function with either destination.
project(in, out, placement);
if (rt_is_fatal()) return;
```

Pass named Views directly for small interfaces. Group larger sets of Tensors or ordered arrays by direction. Use `Inputs` for reads, `Outputs` for caller-owned write targets and `Inouts` for read-before-update, even within one Run. Never rebind a destination. Pass operator Scalars in `Params` or by name. Pass placement, authorized Workspace Views and group IDs only where needed. Private directories and staging belong to Workspace regardless of access direction. Declare their real access at the Host boundary and in each Task.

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

## Challenge the design

| Change one assumption | Evidence to check |
| --------------------- | ----------------- |
| Replace a leaf with two Kernels at the same external contract and budget. | Build may change. Host must not enumerate descendants, reconstruct child arguments or calculate private offsets. |
| Nest a standalone operator, or expose an internal result. | Both paths call the same business function and Kernels. Parents supply destinations and never fetch child compute launch objects. Justify copies by layout, location or lifetime. |
| Delay one branch or permute Cores. | Predict branches from inputs, never from the graph. Check both directions for unwanted paths. Verify shard identity, endpoints, waits and the first reader at each join. |
| Add a late reader or shorten a valid range. | Identify authorized bytes, version, last use and the event permitting reuse. A read-only alias cannot become writable. |
| Remove a manual wait or scratch allocation on paper. | Who could read too soon or overwrite a live source? Name the publication, alignment or lifetime the framework cannot supply. Prove the replacement before deleting protection. |

When participant, shard and receiver counts differ, audit both ends. Cover every receive range with one writer or complementary slices. Trace every direct and indirect source back to its producer and forward through its last use.

When defining an Entry or handing off across Runs, check [signatures, ownership and acceptance](references/boundary.md). For placement, allocation and synchronization, consult [Tasks, storage and communication](references/tasks.md). Never invent framework APIs. Report the missing operation or guarantee and the affected paths. Give runnable sources, independent reference checks and graph evidence. Separate static reasoning, compilation, simulation, accuracy and unverified behavior.
