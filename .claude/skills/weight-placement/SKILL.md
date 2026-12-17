---
name: weight-placement
description: Design or audit WSE weight sharding, physical Core ownership, local SRAM offsets and residency feasibility. Produce an offline placement walkthrough from model and hardware specifications or deployment evidence. Use compute-graph for mathematical dependencies alone.
---

# Weight placement

Work independently or add one chapter after Model and hardware in a `deployment-design` report. Use the user's language. Keep existing navigation, graph IDs and unrelated sections. A model definition and hardware budget suffice for forward design.

## Build one continuous plan

1. Resolve the [deployment scope](references/deployment-scope.md) from the parent report or user inputs. Establish residency, sharing domains, expert policy, missing evidence and whether each part is forward design, reverse analysis or mixed. State the baseline once.
2. Derive a [weight inventory](references/weight-inventory.md) from model definitions and stable tensor IDs from `compute-graph` when available. Account for every static parameter, scale, external input and unknown. Separate logical uses from allocations.
3. Choose or recover [shards](references/sharding.md). Explain the cut boundary, consumer roles, reduction order and communication cost. Match each owner group to its slice and byte count. Preserve the original mathematical contract.
4. Build a single [physical ledger](references/memory-layout.md) for the selected plan. Keep planned, deployed and runtime evidence distinguishable. Reuse that ledger for all views and sums.
5. Group steps by Input, each actual layer in order, then Output and capacity. Introduce each allocation once in reading order. Preserve the independent physical order of imported offsets. Carry occupancy forward across every layer, including after an overflow.
6. Use the [offline component](references/placement-views.md) or preserve its behavior in an existing renderer. Reuse the parent's graph at the same call site. Choose the left context from the actual layer graphs. For repeated identical layers, frame the active stage on a full network overview. For varying layers, list the current layer's stages and preview them locally. Fit the entire right-hand graph without internal scrolling. Keep the computation and placement views independently navigable. Put the step increment in the weight table and the cumulative budget beside the SRAM map. Keep per-Core and total bytes visible without horizontal scrolling. Use contiguous byte totals in the overview. Link both maps to the selected Core's offset diagram and one five-column address table with counted ranges and 12 segments per page.
7. Perform [capacity analysis](references/capacity-analysis.md). Distinguish total free bytes, largest gap and aligned append space within a known weight region. **On overflow, retain the baseline and quantify at least one improvement.** State what it costs and which conditions still block feasibility.

## Check the result

Follow [validation](references/validation.md). Run the dependency-free checks from this skill directory with `node --test tests/*.test.mjs`. Exercise the actual report offline. Report which results are derived, imported or observed, the checks performed and any unverified constraints. Never infer an end-to-end run from a representative case.
