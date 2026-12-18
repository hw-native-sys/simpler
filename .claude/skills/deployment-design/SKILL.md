---
name: deployment-design
description: Define a single-card WSE deployment problem and produce an offline model and hardware report from requirements, model specifications, or implementation evidence. Use compute-graph for computation views and weight-placement for the residency chapter.
---

# WSE deployment design

Use the user's report language. Preserve existing sections, navigation and deep links when revising a report. Limit changes to the requested scope and directly affected conclusions. A model specification is enough to start.

## Establish the inputs

Place these five items before the computation and hardware views under Model and hardware. Gather them from available material without requiring a questionnaire.

- **Problem.** Identify the decision the report must support and the boundaries of the system.
- **Platform.** Record cards, Devices, Cores, PEs, storage and sharing domains, interconnect and selected simulator or runtime. Separate assumed budgets from observed settings.
- **Model.** Record version, layer variants, dimensions, formulas, weight sharing, cache semantics, numerical formats and configuration sources.
- **Goal.** Identify prefill or decode, requests, positions per request, history, inputs, delivered outputs and acceptance criteria. Keep processed positions distinct from accepted tokens.
- **Constraints.** Record required precision, residency, reserved memory, alignment, interfaces and synchronization. Distinguish mandatory constraints from proposed choices and validation results.

Attribute each value to user input, model definition, platform default, proposed design or implementation evidence. State units and scope. Preserve conflicting target and observed values side by side. Use symbols or conditional alternatives where evidence is missing. Ask only about unresolved decisions that materially change the design.

## Select the mode by component

- **Forward design.** Derive dependencies from configurations, papers or reference formulas. Identify assumptions, alternatives and static checks. Architecture decisions must preserve the model's mathematical contract. Put any requested semantic change on an explicitly labeled alternative path.
- **Reverse analysis.** Trace the selected case from its application and deployment entry points to tensor bindings, device operations and reference checks. Confirm logical shapes, storage types, reduction domains, rounding and state versions. Distinguish code inspection from observed execution. Do not invent missing steps.
- **Mixed evidence.** Mark which layers and edges are observed, supplied by the host or inferred. Match shape, dtype, state version and producer at each boundary. A representative case only verifies its own scope.

## Assemble the report

1. Normalize the inputs and decide what is known for each component. With deployment artifacts, cross-check the selected plan against layout and execution records. For DSv4.1 see [evidence examples](references/wse-lite-examples.md).
2. Read the sibling [compute-graph skill](../compute-graph/SKILL.md). Pass the model definition, visible history and masking rules, input and output boundaries, workload, numerical contract and evidence coverage. Embed its self-contained views under Model and hardware. Reuse its stable IDs. Keep the operator library and graph rules in that skill.
3. Follow [hardware rules](references/wse-hardware.md) for a separate hardware view following the computation graph. Capacity limits never imply an attention mask or eviction policy.
4. For a complete deployment design or a requested placement chapter, read the sibling [weight-placement skill](../weight-placement/SKILL.md). Pass the resolved topology and sharing domains, per-Core budgets, layer order, stable graph and tensor IDs, expert residency policy, formats and evidence boundaries. Embed its continuous walkthrough after Model and hardware. Keep shard rules, address accounting and bottleneck analysis in that skill.
5. State which goals were checked, by what method and what remains unknown. If implementation data is absent, give reproducible static checks and a validation plan. Keep detailed per-Core or per-PE execution separate.

For a graph-only request, compute-graph can run independently without WSE information. For placement alone, use weight-placement directly. For a partial edit, preserve the other views and test their entry and return paths.
