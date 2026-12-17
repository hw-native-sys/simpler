# Deployment scope

Collect the workload, model revision, layer order, visible history, parameter formats, target card topology, per-Core local space and reserved intervals, sharing domains, interfaces and required outputs. When embedded, reuse the hardware rules and resolved values from `deployment-design`. Retain target and observed values separately. Ask only about missing decisions that materially change placement.

## Defaults and overrides

- Honor user-specified card count, layer subset, precision and resident expert counts. For an unspecified scope use one card and the full backbone. Include embedding, final normalization and the output projection in the analysis. Mark unknown residency or sharing as unresolved. Assume independent dense weights resident unless sharing or offload is specified.
- Record candidate experts, top-k per position, resident routed experts and shared experts as four separate counts. Use explicit configuration first, then the selected deployment contract. For the DSv4.1 single-card example default to **3 routed and 1 shared per layer** when unspecified. For another MoE with no placement policy, use all model-defined shared experts and initially budget all routed experts as a labeled conservative bound. Offer a smaller working set only with an external service or refill policy. Recompute owners, scales, payloads and communication after any override.
- Preserve routing over the logical pool. Count only weights stored here. Specify how absent expert results arrive, where activations and returned rows live, and how they rejoin. A fixed Host fixture is evidence for those routed rows only. A limited local expert plan does not imply support for arbitrary routing.
- Keep a single chronological baseline. Standalone operators, representative layers and a joint test are evidence for particular fields. Never concatenate their offsets or expose their scopes as a default plan selector. Offer separate plans only on request.

## Evidence by component

**Forward.** From equations and dimensions derive partition alternatives and local byte intervals. Label proposals, including any alignment assumptions. No code links or deployment files are required.

**Reverse.** Follow the selected application through input bindings, owner transforms, encoders, allocations and reads. Match the plan version, owner, name and length before importing addresses. Cross-check region tables, section maps, runtime slots and execution evidence where available.

**Mixed.** Keep a field-level provenance record. A measured address in a three-layer image belongs to that image only. For example, use L20 → L24 → L25 to understand physical ownership and cache handoffs. For a 40-layer design, restore L21–23, create separate instances for each layer, and generate a new address plan. Keep the fixture's intervals in a labeled comparison.
