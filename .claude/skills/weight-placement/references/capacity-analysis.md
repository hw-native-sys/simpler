# Capacity and bottlenecks

Show the full selected plan through its last step even when it overflows. Compare the independently derived resident payload bound with usable card bytes. A bound above capacity proves a shortage. A smaller bound still needs per-owner checks.

Report total added and cumulative bytes, per-owner end and occupancy, maximum including ties, number of failing owners, first failing layer/step/shard, peak deficit, category contributions and available contiguous space where known. Provide clickable owner rankings and a cumulative layer trend. Trace large contributors back to their actual slices and owner overlap.

Compare the highest occupied byte count with the highest end address. They can belong to different Cores. Report total unoccupied bytes within the budget, the largest single gap and, when configured, the aligned weight tail from the final layout. An empty-looking interval in an early step may belong to a later allocation.

Layer trend links follow the selected Core even after reselection. Core ranking links target the named owner. The peak occupancy action selects the fullest Core.

## Like-for-like comparison

Keep the original offsets, holes and first failure visible. For imported layouts, also pack the unchanged mapping from zero in step order using the same per-shard alignment as every candidate. The difference between the deployed and original trial peak measures packing alone. Mapping gain equals the original trial peak minus the candidate trial peak. Compare failing Core counts to break equal-peak ties. Repacking alone cannot meet the mapping requirement. A separate quantified remedy must justify relocatable addresses, fixed workspace constraints, migration cost and remaining deficit. Trial results require implementation and runtime verification.

## Required response to overflow

Keep precision, residency, workload and topology fixed for the first comparison. Quantify at least one improvement. Recompute the complete ledger with the proposed changes and report before/after total, peak, over-limit count, bytes saved, new bottleneck and communication or scheduling cost. An alternative can improve the result without solving it. Keep the failed baseline visible.

- For a local hotspot, test moving a group or permuting whole layers. Remap every dependent buffer and collective consistently. The component's permutations estimate storage only. Verify topology, group roles, intervening transfers and state handoffs separately.
- For aggregate excess, a permutation cannot reduce total payload. Quantify removing proven duplicate allocations, reusing temporaries after their last read, or changing storage tiers. If the constraints make residency impossible, state the exact lower-bound deficit. Label any relaxation as conditional and identify the decision required.
- For offload include source, refill boundary, miss count, required transfers and overlap buffers. Minimum transfer time equals transmitted bytes divided by effective bandwidth. Never equate a fixed number of resident slots with complete routing support.

Distinguish known weight fit, fit including identified live buffers, complete deployment feasibility, and verified execution. State remaining unknowns at the conclusion. Explicitly surface top-k, resident and external processing boundaries for MoE. Keep a full expert pool estimate out of a limited-residency baseline unless requested.
