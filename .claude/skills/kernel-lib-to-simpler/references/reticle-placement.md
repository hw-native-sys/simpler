# Logical owners and balanced physical placement

Logical rank/owner identifies a mathematical shard and its output order. A physical endpoint is `(device_id, local_core_id, pe_id)`. Preserve the former while designing the latter for the assigned topology; do not reinterpret "first 64 owners" as "first 64 physical Cores".

## Uniform standalone operators on four reticles

First read the original deployment's nested partition axes and choose data shards whose collective dependencies remain within one Device, following the [partition recommendation](../SKILL.md#preserve-group-and-dma-semantics). Preserve that recognizable grouping structure before choosing a physical mapping. For equal-cost independent participants, distribute owners over all four configured reticles, with counts differing by at most one where feasible. A possible placement for an ordered device list is:

```text
child_worker_index(r) = r % len(device_ids)
physical_device(r)    = device_ids[child_worker_index(r)]
local_core(r)         = core_pool_start + r // len(device_ids)
```

Check the chosen Core pool has capacity and its live allocations do not overlap other stages. The participant-local rank `r`, source logical owner and physical flattened Core number are distinct. The formula is an example policy for uniform independent owners, not a replacement for explicit user placement or a topology-sensitive source contract.

Do not apply this formula first and then rewrite every collective into shared-GM phases to compensate for splitting its members. Prefer a source-axis mapping that preserves the original helper and entry structure when the mathematical, replica and resource contracts permit it. If no such mapping exists, describe the necessary communication changes explicitly; balance alone does not establish a faithful migration.

For 64 compute participants and 80 output participants, `device_ids=[0,1,2,3]`, `core_pool_start=0` gives the following example occupancy. Derive the actual roles from the selected source: output participation may mean directed reduction rather than a separate gather. This map alone does not establish local collective feasibility or authorize a different reduction/copy contract.

| Stage | Local Cores | Participants per reticle |
| ----- | ----------- | ------------------------ |
| Computation | 0–15 | 16 |
| Output production | 0–19 | 20 |
| Idle after accounting for both roles | 20–29 | 10 |

Core 0–15 execute computation and output production; Core 16–19 execute only output production. There are 80 used Cores overall, not 120. A mapping `device=owner//30, core=owner%30` instead gives compute counts 30/30/4/0 and output counts 30/30/20/0; that unnecessary concentration does not meet the balanced four-reticle standalone target.

Update tensor allocations, weight/input slices, orchestration placement, physical group members, Host bindings and output downloads together. Keep group membership ordered by **logical rank**, not sorted by physical endpoint. A changed physical location must not change arithmetic order, BF16 rounding points, original barriers or required replicas. Describing a different map in a report does not implement it.

## Composition and hierarchy

For a whole layer, first identify logical subgroups, shared state, producer/consumer relationships, routing roots and memory lifetimes. A layer's original roots such as 0/30/60/90 need not remain distinct reticle roots under a naive modulo-4 transformation; remap logical groups deliberately. Balance stages while preserving documented affinity, required co-location and explicit communication. Do not apply one standalone modulo formula blindly to all topology-dependent layer roles.

Use a shared placement contract across components: every producer/consumer view resolves to the intended owner, with explicit DMA where data moves. Reuse migrated component arithmetic rather than introducing a second compute implementation for composition. Record any source placement constraints or unavoidable imbalance and its actual resource implication. Do not infer equal work merely from equal Core counts when shard costs differ.

Preserve the source scheduling dependencies as well as physical balance. A stage using20 Cores per reticle still loses its original parallel deployment if devices0/1 execute to completion before devices2/3 are submitted. System-group capacity must be handled by compatible group merging, not by adding Host dependencies between originally independent reticles. Keep logical subgroup addresses/reductions distinct from a merged native synchronization set; see [group concurrency](wse-groups.md#preserve-independent-reticle-work).

This reference specifies migration design. Actual numerical, placement and communication acceptance belongs to the separate validation skill.
