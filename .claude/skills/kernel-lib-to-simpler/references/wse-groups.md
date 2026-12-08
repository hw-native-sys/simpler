# Native group migration

The assigned checkout is the authority: current integration uses `publish/groupsync` on the native LINX CPU mainline, while `feat/groupsync` is the retained historical reference. Read `src/wse/docs/groups-and-peer-dma.md`, its implementation status, `wse/group.h`, and `tests/st/wse/host_build_graph/groups/` before coding. Treat those examples as API references, not substitutes for the source operator. Validate native LINX arithmetic/PE binding together with WSE groups; passing a scalar-only rendezvous does not establish that integration.

## Bind ordered membership in orchestration

Use `rt_wse_device_id()` for the physical reticle ID. Define the complete ordered `(device_id, core_id, pe_id)` member list through `rt_define_wse_group(id, members)` in every participating device's C++ orchestration; bind `WseLaunchSpec.group_ids` to the actual placed launch. Member order defines `Group::rank()`, so derive it from the original logical rank order, not numeric device/Core sorting. Document original-to-native entry/child registration and group mapping.

Obtain physical endpoints from the shared [placement contract](reticle-placement.md). For the balanced WO example, append members in logical rank order using `(device_ids[r%4], r//4, pe)`. All participating reticles declare that same ordered list; Host bindings, local SRAM and output ownership use the identical map.

There are **eight system group IDs total (0–7)** across all four reticles of one L3 Worker, not eight per reticle or PE. Four independent PE lanes normally use four IDs. The user explicitly authorizes merging them into one all-selected-PE group when the eight-ID budget would otherwise be exceeded, provided the conditions below are met. Local `BlockGroup` consumes no system ID and covers only the Block's selected PEs, preserving their explicit order.

Submit all participating ChipCallables via the same `submit_next_level_group`; its provenance establishes one collective invocation. Do not give these members producer-completion dependencies on one another: that prevents their simultaneous arrival. Group membership and task bindings live in C++, not a Python replacement collective.

Current admission permits one **system-group-bearing kernel task per device invocation**, with multiple placed Core Blocks. Other local tasks may use BlockGroup. A later original collective-bearing entry needs its own grouped invocation after the preceding one completes. Graph recording and multiple collective-bearing tasks in one invocation are rejected. Preserve kernel boundaries rather than bypassing this restriction.

## Keep synchronization inside the original entry

Initialize `auto block = wse::init_block_group(args)` and each needed `auto lane = wse::init_group(args, id)` at the original entry. Reinitializing a handle is local/idempotent and does not allocate an ID or reset barrier counters. Preserve the original conditional control flow: every selected member must reach the same barrier sequence.

Keep the original `block.sync()` and `lane.sync()` positions, rank reduction order, BF16 conversion points and necessary full-result copies. Drain relevant PTO operations before a publication barrier. `sync()` establishes participating release/acquire visibility but does not complete DMA; call `dma_wait` before the barrier when needed. A source-reuse barrier follows **all** relevant reads. `dma_release` frees an event slot only.

Do not add Block barriers to an entry that originally has none merely to demonstrate the API. Likewise, do not drop a source barrier because a particular fixture passed without it. In the original WO standalone contract, reduction and gather have independent PE lanes; window Query has a local unpack barrier, and window KV has local barriers around projection and the lane collective. Read the source helpers to establish exact counts for the assigned revision.

Cross-reticle SRAM DMA remains deferred. Use declared shared-GM exchange plus existing home-GM DMA to local application SRAM; group membership does not make peer SRAM addressable. Keep private inputs/weights/intermediates in their executing Core's SRAM. Do not substitute final-owner-only reduction for the source replicated allreduce/gather, or split an entry at a barrier. If a source semantic cannot fit this API, report that concrete limitation rather than claiming success with a different algorithm.

Missing/divergent members have a bounded 15-second wait with endpoint diagnostics; errors abort and wake peers. This runtime bound does not permit changing membership or moving source barriers.


## Fit the eight-ID budget by merging compatible PE lanes

User direction: when a migration exceeds eight native IDs, try merging compatible groups; the four PEs of a Core can participate in one group. Prefer native `BlockGroup` for Core-local synchronization (zero system IDs). For a cross-Core family, a single native Group can contain all selected PEs of every participating Core. Keep the original computation, entry boundary, required replicas and ordered reduction; the stronger barrier changes synchronization granularity and must be disclosed.

For core-major membership `[endpoint(r,0),...,endpoint(r,3)]`, native rank is `4*r+pe`. Derive original logical Core rank as `rank/4`, retain PE role as `rank%4`, and select peer `r` through native member `4*r+pe`. Do not interpret the flattened PE rank as a tensor shard rank. Noncontiguous PE lists require explicit rank maps instead of hardcoded division.

Before merging, check that all selected PEs reach the same number and order of barriers, with no PE-dependent early return, branch or circular wait. Unequal useful work is allowed; unequal synchronization rounds are not. Inspect the actual helper: current platform `gather_rows` and `allgather_inplace` have barriers outside their PE work loops, so empty row/byte work still participates. If a helper instead synchronizes inside a PE-dependent loop, design validated no-work participation rounds without changing tensor contents. Drain each PE's PTO/DMA before publication; retain acknowledgement after every relevant read.

Deduplicate a group only when the complete ordered physical member list is identical; one handle may serve successive barrier rounds. Identical unordered sets with different order need an explicit proven logical rank permutation. Reuse different memberships only after the prior invocation drains, as required by the current runtime; never redefine a live lease.

For the current original FFN, its eight gather/publish families have seven distinct **ordered Core lists**: slot-0 gather and publish match. Merging four PE lanes yields seven system groups, plus one 480-PE phase group, fitting IDs 0–7 without runtime changes. This is a design candidate until actual original-size FFN numerical, barrier, DMA and reuse validation passes. A single injective physical mapping preserves list equality; stage-specific remapping must recount groups after mapping.

Record source-to-merged membership/rank maps and stronger ordering in the handoff. Do not inflate the runtime constant, invent hidden IDs, use Host edges between members, or claim a software protocol experiment is native Group acceptance.

## Preserve independent reticle work

The eight-ID budget does not justify serializing originally concurrent reticles. Do not partition a ready collective stage into `batch0` on devices0/1 followed by a Host wait and `batch1` on devices2/3. Submit the originally independent participating reticles together, with compatible native groups, and preserve their source data-dependency graph. Distinguish unavoidable upstream dependencies from implementation-imposed waits. Do not manufacture concurrent-looking timestamps in the exporter to conceal serialized submissions.

Group merging may extend beyond the four PEs of one logical Core family. Merge independent subgroups only after proving identical barrier sequence/round counts, no conditional-member omission or circular wait, and isolated data/reduction membership. A larger synchronization set does not merge logical tensors or arithmetic: retain each original subgroup's mailbox offsets, shard ownership, source rank reduction order and output copies. Derive native rank from the ordered merged member list; keep the original logical subgroup ID separately for addressing. Document the stronger synchronization between merged subgroups.

For `c1_reuse_fa`, eight tokens each have two 32-head subgroups, each using five Cores and four PEs. Mapping one native ID to each head subgroup needs16 IDs and serial two-reticle batches change its source concurrency. A suitable candidate is one native group per token: both head halves give40 PE members, hence eight IDs across all four reticles. Keep the two five-Core reductions independent; use an explicit `(half,lane,pe)` rank map and preserve Core-local Block barriers. Verify every included PE's fixed barrier schedule, including empty-cache work, before treating this as a valid implementation. This example is a design constraint, not evidence of numerical or simulation acceptance.
