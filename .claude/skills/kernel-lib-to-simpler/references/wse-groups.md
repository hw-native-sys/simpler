# Native group migration

The assigned checkout is the authority. Runtime repairs are developed on `feat/groupsync`, integrated into `publish/groupsync`, and then consumed by `publish/groupsync-operators`; record the actual target revision. Read `src/wse/docs/groups-and-peer-dma.md`, its implementation status, `wse/group.h`, and `tests/st/wse/host_build_graph/groups/` before coding. Treat those examples as API references, not substitutes for the source operator. Validate native LINX arithmetic/PE binding together with WSE groups; passing a scalar-only rendezvous does not establish that integration.

## Bind ordered membership in orchestration

Use `rt_wse_device_id()` for the physical reticle ID. Define the complete ordered `(device_id, core_id, pe_id)` member list through `rt_define_wse_group(id, members)` in that Device's C++ orchestration; every member must belong to that same physical Device. Bind `WseLaunchSpec.group_ids` to the actual placed launch. Member order defines `Group::rank()`, so derive it from the original logical rank order, not numeric device/Core sorting. Document original-to-native entry/child registration and group mapping.

Obtain physical endpoints from the shared [placement contract](reticle-placement.md). Split independent data shards among Devices before forming their local collective member lists. A balanced mapping such as `(device_ids[r%4], r//4, pe)` describes placement only: it cannot turn an original 64-owner allreduce into four independent 16-owner allreduces. Preserve that mathematical dependency with an appropriate partition or an explicit inter-Device protocol. Host bindings, local SRAM and output ownership must use the same map.

There are **eight system Group IDs (0–7) per physical Device**. Device0–Device3 each have their own independent namespace, even though these Devices share GM domain 0. The same numeric ID on two Devices denotes unrelated barriers; a shared GM address does not join them. Four independent PE lanes within one Device normally use four IDs. The user explicitly authorizes merging them into one all-selected-PE group when that Device's eight-ID budget would otherwise be exceeded, provided the conditions below are met. Local `BlockGroup` consumes no system ID and covers only the Block's selected PEs, preserving their explicit order.

Submit concurrently ready ChipCallables via the same `submit_next_level_group`; its provenance identifies the submission for admission. It is not an inter-Device kernel barrier. Do not give independent Devices producer-completion dependencies on one another. Use explicit completion edges where actual inter-Device producer/consumer dependencies require them. Group membership and task bindings live in C++, not a Python replacement collective.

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

For FFN, recount distinct ordered member lists separately on each Device after data partitioning. Matching gather/publish lists may share a local ID only when their complete ordered endpoints and lifetimes permit it. A 480-PE barrier across four Devices is invalid; any required inter-Device phase boundary needs an explicit orchestration protocol. Do not claim an ID-budget solution until the placement and mathematical collective contracts are established.

Record source-to-merged membership/rank maps and stronger ordering in the handoff. Do not inflate the runtime constant, invent hidden IDs, use Host edges between members, or claim a software protocol experiment is native Group acceptance.

## Preserve independent reticle work

The eight-ID budget does not justify serializing originally concurrent reticles. Do not partition a ready collective stage into `batch0` on devices0/1 followed by a Host wait and `batch1` on devices2/3. Submit the originally independent participating reticles together, with compatible native groups, and preserve their source data-dependency graph. Distinguish unavoidable upstream dependencies from implementation-imposed waits. Do not manufacture concurrent-looking timestamps in the exporter to conceal serialized submissions.

Within one Device, group merging may extend beyond the four PEs of one logical Core family. Merge independent subgroups only after proving identical barrier sequence/round counts, no conditional-member omission or circular wait, and isolated data/reduction membership. A larger synchronization set does not merge logical tensors or arithmetic: retain each original subgroup's mailbox offsets, shard ownership, source rank reduction order and output copies. Derive native rank from the ordered merged member list; keep the original logical subgroup ID separately for addressing. Document the stronger synchronization between merged subgroups.

For `c1_reuse_fa`, eight tokens each have two 32-head subgroups, each using five Cores and four PEs. If the source dependency contract permits assigning two whole tokens to each Device, their two head subgroups each fit in four local IDs per Device, with all four Devices submitted concurrently. Do not count these as16 IDs competing for one shared namespace. Keep each five-Core reduction local, preserve Core-local Block barriers and derive rank from the explicit `(token,half,lane,pe)` map. Confirm cache ownership, fixed barrier schedules and empty-cache participation before accepting this candidate; this is not numerical or simulation evidence.
