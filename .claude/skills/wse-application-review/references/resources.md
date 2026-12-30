# Resources

## Follow one logical rank

**Design.** For each communication scope trace the single authoritative ordered
rank-to-(device, core) mapping from Host authorization through Entry, direct child
subsets, deployment, task placement, Workspace, sync membership and collective records.
Check domain, bounds, counts, required uniqueness, order, PE participation and local
authority. Distinguish shards from replicas. Arrays describe independent Tensors.
A view cannot cross SRAMs. A cross-device endpoint requires actual mapping and rights.

Derive local block-to-global-rank after device filtering. Neither a child ordinal nor
a local block number implies a physical device or global rank. Preserve rank when
normalizing sync order. Trace explicit sender-to-receiver indices across different
rank spaces. Verify storage, actual task endpoints, groups and independent results
after a legal non-monotonic core permutation or device enumeration change. Sorting
by physical ID can silently reorder concatenation or reduction.

## Identify the physical owner

**Design.** Per physical endpoint draw half-open byte intervals from actual addresses.
Include runtime reservations, fixed and borrowed ranges, weights, I/O, persistent
caches, temporary ranges, holes and alignment padding. Check contiguous space and
overflow. A local allocator's free list may omit other owners. Each live interval
has one layout and reuse manager. Follow aliases and indirect addresses too.

- Bind stable, externally observed or cross-graph storage externally. Register and
  tile temporaries stay inside kernels.
- Prefer managed logical Tensors for graph intermediates and transfer receivers when
  placement can be delayed and all accesses and lifetimes are visible. Legitimate
  external transfer targets also exist. Runtime owns managed notifications.
- Explicit Workspace fits early physical tables, private counters, staging, statistics,
  rearrangement, partial sums, special alignment and application-controlled reuse.
  Private scratch can also be managed when a logical Tensor plus relative offsets
  satisfies the same requirements. Its private protocol still belongs to the operator.

**Path.** Python reserves explicit per-core Workspace as needed and separately configures
each supported Graph Pool. Confirm actual injection. The WSEsim direct L2 single-device
path uses the internal `build_hbg_callable(..., pools=...)` helper and framework
reservation at submission. Do not append private pools manually. L3 batches and grouped
submissions do not imply injection. Without a managed binding, derive legal views from
authorized windows and manage reuse explicitly.

- Each pool is a positive multiple of four bytes. Account for physical 128-byte
  alignment and padding separately from usable capacity. Check actual per-core aligned
  peak against capacity minus notification words. Distinguish physical reservation,
  Workspace shortage and managed peak failure. Unused bytes in one budget cannot
  cover a deficit in the other.
- On the managed direct Auto Scope path, Entry calls
  `rt_wse_bind_sram(external_tensor_count)` once before tasks. Count application Tensors
  including explicit Workspace, excluding Scalars and private pools. Three external
  Tensors plus one injected pool give four native Tensors and bind argument three.
  Never infer a pool from byte dtype. Check rejection in manual dependency scope or
  graph recording. Runtime places `rt_wse_tensor` objects and reclaims pools with
  the Run. Explicit storage follows its own lease.

**Proposal.** One temporary reservation per
core with a checked aligned Workspace prefix and a managed remainder requires a new
framework contract. Current whole-pool binding rejects overlapping fixed operands.
An application slice cannot implement it. Do not require dual protocols. If reviewing
a proposal, check all endpoints before publication, overflow and padding, rejection
when managed demand exceeds even a zero remainder, rollback, final peak, notifications,
cross-device agreement and retention across uncertain or concurrent Runs. Precomputing
the split simplifies early table setup. Incremental reservation needs protection of
issued addresses through final planning. Persistent state needs stable storage.

## Check Workspace ownership and reuse safety

**Design.** Distinguish Python's adjustable budget, each C++ module's public per-rank
or per-core requirement and its private layout. The direct caller needs bytes,
alignment and special lifetime conditions. It must not reproduce private offsets.
A pure dynamic query may account for shape, role and variant without allocating,
mutating or submitting. Static constants are valid. No cross-language query required.

Judge **ownership** and **safety** separately for each explicit range. Work through
one real size or offset formula numerically from Host reservation and budget through
Entry decoding, C++ requirements, child slices and last user. Identify who decides
each split. Sharing a static total is valid. A Host or ancestor duplicating a child's
private boundaries violates ownership even when all accesses are safe.

Map roles to physical endpoints before combining requirements there. Include input/output areas, metadata,
tables, counters, receive scratch and padding. Verify byte conversion, overflow,
actual aligned bases, ends, initialization before reads and pre-launch rejection.
A total across cores can conceal one short core. Prefer shared layout arithmetic,
platform `wse::uniform_requirements`, `allreduce_requirements<T>`,
`allgather_requirements`, `alltoallv_requirements` and `collective_counter_bytes`
as applicable. Check diagnostics for module, device, core, provided and required
bytes and alignment. Consider per-core high-water marks and lost concurrency.

**Probe.** Change a private layout while keeping its published budget, alignment and
lifetime unchanged. A parent recalculating a table address will break. Conversely
reorder physical roles at fixed budget and check each endpoint again. For every
overlap prove the last reader, writer, forwarder and in-flight transfer finish before
the first conflicting access. Include graph-time initialization. Two tables written
before launch at the same address collide even with serial tasks. Layer order, distinct
IDs and early output arrival give no proof. Evaluate parallelism lost to new waits.

**Example.** With aligned demands 32, 64 and 16 KiB on one endpoint, disjoint use
takes 112 KiB. Full mutual exclusion permits 64. Reusing only the first range for
the third permits 96. Trace the relevant ordering before accepting either reuse.

## Distinguish synchronization from communication

**Design.** Match each operation to its real participants and purpose.

- `wse::init_block_group` joins selected PEs within a block without an explicit slot.
- `rt_define_wse_group` uses ordered (core, PE) members. For
  `rt_define_wse_domain_group` require identical ordered (device, core, PE) members
  across a valid domain. Check `launch.group_ids`, rank semantics and matching sync
  sequences on all paths. Direct composers request shared membership, Entry coordinates
  IDs before use. Leaves can define private explicit groups in granted ranges.
- A `wse::CollectiveGroup<N>` uses ordered distinct (device, core) ranks. Trace root,
  destinations and `CollectiveBuffer` indices. It needs no explicit sync ID by itself.
  For cross-device operations verify actual `launch.collective_peers`, authorized live
  remote windows and joint submission. Peer declarations allocate no barrier slot.
  Neither a barrier nor grouped Host submission transfers the payload or grants access.

**Path.** Check slot conflicts by member distribution, region, device and lifetime,
including all new users after all old users for single-device rebinding. Domain groups
may occupy slots throughout submission. Verify actual local and cross-region limits.
Counting groups alone or assuming the same capacities on every platform is unsound.
