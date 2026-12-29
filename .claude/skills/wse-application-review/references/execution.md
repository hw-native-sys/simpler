# Execution

## Match task, block and kernel

**Design.** Start at the leaf's validated targets, algorithm and active branch. Match
each `rt_submit_wse_task` and actual ID to the registered kernel. Compare every
`CoreTaskArgs` slot's order, type, direction, offset and lifetime against device
dereferences, including alternate branches. Use `add_input`, `add_output`, `add_inout`
and `add_scalar` for actual reads, fresh writes, updates and required values. Expect
only relevant weight and data views, scratch slices, valid sizes, starts, tails,
local rank and communication records. A whole layer, unrelated global map, pool,
predecessor table or runtime counter leaks authority and obscures dependencies.

- Recover the original storage root through `view`, `slice` and `reshape`. Check legal
  shape, stride, endpoint, alignment, range, rights and identity. Ordinary slicing
  and reshaping preserve dtype. Element offset 64 in FP32 means 256 bytes. Apply the
  conversion once. Byte-encoded fields need a specified format, length, alignment and
  kernel support. Never relabel a descriptor as a native dtype to evade checks.
- Verify `set_block_num` against `WseLaunchSpec.placement`, block work and
  `thread_num` against actual PE mode. Different per-block operands need matching
  signatures in `block_args` with valid references through submission. Check
  `group_ids` and `collective_peers`. Use `set_require_sync_start` when coordinated
  launch is required. It establishes neither access order nor data visibility.
- Check fatal status after fallible declarations, child calls and submissions.
  Public business targets stay caller-provided. `task_id()` is local to a required
  control or transfer protocol.

**Path.** Check the actual lowering of implicit SRAM outputs. The single-block
`add_output(TensorCreateInfo)` and `TaskOutputTensors::get_ref` shorthand for
private temporaries requires an active managed pool, one placement and no separate
`block_args` on the path that creates an AUTO root. Verify these guards in the
reviewed version.

## Reconstruct ordering by bytes

**Design.** Normalize strided accesses to actual byte intervals on the same storage.
Intersect every reader with initialized writers. Names cannot disprove aliasing.
Disjoint ranges alone do not require ordering. Compare the declared graph against
actual reads, writes and versions, including external OUT readback inside the graph.

**Path.** For ordinary managed AUTO accesses in different tasks in submission order,
isolate each pair from unrelated graph edges. Check edges and results, or the exact
rejection cause.

| Earlier then later on overlapping bytes | Required evidence |
| --------------------------------------- | ----------------- |
| Read then read | Both wait for valid data, no mutual data edge |
| Write then read | Automatic RAW ordering and full coverage of the read |
| Read then write | Automatic WAR ordering |
| Write then pure write | Existing direct or transitive ordering path, otherwise graph rejection |

Two pure outputs do not gain order from submission alone. A second task genuinely
reading another output of the first can supply the path. Use Inout only for a real
old-value read. Test reading a written prefix versus the full partially initialized
object. For permitted manual external OUT reads verify a path from all covering
writes. Within a task, outputs cannot overlap. Independent block arguments permit
shared reads or disjoint writes. Overlapping read/write or write/write across blocks
must be rejected.

**Design.** Look through indirect tables, frames, remote accesses and asynchronous
helpers. A pointer-table input alone cannot order its targets. Identify actual
operands, authority, retention and publication event for each reader. A gather may
also publish writes absent from its payload. Removing it needs an equivalent guarantee.
Declare all visible data accesses first. Preserve necessary non-data conditions
locally via supported controls such as `set_dependencies()` where required. Reject
blanket `manual_dep`, artificial predecessor chains and hidden managed accesses.

Draw wait edges from consumers, barriers, peer operations, callbacks and reuse gates
to the actor and event that unblock them. Include scarce execution slots, branches
and returns. Try delaying one participant. A kernel waiting for a successor that
requires its return creates a cycle. Show reachability and lack of another progress
path before claiming a deadlock. A timeout alone is inconclusive.

## Prove notified delivery

**Design.** Select by actual delivery capability. Use AUTO for ordinary data. Prefer
DATA_DRIVEN for supported direct kernel notification to managed remote SRAM. A remote
address alone does not require this mode. Supported ordinary DMA can use AUTO with
producer completion. Framework transfer tasks and private collectives have separate
protocols. Mode belongs to a logical Tensor. Outputs of one task can differ by mode,
but views of a common root cannot arbitrarily switch modes.

**Path.** For each DATA_DRIVEN output reconstruct the following proof.

1. A single kernel block produces each contiguous existing output view via
   `add_output`. Different producers may own disjoint views. Readers use `add_input`.
2. Follow the original output argument reference into `wse::write_with_notify`.
   Expand final writes as byte intervals including offsets. Their union must equal
   the promised range and their intersections must be empty. Two 512-byte writes
   both starting at zero leave half of 1024 bytes missing despite equal totals.
   Temporary stores and task completion cannot supply missing notifications.
3. A reader waits for *every* intersecting producer view in full, plus all other
   inputs and scheduling constraints. With two halves, a right-only reader needs
   the right producer. A full reader needs both. A mixed-output consumer must also
   wait for any ordinary local input. Arrival grants read eligibility only.
4. Trace each source ticket to one owner consuming it once, e.g.
   `wse::dma_wait_source`. A new notified kernel round uses a fresh logical Tensor.
   Never transfer the framework communication task's round mechanism to this path.

## Check transfers and private communication

**Design.** For each channel record ordered participants, endpoints, source and
destination views, valid row bytes, pitches, rounds, ticket holder, notification
owner, initialization and consumption conditions. Distinguish four events.

| Evidence | What it permits |
| -------- | --------------- |
| Request submitted | Independent work only. Keep ranges, tickets and records live |
| Source read finished | Retire that ticket per protocol. Reuse source after all users and any longer managed protection end |
| Required destination bytes visible | Consumer may proceed once other dependencies hold. Producer can still be running |
| Last destination reader and forwarder finished | Ordered overwrite if overlapping and external users have also finished |

**Path.** For `rt_submit_wse_comm_task` check source and destination arguments and
`WseCommSpec` against actual rows. A legal same-address alias may publish ordering.
Check local copies for conflicts across rows. Remote pushes use runtime notifications.
Do not label a framework transfer destination with kernel-produced DATA_DRIVEN.
A composer may connect direct children this way. A reusable redistribution algorithm
can itself be a communication operator.

Check supported `previous_round` linkage to the preceding framework transfer.
Four rows of 256 bytes at pitch 512 contribute 1024 bytes. A second equal round
without reset reaches cumulative 2048, excluding padding. Protect old readers and
counter references. Managed WriteWithNotify and DATA_DRIVEN share per-destination-core
notification capacity. Every allocated ID needs a physical word. Verify DMA slots,
draining and ticket retirement across mechanisms.

**Design.** Check private DMA and collectives against each primitive's actual
contract. Verify authorized windows and distinct live slots where required. Trace
operator-prepared member and buffer tables, receive scratch, private counters and
cumulative thresholds only where applicable. Simple DMA may need none of these
structures. Verify all required fields initialized before any send,
including remapped ranks. Trace guarantees of the actual primitive through kernel
return. Private notifications cannot satisfy managed delivery or silently share
counters. Runtime sees registered outer accesses, not the private algorithm.

## Inspect the device body

**Design.** Trace address, stride, valid region and tail per active PE. Prove disjoint
work or correct cooperation, necessary pipeline and local joins, ordinary visibility
before return and exact notified outputs. Verify supported DMA or collective semantics
for cross-core movement. Investigate direct remote TLOAD/TSTORE. Changing placement
does not move data. No unregistered asynchronous work may outlive buffers.

**Advice.** Prefer matching TileOps after aggregating combinable work. Eight rows of
eight FP32 values total 256 bytes. A 32-byte row alone is weak evidence for scalar
code. Below 64 bytes is a small-work heuristic only. Check instruction minima,
alignment, legal CellReg layouts such as M32, M16 or N8 distinct from global layout,
and tails. Prefer TMOV over avoidable GMOV and retain tile values across contiguous
work unless handoff, source visibility or cooperation requires SRAM. Check workload
or dependency justification for PE 0 alone doing computation. One communication
initiator can coexist with many computing PEs.
