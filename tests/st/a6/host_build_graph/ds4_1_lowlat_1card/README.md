# DS4.1 LowLat on a single A6

The A6 port followed the [A5 single-card test](../../../a5/host_build_graph/ds4_1_lowlat_1card/README.md).
It used synthetic weights for one decode step through 40 target layers and
three draft layers. An L2 Worker ran Host Build Graph with Calendar PGO disabled.

The host reused the A5 task table and kernel list, preserving the submission
order of 1,159 tasks and all 2,233 dependencies. The A6 Calendar assigned
tasks to workers and chose where to use HWTS barriers or HSCB counters.

## Keep the exchanges on one card

A zero communication context selected rank-zero loopback. Mesh, Engram and
LM head senders wrote each payload to a separate receive slot in local GM
and signaled the receiver.
Consumers waited at the original points in the kernels. This exercised the
data and notification ordering without a second device or a cross-card link.

## Map MIX blocks from 1C2V to 1C1V

Each A6 cluster has one Cube and one Vector. The host submitted only the
Cube and V0 roles for a MIX block. V0 also had to process the data previously
assigned to V1. For example, in index TopK the two A5 Vectors each handled
three queries. On A6, V0 reused its local buffers for two passes of three
queries each. The port adapted 33 of the 202 kernel entries, including
Cube-to-Vector tile transfers.

Each of the four index TopK tasks launched 54 MIX blocks so all 54 Vector
cores could join `SYNCALL<SyncCoreType::AIVOnly>()`. Only blocks 0–31
accessed the 32 score shards. The other 22 Vector cores joined the barrier
and returned.

## Adapt the A5 vector instructions for A6

> [!IMPORTANT]
> Changing the target CPU to `dav-920r1-vec` and adjusting scalar shifts
> still left A5 vector intrinsics in the exported LLVM IR. The port rewrote
> those calls before compiling the vector helpers for A6.

- **Multiply-add.** `vmula` became masked `vfma` followed by `vsel` to keep
  the original accumulator in inactive lanes.
- **Interleave and deinterleave.** Each `vintlv` or `vdintlv` call returned
  two vectors on A5. A6 needed two V2 calls, one for each result.
- **Reductions.** Sums, minima and maxima used a masked group reduction
  followed by a final reduction. For `vcgmax`, the port packed the group
  maxima with `vpackv2` to preserve one result per group.

## What the run checked

Each round checked model state, token acceptance and 646 tagged loopback
packets. It also checked the BF16 values in `draft_head_hidden` for NaNs
and infinities that token sampling could hide.

With L2 Chip Swimlane and dependency export enabled, each round
produced 30,347 kernel execution records. The audit matched each block to
its expected Cube and Vector roles exactly once and checked that every
consumer started after all its producers finished.
