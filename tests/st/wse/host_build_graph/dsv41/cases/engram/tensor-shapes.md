# Engram

[Kernel](../../operators/engram/kernels/incore/kernel.cpp) and
[deployment](../../operators/engram/kernels/orchestration/deploy.py) serve
both the standalone [cases](application.py) and L1/L14 through one
[public program](../../operators/engram/program.py).

## Placement and tensors

The selected die has four Devices with 30 Cores and four PEs each. Logical
block `r` maps to owner `o=owners[r]`, then to physical Device
`st_device_ids[o%4]` and Core `o//4`. The default permutation is the identity.
Each Device has 20 of the 80 HC owners and one of the first four lookup
owners. Logical ranks determine shard order and accumulation order.

| Operation | Logical inputs and outputs | Local storage and PE ownership |
| --------- | -------------------------- | ------------------------------ |
| Hash and lookup | INT32 windows [8,4], INT64 multipliers [4], INT32 buckets [3,8] and resident rows yield INT32 row IDs [8,24] | Owners 0 through 3 each handle two consecutive tokens. Each PE computes two heads per order and binary searches the sorted local table. Each row holds 256 E4M3 bytes and 8 E8M0 scale bytes. |
| Gather | MXFP8 codes [8,6144] and scales [8,192] | Four lookup owners (ranks 0..3) exchange 12,672 B stripes via `wse::allgather`, then each broadcasts the assembled 50,688 B packet to its 20-owner logical group via `wse::broadcast`. |
| WKV | MXFP8 [8,6144] times [6144,25600] produces BF16 [8,25600] | Each owner stores [6144,320] codes and [320,192] scales. PE p computes two N32 tiles of K for stream p. PEs 0 and 2 also produce the low and high halves of V. The 48 K128 panels accumulate in FP32 before BF16 RNE conversion. |
| Gate | BF16 X and K [8,4,5120], V [8,5120], FP32 gate weight [4,5120], boolean mask [8] produce BF16 Y [8,4,5120] | Each PE owns one stream. All 80 owners widen their 24 FP32 statistics per PE to FP64 (768 B total) and reduce all four streams in place via `wse::allreduce<double>(80, SUM)`. PEs 0 and 2 use masked `TMOV` to write the low and high halves of V, respectively, to separate `SharedTile` registers. All four PEs read both halves with `TMOV`. |

Each group of 32 channels has one E8M0 scale. Each lookup owner receives
only the unique rows its two tokens need. The device recomputes all IDs.
Each PE's 24 FP32 statistics hold eight sums of squares of X, eight sums
of squares of K and eight weighted dot products. RMS epsilon
is 1e-20 and the magnitude clamp is 1e-6. Masked positions retain the
original BF16 bits. The contiguous [8,4,64] and [32,64] residual views
both span 4096 bytes on their [HC owner](../hc_qa/tensor-shapes.md).

## Communication

K104 executes on 20 blocks per Device in one grouped submission using
platform collectives (`wse::allgather`, `wse::broadcast`, optional
`wse::gather` for 192-byte row-ID records when `observe=true`, and
`wse::allreduce<double>` for the 768-byte FP64 statistics buffer at offsets
`13248`/`14016`/`14784`). Cross-Device
barriers protect lookup publication, packet/statistic exchange, and the
reduced statistics before residual gating. A Block barrier orders the four
packet stripes before projection. The two BF16 V tiles remain local to
their producing PEs until shared via TMOV. Each of the 80 owners holds a
4608-byte collective directory (`ready[64]`, `Table<80>` statistics AllReduce,
`Table<4>` packet AllGather, `Table<20>` packet Broadcast, and optional
`Table<4>` row-ID Gather), totaling 368640 bytes across the die. Only
the four lookup owners reserve their actual table rows. Diagnostic KV
and root lookup observations are allocated only when requested.

## Whole cases

Rank 0 exposes row bytes [8,96], codes [8,6144] and scales [8,192].
All 80 owners expose BF16 KV [8,320] and Y [8,256]. The independent
[reference](golden.py) checks KV and Y per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. Other observations use exact equality.

- `fixed_batch` covers the full projection and gate.
- `masked` checks raw image-token BF16 bytes and the low-amplitude result for token 3.
- `remapped` uses the masked fixture and requires explicit owners [1,2,...,119,0].
- `all_masked` returns the original residual without launching Engram.
  Lookup, projection, statistics, reduction and V exchange do not run.
