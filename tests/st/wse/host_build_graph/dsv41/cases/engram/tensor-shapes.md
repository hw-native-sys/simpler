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
| Gather | MXFP8 codes [8,6144] and scales [8,192] | Each of 80 Cores gathers a full packet. PE p broadcasts source p’s two 6336-byte rows to the group. |
| WKV | MXFP8 [8,6144] times [6144,25600] produces BF16 [8,25600] | Each owner stores [6144,320] codes and [320,192] scales. PE p computes two N32 tiles of K for stream p. PEs 0 and 2 also produce the low and high halves of V. The 48 K128 panels accumulate in FP32 before BF16 RNE conversion. |
| Gate | BF16 X and K [8,4,5120], V [8,5120], FP32 gate weight [4,5120], boolean mask [8] produce BF16 Y [8,4,5120] | Each PE owns one stream. PE p joins its own 80-Core FP64 AllReduce. PEs 0 and 2 use masked `TMOV` to write the low and high halves of V, respectively, to separate `SharedTile` registers. All four PEs read both halves with `TMOV`. |

Each group of 32 channels has one E8M0 scale. Each lookup owner receives
only the unique rows its two tokens need. The device recomputes all IDs.
Each PE's 24 FP32 statistics hold eight sums of squares of X, eight sums
of squares of K and eight weighted dot products. RMS epsilon
is 1e-20 and the magnitude clamp is 1e-6. Masked positions retain the
original BF16 bits. The contiguous [8,4,64] and [32,64] residual views
both span 4096 bytes on their [HC owner](../hc_qa/tensor-shapes.md).

## Communication

K104 executes 20 Blocks per Device in one grouped submission. All 80
Deployment initializes arrival and target pairs before the first Group barrier.
Four Broadcast calls use distinct lookup roots and packet destinations.
The optional Gather sends four 192-byte row-ID records to rank 0. Rank 2
relays two records in the local statistics region before those statistics
become live. A Block barrier orders all packet stripes before projection.

Each PE widens 24 FP32 statistics and pads to 32 FP64 elements. Each
80-Core AllReduce has a 512-byte scratch stride and 13 arrival and target pairs per PE (104 bytes).
The first 24 results round once to FP32. The two BF16 V tiles stay local
until shared via TMOV. Each 23184-byte Host-prepared directory contains
ordered parent PE indices and buffer records for four broadcasts, four
reductions and the four-rank Gather. Only the four lookup owners reserve
their actual table rows. Diagnostic KV and lookup outputs remain optional.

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
