# Source tensor contract: c1_compressor

## Projection and resident sources

K60 launches 80 projection Blocks on one Device and one sender Block per external source Core. Group 3 covers all four PEs of
the 80 actual projection Cores in canonical physical order. The other 40 Cores have no C1 workspace.
Each K64 logical rank owns one BF16 [8,64] activation and BF16 [64,512] weight matrix. A Host
activation is initialized in place. A resident HC input names the completed publication, or
the actual pending normalization operand of the same graph. Displaced completed inputs use a
paired AllToAllV send into local SRAM before projection. All registered sources stay live
until consumption drains.

Each PE keeps its N128 partition through eight N16 Cube blocks. A single Shared load and TMOV
supply X to all four PEs. After a Group drain, all 80 projection ranks reduce the 16,384-byte
FP32 partial buffer via `wse::allreduce<float>(80, SUM)` into `ReduceDstOff` (offset
`8192` within each `73,728`-byte batch slice). Each row owner then copies its reduced 512-column
row back into `partial` before normalization. Only the eight row owners hold gamma for normalization.

Each projection receives its workspace, activation and read-only weight slice followed by
eight scalar controls. In L20 the first 65,536 model bytes contain WK. Row owners
also read 2,048 gamma bytes. Their workspace is 91,328 bytes, compared with
90,176 bytes on the other projection Cores. For each row owner the normalization result
is the AllToAll source. The K input begins at the same address as the destination prefix.

## Standalone and cache outputs

Each PE rounds its projected N128 to BF16 RNE, sums squares and combines four partial sums in
column order using masked shared TMOV. The device RMS uses epsilon 1e-6. The original independent
precision reference is described below. Each row owner writes one BF16 [1,512] row.
The second Group drain protects projection reads before any workspace reuse.
Both standalone normalization and resident projection use two rounds per batch.
With a second batch the same invocation retains the FP32 rows of both batches
on their eight receivers. All other projection ranks reuse private partials after the Group drain.

For cache writes the eight row owners share the K input sites. PE0 computes the original
32 by 16 normalization reduction for its entire row. Four PEs then encode a 320-byte GM record
using the prevalidated page slot. PE3 rotates the final 64 channels. The eight row owners
(ordered by `row = 0..7`) then execute `wse::alltoall(8, 128 B)` to transpose their unrotated
BF16 rows into each K receiver's `[8, 64]` padded input. The final Group
drain precedes K132. The `k_prefix0` and `k_prefix1` views point to separate K inputs for the
two batches of a cross-page invocation.

The following views are observed on the standalone normalization cases. Two-batch cases observe
both sets using suffixes `_0` and `_1`.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[1, 512]` | bf16 | Working-group ranks 0–7 |

[Physical coordinates, data types and address lookup](../../README.md#coordinates-encoding-and-runtime-addresses) · [Deployment](program.py)

## Precision

The independent CPU projection uses FP64 accumulation and rounds to FP32.
RMSNorm uses epsilon `1e-20`. The per-owner comparisons are followed by one
logical precision check across all registered outputs. For the logical projection the
absolute and relative tolerances are both 0.001, with zero errors allowed.
For normalized BF16 output they are 0.0001 and 1/128, with at most
`round(0.005 * elements)` errors.
