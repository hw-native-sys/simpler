# Source tensor contract: c1_compressor

## Projection and resident sources

One grouped submission of K60 launches twenty Blocks per Device. Group 3 covers all four PEs of
the 80 actual projection Cores in canonical physical order. The other 40 Cores have no C1 workspace.
Each K64 logical rank owns one BF16 [8,64] activation and BF16 [64,512] weight matrix. A Host
activation is initialized in place. A resident HC input names the completed publication, or
the actual pending normalization operand of the same graph. Displaced completed inputs use a
bounded indexed gather into local SRAM before projection. All registered sources stay live
until consumption drains.

Each PE keeps its N128 partition through eight N16 Cube blocks. A single Shared load and TMOV
supply X to all four PEs. After a Group drain, each row owner reduces four N32 chunks per PE
in projection rank order 0 through 79. All 128 N32 sums land directly in their final FP32 rows.
Only these eight receivers hold a reduction table and, for normalization, gamma.

## Standalone and cache outputs

Collected cases preload each final U8 [8,2176] query in its logical row and shard order.
Each PE rounds its projected N128 to BF16 RNE, sums squares and combines four partial sums in
column order using masked shared TMOV. The device RMS uses epsilon 1e-6. The original independent
precision reference is described below. Each row owner writes its own slice of BF16 [8,512].
After a second Group drain the remaining rows are gathered from the seven or eight actual
sources into all 80 replicas. A third drain fences reuse. Projection-only resident cases have
two Group rounds. With a second batch the same invocation retains the FP32 rows of both batches
on their eight receivers. All other projection ranks reuse private partials after the Group drain.

For cache writes the eight row owners share the K input sites. PE0 computes the original
32 by 16 normalization reduction for its entire row. Four PEs then encode a 320-byte GM record
using the prevalidated page slot. PE3 rotates the final 64 channels. Each K receiver reads
one unrotated BF16 N64 slice from every normalized row into its padded input. The final Group
drain precedes K132. Separate prefix allocations preserve both batches of a cross-page invocation.

The following views are observed on the independent collected cases. Two-batch cases observe
both sets using suffixes `_0` and `_1`.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[8, 512]` | bf16 | 80 working Cores |
| `q_gather` | `[8, 2176]` | u8 | 80 working Cores |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_compressor/kernels/orchestration/deploy.py)

## Precision

The independent CPU projection uses FP64 accumulation and rounds to FP32.
RMSNorm uses epsilon `1e-20`. The per-owner comparisons are followed by one
logical precision check across all registered outputs. For the logical projection the
absolute and relative tolerances are both 0.001, with zero errors allowed.
For normalized BF16 output they are 0.0001 and 1/128, with at most
`round(0.005 * elements)` errors. Query bytes and agreement across all
80 copies of each collected output are exact for every batch.
