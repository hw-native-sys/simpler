# Source tensor contract: c1_compressor

## Projection and resident sources

One grouped submission of K60 launches twenty Blocks per Device. Group 3 covers all four PEs of
the 80 actual projection Cores in canonical physical order. The other 40 Cores have no C1 workspace.
Each K64 logical rank owns one BF16 [8,64] activation and BF16 [64,512] weight matrix. A Host
activation is initialized in place. A resident HC input names the completed publication, or
the actual pending normalization operand of the same graph. Displaced completed inputs use a
rank-local AllToAllV plan with per-batch landing storage. All registered sources stay live
until consumption drains.

Each PE keeps its N128 partition through eight N16 Cube blocks. A single Shared load and TMOV
supply X to all four PEs. After local projection, each row owner reduces four N32 chunks per PE
in projection rank order 0 through 79. All 128 N32 sums land directly in their final FP32 rows.
All Cores hold their own send lists. Only the eight receivers reserve a per-batch
80 × 2048-byte FP32 landing region and, for normalization, gamma.
Deployment initializes both notification words per phase. Each invocation uses one input Group barrier.

## Standalone and cache outputs

Each PE rounds its projected N128 to BF16 RNE, sums squares and combines four partial sums in
column order using masked shared TMOV. The device RMS uses epsilon 1e-6. The original independent
precision reference is described below. Each row owner writes its own slice of BF16 [8,512].
Standard WSE collectives deliver the missing rows to each replica.
Projection-only cases omit this phase. The eight receivers retain separate FP32
rows for both batches. The other ranks may reuse partials after local source completion.

For cache writes the eight row owners share the K input sites. PE0 computes the original
32 by 16 normalization reduction for its entire row. Four PEs then encode a 320-byte GM record
using the prevalidated page slot. PE3 rotates the final 64 channels. Each row owner sends
one unrotated BF16 N64 slice into each K receiver's padded input. The completion
edge precedes K132. Separate prefix allocations preserve both batches of a cross-page invocation.

The following views are observed on the standalone normalization cases. Two-batch cases observe
both sets using suffixes `_0` and `_1`.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[1, 512]` | bf16 | Working-group ranks 0–7 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_compressor/kernels/orchestration/deploy.py)

## Precision

The independent CPU projection uses FP64 accumulation and rounds to FP32.
RMSNorm uses epsilon `1e-20`. The per-owner comparisons are followed by one
logical precision check across all registered outputs. For the logical projection the
absolute and relative tolerances are both 0.001, with zero errors allowed.
For normalized BF16 output they are 0.0001 and 1/128, with at most
`round(0.005 * elements)` errors.
