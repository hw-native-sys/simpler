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

Each Block binds eight tensors and seven scalar controls. Projection ranks
bind a workspace, read-only activation and weights. Each cache writer binds
one 320-byte GM output and a 1,024-byte K.X output per batch. The remaining
slots partition the rank's activation and weights into disjoint input slices.
Across Runs, a resident HC sender reads the original 1,024-byte norm field
in the HC frame. Its eight input slots partition one field into 128-byte
slices or two fields into 256-byte slices. The receiver's workspace covers
both the landing and the private notification word.

For each batch, a local projection tracks its own activation. A projection
receiving a remote shard reads its landing and uses its activation slots
to track the shard it sends from its own Core. If it sends none, the
unused source descriptors have `NO_DEP`. The actual read is tracked once
on the sender. If multiple fixed shards share one Core, its local read
takes priority, followed by one outgoing shard if the slot is free.
Each additional outgoing shard is tracked once in an available receiving
Block of the same Task. Only those extra slots can refer to another
Core's read. The transfer table always uses the original source addresses.

For fixed native BF16 inputs, an external sender uses slots 1, 5, 6 and 7
for the read-only source slices. Slots 0, 2, 3 and 4 supply only fixed U8
addresses with `NO_DEP`. The receiver tracks those byte ranges through
its workspace, including the input plan, landing and notification. In L20 the first 65,536 model bytes contain WK. Row owners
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
BF16 rows into the first eight rows of each padded 128-row K input. The final Group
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
