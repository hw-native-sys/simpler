# Source tensor contract: lm_head

`full_vocabulary` uses 8 positions (MTP7) from one request. One `vocab_project` task launches 120 logical blocks, with 4 PEs per Core. The device computes W × Xᵀ and delivers the result in [position,vocabulary column] order.

| Tensor | Logical shape and dtype | Device storage and partitioning |
| ------ | ----------------------- | ------------------------------- |
| X | BF16 [8,5120], normalized | The SRAM batch writes the complete X directly at each consuming Core. A local 40-byte Endpoint gives PE0 the source of K64 panels for Shared B. The row stride is 5120, the physical panel is [8,64], and the right operand has effective shape [64,8]. |
| W | BF16 [129280,5120] | Partitioned along the vocabulary axis; each Core stores [N,5120] in row-major order. Each PE's Local A panel is [16,64], reading the weights of 16 adjacent words. When binding existing weights, validate the local BF16 [vocab,hidden] layout for each owner. |
| logits | BF16 [8,129280] | Each PE accumulates 80 K64 panels in FP32 [16,8]. At the final stage, it converts to BF16 in registers and uses native strided TSTORE (the source MSCATTER mapping) to write elements [word,token] into the local shard [token,n+word], where n is that PE's starting word column. |

Load 80 Shared B panels of 1 KiB each in K-dimension order. One panel serves all 17 groups of N16 projections before switching to the next panel. Each Core reads its local 80 KiB replica through the existing four-Tensor ABI. Each PE allocates its 17 FP32 partial sums carried across stages (each a 1 KiB Local Tile) to 9 U-queue entries and 8 M-queue entries. Each time, it reads the oldest valid partial sum from the queue corresponding to that group and writes the updated value into the same queue. The T queue holds the current stage's weights and final BF16 conversion. Native strided stores need no offset tensor.

In group g, PE p starts at word column 64g + 16p. In a 1072-column shard, only 3 blocks in the last group are valid; PE3 reads that group's first valid weight block and participates in cooperative matrix multiplication, but skips the final writeback. In a 1088-column shard, all PEs write back all 17 groups.

For logical block i, define b(i) = 16⌊8080i/120⌋. This Core owns [b(i), b(i+1)), with N = b(i+1) − b(i). Output views partial_1072 (80 Cores) and partial_1088 (40 Cores) record the block, physical owner and starting shard address. The address of global word v at position t is the starting address + 2×(t×N + v − b(i)); each shard has an effective length of 16N bytes.

The native input remains a `SharedTile<SharedMatrixRight<BF16,8,64>>` loaded with `TLOAD<8>`. The four physical PEs share the operator-local LINX CoreContext; every PE executes all 17 matrix groups for every K64 panel, including PE3 in the 1072-column tail.

## Placement and lifetime

All 120 ranks participate. The application retains the original 80 K64 groups, weight order, strided stores and logical output mapping. One submission dispatches one Task with 120 Blocks on one Device. The only shared-memory broadcast is local to a Core. No device task constructs a static replica.

The initial batch uploads 1,323,827,200 B of weights, 9,830,400 B of X and 4,800 B of local Endpoint records. The output occupies 2,068,480 B of runtime storage. Each Core reserves one aligned activation and output frame plus its own weight allocation, at most 11,240,488 B before allocator alignment. A remapped resident invocation transfers the original allocation ownership and initializes only the 240 X and directory fields. Replay reuses that binding without initialization.

## Connected projection

The [combined output head](../layers/lm_head/tensor-shapes.md) binds the
resident z replica as X. Standalone, Draft and Target all convert the
final FP32 register tile to BF16 before the strided store. Orchestration validates
the exact output size per rank before launch. The connected K2 has three
separate views for z, partial and W, and takes the vocabulary rank as its
only scalar. The local Shared panel source comes directly from K255's output
address. The BF16 partial occupies 16N bytes on its own allocation.
The byte offset within the partial is 2 × (t × N + v − b(i)).

The full BF16 output occupies 2,068,480 B on the 120 vocabulary Cores.
Target passes those views to [sampling](../sampling/tensor-shapes.md)
after K2 completion. Draft returns the base scores directly.
