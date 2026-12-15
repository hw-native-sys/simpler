# Source tensor contract: c1_reindex_fa

## Source 120-Core deployment

For each query, 15 Cores use this layer's Q/W to recheck interleaved K from source-layer candidate blocks, publishing this layer's Top-512. Each FA query has two groups of 32 heads; each group uses 5 Cores to partition S, with 8 heads per PE. There are at most 128 window positions plus 512 compressed positions; each group root delivers [32,512].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Read producers | This layer's Q FP4+E8M0, W BF16, source-layer candidate blocks and valid counts, interleaved index K and compressed pool | Each query traverses only valid positions in candidate blocks; one interleaved block contains 8×64 B of codes and 8×4 B of E8M0 | Preserve logical position IDs; access interleaved pages and main KV pages through their respective page tables |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, position weights BF16[32]; valid history length floor((start+t+1)/1) | 15 Cores in three columns of the same reticle partition S in blocks of 8 positions, padding each stripe to a power-of-two block count; four PEs partition matrix tiles of 32 positions (4 candidate blocks at a time), masking invalid entries | Each query root gathers 15 summaries and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1 |
| Locate window and compressed records | Q BF16 [8,64,512], sink FP32 [64]; at most 128 window slots and at most 512 compressed IDs per query | Two groups of 32 heads per query; 5 Cores partition S in each group, with 8 heads per PE. Window-only mode partitions positions as 26/26/26/25/25. In sparse mode, the first Core handles the window, and each of the other 4 Cores handles at most 128 compressed records | Window U8[256,544] contains FP8[512]+BF16[16]; each compressed-pool row U8[320] contains 256 B of E2M1 FP4[512] codes and BF16[32] scales, grouped by 16 channels |
| Score and merge within group | Valid records decode to BF16[512]; skip window -1; locate compressed positions through the page table with 128 rows per page | Each head on each Core computes QK, an FP32 maximum and denominator; PV weights are rounded to BF16. The 5 Cores exchange statistics, counting sink once per head | Each group root publishes BF16[32,512], totaling [8,64,512]; WO-input reads heads from 16 roots |

The Host converts the standalone logical FP32 weights to BF16 once.
Linked L24 inputs use the 64-byte resident BF16 row directly. Single-row
and eight-row Q views use byte strides 0 and 2176 respectively.

`score_rounding_top512` tests the Top-512 boundary. The first head adds
`-2^-25` at position 511. The BF16 fused multiply-add chain gives 1.0078125
and 1.015625 at positions 511 and 512 respectively. Position 512 enters the
result. This case checks the exact selection order and the original
per-owner attention bounds. The other cases check valid Top-512 membership
and compare online sparse attention with absolute tolerance 0.003, relative
tolerance 0.03 and zero outliers. The two outputs share one operator precision check. For
`fixed_batch` and `score_rounding_top512`, a separate exact comparison checks
all 80 `selection_fa` headers in logical block order. For the other cases,
the 80 copies must agree with their respective roots under the original
threshold tie rule.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `selection_fa` | `[1, 2052]` | u8 | Columns 0, 1, 3 and 4 of each reticle |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_reindex_fa/kernels/orchestration/deploy.py)

## Scoring and task boundaries

Q is `[32 heads,128]`, K is `[128,32 positions]` and their FP32 product
is `[32 heads,32 positions]`. Each PE stores that product in its own workspace
with `TSTORE`. For each head, `TLOAD` loads a `[1,32]` M32 row, `TMAXS` applies
ReLU and `TCVT` converts to BF16. `TEXPANDS` broadcasts the head's BF16 weight.
`TFMA` accumulates in head order 0 through 31, rounding to BF16 after each
fused operation. A final `TCVT` converts scores to FP32.
See [score_scan_stripe](../../operators/c1_reindex_fa/kernels/incore/kernel.cpp).

Each PE copies Q codes and scales separately and packs K nibbles for
32 positions. The workspace uses 4480 of the allocated 8192 bytes per PE.
The 4096-byte product at offset zero reuses the operand staging space after
loading Q and K. Each subsequent batch repacks K and reuses the Q registers.
The final 128 bytes of scores start at offset 4352.

Preparation, scoring, selection, gathering and merging still execute inside ID 75 `scan_and_select`.
History, score and summary publication synchronization and cross-Core gather are retained; empty shards publish zero counts and participate in communication.
Each Scan reads its own `cand_pool` row of 2049 signed 32-bit words.
The 120 rows come from L20 in a resident chain or from validated Host rows.
The root synchronizes its four PEs after writing the selected positions.
Inside Scan, all 15 stripes join the publication barriers while ranks 0 through 9
receive their own 513-word selection header. [Fetch](../../common/sparse_attn/fetch.py)
(ID 56) consumes these same addresses on lanes 1 through 4, then attention
(ID 134) consumes the local records and count. The shared home GM pool and
the source-specific compressed and interleaved page tables remain distinct.

Each summary contains `1 + 2 * pos_cap` 32-bit words for count, IDs and scores.
