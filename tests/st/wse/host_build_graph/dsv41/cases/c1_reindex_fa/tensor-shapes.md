# Source tensor contract: c1_reindex_fa

## Source 120-Core deployment

For each query, 15 Cores use this layer's Q/W to recheck split K and scales from source-layer candidate blocks, publishing this layer's Top-512. Each FA query has two groups of 32 heads; each group uses 5 Cores to partition S, with 8 heads per PE. There are at most 128 window positions plus 512 compressed positions; each group root delivers [32,512].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Read producers | This layer's Q FP4+E8M0, W BF16, source-layer candidate blocks and valid counts, split index K and scales and compressed pool | Each query traverses only valid positions in candidate blocks; each block reads 8×64 B of codes and 8×4 B of E8M0 | Preserve logical position IDs; access split index pages and main KV pages through their respective page tables |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, position weights BF16[32]; valid history length floor((start+t+1)/1) | 15 Cores in three columns of one reticle divide the candidate blocks into stripes. Each Core scores 128 positions per tile (32 per PE) and masks invalid entries | Each query root combines nonempty summaries in stripe order and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1 |
| Locate window and compressed records | Q BF16 [8,64,512], sink FP32 [64]; at most 128 window slots and at most 512 compressed IDs per query | Two groups of 32 heads per query; 5 Cores partition S in each group, with 8 heads per PE. Window-only mode partitions positions as 26/26/26/25/25. In sparse mode, the first Core handles the window, and each of the other 4 Cores handles at most 128 compressed records | Window U8[256,544] contains FP8[512]+BF16[16]; each compressed-pool row U8[320] contains 256 B of E2M1 FP4[512] codes and BF16[32] scales, grouped by 16 channels |
| Score and merge within group | Valid records decode to BF16[512]; skip window -1; locate compressed positions through the page table with 128 rows per page | Each head on each Core computes QK, an FP32 maximum and denominator; PV weights are rounded to BF16. The 5 Cores exchange statistics, counting sink once per head | Each group root publishes BF16[32,512], totaling [8,64,512]; WO-input reads heads from 16 roots |

The Host converts the standalone logical FP32 weights to BF16 once.
Linked L24 inputs use the 64-byte resident BF16 row directly. Single-row
and eight-row Q views use byte strides 0 and 2176 respectively.

`score_rounding_top512` tests the Top-512 boundary. The first head adds
`-2^-25` at position 511. The BF16 fused multiply-add chain gives 1.0078125
and 1.015625 at positions 511 and 512 respectively. Position 512 enters the
result. This case checks all 512 IDs in ascending order and the original
per-owner attention bounds. Both `score_rounding_top512` and `fixed_batch`
compare all 80 `selection_fa` headers against independently computed rows.

For the remaining cases, the CPU selects the Top-512, breaking ties by
smaller global ID, and uses those IDs to compute the attention reference.
Each root must match the CPU count, ascending IDs and `-1` padding.
All receiver copies must match their roots. Online sparse attention
uses absolute tolerance 0.003, relative tolerance 0.03 and zero outliers.
`history_128k` includes an empty query, 2048 shuffled candidates per
nonempty query, partial tail blocks, a tied query and independently mapped
split and combined pages.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `selection_fa` | `[1, 2052]` | u8 | Columns 0, 1, 3 and 4 of each reticle |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/retrieval/kernels/orchestration/deploy.py)

## Scoring and task boundaries

Reindex shares [Scan 138](../../common/index_scan_tile.h) with
[C1 Retrieval](../c1_retrieval/tensor-shapes.md). Each of the 120 Cores
reads a `cand_pool` row from L20 or the Host with an I32 count and space
for 2048 I32 block IDs. For standalone Host rows without a fixed placement,
the eight split K and scale replicas go to the Cores with the most valid
positions in their assigned stripes. A resident cache retains its original
physical owners. Scan moves a partial block to the end of its
stripe to mask invisible positions. Empty stripes report zero.
The root writes up to 512 positions in ascending ID order and synchronizes
its four PEs. Reindex produces no new candidate list.
Inside Scan, all 15 stripes join the publication barriers while ranks 0 through 9
receive their own 513-word selection header. [Attention](../../operators/sparse_attn/kernels/orchestration/reuse.py)
(ID 134) follows Scan in the same graph. Each active pair reads the actual count.
One primary delivers the selected records to both halves before local decode. The shared home GM pool and
the source-specific compressed and split index page tables remain distinct.

Only stripes that can receive a candidate block reserve score inputs,
K/S staging and ID/BF16 score intervals. At visible lengths 9 through
16 only stripes 7 and 14 can score. Stripe 0 merges and retains its
selection scratch. Each of the other 14 stripes keeps its directory
entry, pointing to the local control prefix when it can never send.
The merger derives their live widths from the same candidate header,
including the position of a partial block. It obtains the ID capacity
of each sender from its packet extent. Only live entries move.
The root supplies its local header directly. Nine other Cores receive
the count and its bounded position segment. A runtime count below
`min(visible, 512)` requires filling the remaining IDs in that segment
with `-1`. The constant tail beyond that maximum is initialized once per
batch at each receiver. All attention readers retain a full 2052-byte header.

A resident rescan requires the original [L20 publication](../../common/candidate_pool.py).
K138 writes the ordered 8196 B root directly in its final slot and
distributes it to the other 14 receivers in its selection barrier round. Hold all 120 destinations and the matching
cache generation until the rescan has completed. Reject mixed generations
even when the replacement header has the same length or count.

Plan attention and Scan together. Protect fixed headers and cache inputs
before allocating dynamic storage. Validate the cache images and page order
and complete the SRAM batch before the single Host pool upload, if needed. A partial upload
invalidates the preparation. The next attempt initializes a complete plan.

## Production QSLI replay

[The QSLI replay](recipes_qsli.py) runs the production quantized sparse
lightning indexer and its metadata operator at cann-recipes-infer revision
`2239704f`. It shares `retrieval.reindex_scores` with the WSE selection
check. Only visible candidate positions qualify. The Top-K comparison
permits ties at the cutoff and checks counts, duplicates and padding.
