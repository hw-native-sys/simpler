# Source tensor contract: c1_reindex_fa

## Source 120-Core deployment

For each query, 15 Cores use this layer's Q/W to recheck interleaved K from source-layer candidate blocks, publishing this layer's Top-512. Each FA query has two groups of 32 heads; each group uses 5 Cores to partition S, with 8 heads per PE. There are at most 128 window positions plus 512 compressed positions; each group root delivers [32,512].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Read producers | This layer's Q FP4+E8M0, W FP32, source-layer candidate blocks and valid counts, interleaved index K and compressed pool | Each query traverses only valid positions in candidate blocks; one interleaved block contains 8×64 B of codes and 8×4 B of E8M0 | Preserve logical position IDs; access interleaved pages and main KV pages through their respective page tables |
| LI scan and selection | 32 heads per query, head dimension 128; K grouped FP4/E8M0, position weights FP32[32]; valid history length floor((start+t+1)/1) | 15 Cores in three columns of the same reticle partition S in blocks of 8 positions, padding each stripe to a power-of-two block count; four PEs partition matrix tiles of 32 positions (4 candidate blocks at a time), masking invalid entries | Each query root gathers 15 summaries and selects at most 512 positions; the header contains an I32 valid count plus 512 I32 IDs, with unused IDs=-1 |
| Locate window and compressed records | Q BF16 [8,64,512], sink FP32 [64]; at most 128 window slots and at most 512 compressed IDs per query | Two groups of 32 heads per query; 5 Cores partition S in each group, with 8 heads per PE. Window-only mode partitions positions as 26/26/26/25/25. In sparse mode, the first Core handles the window, and each of the other 4 Cores handles at most 128 compressed records | Window U8[256,544] contains FP8[512]+BF16[16]; each compressed-pool row U8[320] contains 256 B of E2M1 FP4[512] codes and BF16[32] scales, grouped by 16 channels |
| Score and merge within group | Valid records decode to BF16[512]; skip window -1; locate compressed positions through the page table with 128 rows per page | Each head on each Core computes QK, an FP32 maximum and denominator; PV weights are rounded to BF16. The 5 Cores exchange statistics, counting sink once per head | Each group root publishes BF16[32,512], totaling [8,64,512]; WO-input reads heads from 16 roots |

Three standalone cases passed at historical commit `04fee4e`; see below for the validation status of the current source row-vector version.

`score_rounding_top512` covers the precision boundary of the old rearrangement. Compute multiply-adds per head in FP32, then round to BF16. Positions 511 and 512 tie on this path, so the smaller ID, 511, is selected.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0,3,30,33,60,63,90,93 |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_reindex_fa/kernels/orchestration/deploy.py)

## Current source scoring implementation and task boundaries (2026-12-07)

Preserve the QK direction: Q is `[32 heads,128]`, K is `[128,32 positions]`,
and the FP32 product is `[32 heads,32 positions]`. First use `TSTORE` to write the complete product to each PE's
workspace, then use `TLOAD` head by head to load rows `[1,32]` and convert to M32 layout; next use `TMULS`
to multiply by that head's weight and `TADD` to accumulate. Preserve the positive-value condition and per-head BF16 rounding. This version explicitly retains
a memory round trip for the complete intermediate matrix and must not be described as writing back only final scores.
See [score_scan_stripe](../../operators/c1_reindex_fa/kernels/incore/kernel.cpp).

The `prepare_query()` call has been removed. Q retains original code copying and scale separation; K restores
scalar nibble packing of the right operand, expanding each batch from 16 to 32 positions. Each PE still prepares its own operands; shared Q
has not been implemented, and there is no claim that all scalar preparation has been eliminated. Each PE uses 4480 B of workspace, with 8192 B still allocated.
Using `TPARTVIEW` directly to split M32 results into `[1,32]` rows does not satisfy the SDK storage-sharding contract;
the current source uses `TSTORE/TLOAD` and no longer uses `TGATHER`. A logical row does not imply a physically compact layout; performance requires measurement.

The 4096 B product buffer reuses workspace offset 0; Q/K have already been loaded into registers at this point, so original staged data is no longer used.
The next batch's K is repacked before loading, while Q registers are reused between batches. Final 128 B scores reside at offset
4352, without overlapping the product buffer; each PE has independent workspace, with unchanged allocation size.

Preparation, scoring, selection, gathering and merging still execute inside ID 75 `scan_and_select`.
History, score and summary publication synchronization and cross-Core gather are retained; empty shards publish zero counts and participate in communication.
Selected-position distribution, FETCH and common attention remain separately deployed.

## Removed old paths

Unused old bindings index_scan.py, index_cache.py and attention.py have been removed, along with
index_cache.cpp and index_projection.h; the latter two files' old rotate and RowMajor
register code was removed with the unused path. Standalone builds no longer export 70–74 or 80 and no longer compile old cache files.
The current source operator only rechecks supplied candidates; the old non-recheck branch's split page-table/code/scale fields,
recheck flag, candidate-block output capacity and buffers have been removed. Scan summaries now contain `1 + 2 * pos_cap` 32-bit words:
one count, pos_cap position IDs and pos_cap FP32 scores. Device Args and deployment SCAN_FIELDS
are reduced in the same order. Main KV-pool and common attention interfaces remain unchanged.

## Acceptance records

- Historical commit `04fee4e`: execution, protocol and numerical checks passed for three standalone cases.
  [Original CI record](https://github.com/zhusy54/wse-kernel-lib/actions/runs/47729630063/job/146336484450).
- Current source revision: using pinned platform fd5c159 and matching b19e8c0/ad5a231 toolchain, the complete standalone operator compiled and linked successfully.
  All 18 deployment and topology Host tests passed; added checks ensure old IDs are neither exported nor scheduled.
- 2026-12-08 TSTORE/TLOAD revision: numerical validation of a single-PE instruction chain passed (32/32), using the matching compiler and pinned gfrun on the same Host;
  18 Host tests passed. Complete standalone-operator/layer numerical results await CI
  and cannot inherit the old commit's PASS. An earlier explicit-M32 inline TGATHER experiment no longer asserted, but still had
  31/32 numerical errors, so that approach was not adopted.
- A comment mentions records of 83 Host tests and complete L24 passing at an old commit. Their original artifacts have not been obtained in this source run, so they are not listed as verified evidence.
- No before/after performance comparison was conducted, and no speedup is claimed. The Python 3.9 blocker is an early environment record; the checks above have since been completed with Python 3.12.
