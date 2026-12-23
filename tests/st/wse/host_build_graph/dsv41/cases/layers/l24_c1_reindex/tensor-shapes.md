# l24_c1_reindex

The default Gate score producers store `selected` and `weights` for token `r`
on child `r % 4`, Core `r // 4`. Slot outputs use the expert placement.

The L25 fixture runs the full native predecessor and its original golden checks.

## Current 120-core deployment

L24 checks the inherited `index_cache_basis` before starting the front.
Its one grouped invocation uses K138 for rescoring, K134 for paged
attention and the original WO, HC, Gate and FFN stages for the tail.

The file-backed case reconstructs 15 local candidate headers per token
from the eight verified roots. The resident case uses all 120 original
L20 addresses. For this short history, only stripes 7 and 14 may score
records. They read the local 2,176-byte Q and 64-byte BF16 weight rows.
Stripe zero merges the ordered summaries. The remaining directory slots
use real local control words and have no score payload.

K138 publishes the active portion of each I32[513] selection at ten
receivers per token. The static tail stays at -1. K134 reads the valid
compressed records once per token and shares them between head halves.
The resident L25 reader keeps the same 80 complete selection bindings.

The following is the device end-state view for `l24_c1_reindex`. Shapes include the capacity and padding actually observed in this case.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `selected_positions` | `[1, 2052]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
| `slot0_result` | `[16, 5120]` | bf16 | 0 |
| `slot1_result` | `[16, 5120]` | bf16 | 30 |
| `slot2_result` | `[16, 5120]` | bf16 | 60 |
| `slot3_result` | `[16, 5120]` | bf16 | 90 |
| `window` | `[256, 544]` | u8 | 0–1, 3–4, 6–7, 9–10, 12–13, 15–16, 18–19, 21–22, 24–25, 27–28, 30–31, 33–34, 36–37, 39–40, 42–43, 45–46, 48–49, 51–52, 54–55, 57–58, 60–61, 63–64, 66–67, 69–70, 72–73, 75–76, 78–79, 81–82, 84–85, 87–88, 90–91, 93–94, 96–97, 99–100, 102–103, 105–106, 108–109, 111–112, 114–115, 117–118 |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_count` | `[1, 8]` | u8 | 24–25, 54–55, 84–85, 90–119 |

## Task order and tensor sources

[hc_qa](../../hc_qa/tensor-shapes.md) → [qa_norm](../../qa_norm/tensor-shapes.md) → [window_qkv](../../window_qkv/tensor-shapes.md) → [window_cache](../../window_cache/tensor-shapes.md) → [Q](../../q/tensor-shapes.md) → [Weights](../../weights/tensor-shapes.md) → [c1_reindex_fa](../../c1_reindex_fa/tensor-shapes.md) → [wo_input](../../wo_input/tensor-shapes.md) → [wo_projection](../../wo_projection/tensor-shapes.md) → [hc_ffn](../../hc_ffn/tensor-shapes.md) → [gate](../../gate/tensor-shapes.md) → [ffn](../../ffn/tensor-shapes.md)

L20 candidate headers I32[2049], their valid counts, split K[position,64] and scales[position,4] from 8 owners, page tables, and the main pool enter L24; this layer rechecks them with local Q/W and publishes new I32[513] selection headers. [Address lookup](../../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses)

## Precision and handoff

The standalone CPU reference checks all eight selection headers exactly.
The separate `layer_precision` check uses `evaluate_recipes(..., wse_mhc=True)`
for every output, including those headers. The device uses Recipes Gate
dispatch, compensated WQ-B and FFN projections, BF16 Gate and Up outputs
before SwiGLU, and online softmax.

Before the Q/W projection, the reader verifies L20 acceptance and checks
the quantization basis. It reads the compressed pool and table, the eight
candidate headers and split records. The independent CPU reference
recomputes L20 candidates, combined K and the page table from logical inputs.
The checks include the [L20 FP4 limits](../l20_c1_full/tensor-shapes.md#precision-and-handoff).
The L24 archive records the actual predecessor reads and execution digests.

The resident reader verifies every candidate against the same live L20
publication before preparing the front and again at Scan binding. A changed
endpoint or a stale completion invalidates the borrow. One batch binds the actual
Scan and attention operands. A confirmed rejection releases the failed
preparation and leaves the original producer responsible for its cache.

Gate dispatch rounds MX scales up for both local and remote inputs. Each
valid expert row has an independent `FFN_RESULT` budget (relative difference
threshold 0.002, at most 1% outside). Padding must match exactly.

## Whole-layer replay

From cann-recipes-infer at `2239704f`, put the Simpler root on `PYTHONPATH`
and set `DSV41_FIXTURES` to the writable fixture directory and
`DSV41_RUN_ROOT` to the run containing the accepted L20 outputs.
Run the following on a single visible Ascend 950 with the QSLI metadata operator installed.

```bash
python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex.whole_layer_recipes --out /tmp/l24-replay
```

Use a fresh output directory. The staged replay in `recipes.py` remains available.
The full replay checks selection membership, counts and padding. Indexer query
rotation is diagnostic. The independent CPU forward supplies the acceptance
reference. Same-input combine and HC Post checks isolate propagation errors.
