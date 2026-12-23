# l25_c1_reuse

The default Gate score producers store `selected` and `weights` for token `r`
on child `r % 4`, Core `r // 4`. Slot outputs use the expert placement.

The Simpler test in this directory checks the logical outputs against the CPU reference and verifies the resident Device and Core bindings.

## Current 120-core deployment

The file-backed case binds the selected IDs from the eight verified
L24 roots. The resident chain borrows the 80 selection endpoints,
the shared L20 pool and its reader page prefixes. Both paths check
the provenance of the L24 IDs and the L20 cache.

A single grouped Run covers the front, K134 attention and the four
expert slots. Each five-Core group uses lane zero for the private L25
window. Only occupied compressed segments need a record buffer. One
primary per visible segment reads the ordered IDs and shares the
320-byte rows with the other half of the heads. Each segment covers
at most 128 records. The short-history chain uses eight reader pairs.

The device consumes verified L20 and L24 handoffs. The WSE reference recomputes
the compressed pool and selections from logical inputs on CPU. L25 `golden.py`
uses the math shared with standalone operators for mHC, Q/KV projection,
window update, C1 Reuse Attention, WO, and Gate. Activations, expert IDs, and weights from Gate
feed four slots.
Its Gate uses `DSV41_GATE_RECIPES_DISPATCH` for local routed rows with upward-rounded MX32 scales.
Cross-rank requests use the sample’s prequantized FP8 and scale bytes. The shared slot retains OCP quantization
and the original local request order. `DSV41_FFN_RECIPES_BF16` rounds Gate and Up to BF16 before SwiGLU.
Standalone L25 uses compensated WQ-B and online softmax. Its FFN uses the standard projection.
The resident [three-layer case](../../multilayers/l20_l24_l25/tensor-shapes.md) uses the same Gate dispatch, compensated FFN
projections and keeps the Down shards for combine.

The following is the device end-state view for `l25_c1_reuse`. Shapes include the capacity and padding actually observed in this case.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `slot0_result` | `[16, 5120]` | bf16 | 0 |
| `slot1_result` | `[16, 5120]` | bf16 | 30 |
| `slot2_result` | `[16, 5120]` | bf16 | 60 |
| `slot3_result` | `[16, 5120]` | bf16 | 90 |
| `window` | `[256, 544]` | u8 | 0–1, 3–4, 6–7, 9–10, 12–13, 15–16, 18–19, 21–22, 24–25, 27–28, 30–31, 33–34, 36–37, 39–40, 42–43, 45–46, 48–49, 51–52, 54–55, 57–58, 60–61, 63–64, 66–67, 69–70, 72–73, 75–76, 78–79, 81–82, 84–85, 87–88, 90–91, 93–94, 96–97, 99–100, 102–103, 105–106, 108–109, 111–112, 114–115, 117–118 |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 0–23 |
| `slot0_expert_input_s` | `[16, 160]` | u8 (E8M0) | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 30–53 |
| `slot1_expert_input_s` | `[16, 160]` | u8 (E8M0) | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 60–83 |
| `slot2_expert_input_s` | `[16, 160]` | u8 (E8M0) | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_count` | `[1, 8]` | u8 | 24–25, 54–55, 84–85, 90–119 |
| `slot3_expert_input_q` | `[16, 5120]` | u8 (E4M3) | 24–25, 54–55, 84–85, 90–119 |
| `slot3_expert_input_s` | `[16, 160]` | u8 (E8M0) | 24–25, 54–55, 84–85, 90–119 |

## Task order and tensor sources

[hc_qa](../../hc_qa/tensor-shapes.md) → [qa_norm](../../qa_norm/tensor-shapes.md) → [window_qkv](../../window_qkv/tensor-shapes.md) → [window_cache](../../window_cache/tensor-shapes.md) → [c1_reuse_fa](../../c1_reuse_fa/tensor-shapes.md) → [wo_input](../../wo_input/tensor-shapes.md) → [wo_projection](../../wo_projection/tensor-shapes.md) → [hc_ffn](../../hc_ffn/tensor-shapes.md) → [gate](../../gate/tensor-shapes.md) → [ffn](../../ffn/tensor-shapes.md)

IDs and valid counts are read from the eight query roots of L24 in this run, while the compressed pool and page tables are read from L20 in this run; private windows are updated according to the L25 local slots. [Address lookup](../../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses)

## Native verification and offline replay

The standalone scene binds the independent CPU result to `l25-reference-<sha256>.npz` before launch.
The `window` view carries the digest and file identity for the entire scene. All 118 device outputs
use `layer_precision`. Every dispatch replica and window byte is checked. Gate aligns routed rows by
(source rank, token), checks local expert IDs against the observed route indices and checks selection
weights. Each valid result row has its own FFN 1% budget. Padding in the expert results is exact.
The native manifest stores the bound archive and every observation grouped under its output.
Reading the manifest verifies the digest, per-output references and comparisons again.

The separate `recipes.py` tool targets Recipes `2239704f` with the same verified L20 and L24 artifacts.
It uses the shared DecoderLayer replay. The six routed rows are accumulated
in route order with FP32 weights and rounded to BF16 once before the BF16
shared addition. The independent CPU forward checks the final HC Post
output of shape `[8, 4, 5120]`. Replaying dispatch, combine and HC Post
on captured operands isolates errors at each boundary.

Use the [L24 replay environment](../l24_c1_reindex/tensor-shapes.md#whole-layer-replay)
with accepted L20 and L24 outputs in the same run.

```bash
python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.recipes --out /tmp/l25-replay
```

The wsesim case ends at the four expert result tensors and needs no NPU packages.
