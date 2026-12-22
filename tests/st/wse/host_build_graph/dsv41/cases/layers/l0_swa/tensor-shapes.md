# L0 SWA full-layer case

The native case retains batch 8, hidden 5120, 64 attention heads, 384 expert
scores and four complete expert-slot outputs. The selected runtime is the
explicit `tests/st/wse/configs/l25_c1_reuse_30core.json` model, four Devices,
30 Cores per Device, four PEs per Core. The shared default remains 36 Cores.

| Observation | Shape including owners | Dtype | Source logical owners |
| ----------- | ---------------------- | ----- | --------------------- |
| slot0_result .. slot3_result | [1,16,5120] each | decoded BF16 as FP32 | 0,30,60,90 |
| window | [80,256,544] | UINT8 | FA_GROUPS in source geometry |
| selected | [8,1,24] | UINT8 | 0..7 |
| weights | [8,1,6] | FP32 | 0..7 |
| slot0_count .. slot2_count | [24,1,8] each | UINT8 | respective EXPERT_UP members |
| slot3_count | [36,1,8] | UINT8 | shared EXPERT_UP members |
| slot0_map .. slot2_map | [1,16,8] each | UINT8 | respective expert root |
| slot0_index_i .. slot2_index_i, i=0..15 | [1,1,4] each | UINT8 | respective expert root |
| slot0_weight_i .. slot2_weight_i, i=0..15 | [1,1,1] each | FP32 | respective expert root |

Source logical rank and physical Core are separate. MLA hidden and WO projection
use balanced rank mappings. SWA retains token/half/lane geometry. Gate and FFN use
the common balanced expert placement with four logical roots on four Devices.
Each of the five output stages accepts its own [Block placement](../../../README.md).
The 16 attention roots push rows to WO Input in token/half order. The other stages
look up the producer's actual SRAM views before mapping their own Blocks.
Gate and FFN share the full-die Group across their dispatch and expert phases.
Per-expert communication retains its logical rank order.

The basic layer prepares one SRAM binding for MLA, SWA, WO input, WO projection,
HC FFN, Gate and FFN. The native graph joins the independent Query and
updated Window branches at SWA. The public `input_window` and `output_ffn`
functions let other layers run their own attention between these stages.
By default the case observes four complete slots without combine. Explicit
publication uses the existing independent FFN combine interface and requires
real remote expert outputs. No intermediate payload is reconstructed on Host.

Initial operands come from original deterministic seed generators. Set
`DSV41_FIXTURES` to an external input cache. The test runner writes builds,
profiles, captures and evidence only to its externally supplied work directory.

## L1 `with_engram`

The `with_engram` case selects L1. [Engram](../../engram/tensor-shapes.md)
runs K104 on the same 80 dense HC owners as K201. Its 4 Tasks and
80 Blocks are part of the layer's only Run. All four Devices have an
explicit K104 to K201 dependency. Each K104 Block writes the actual HC
residual slot in the enclosing layer batch. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA receives the Engram output and HC FFN reuses the local
residual in the HC frame. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. The original `l0_swa` case has no Engram
input or output.

## Basic L0 acceptance

Each invocation uses one Host submission, one NEXT_LEVEL node, four Chip
dispatches and one final wait. Static inputs, weights and peer tables are
initialized in their final SRAM allocations before submission. The runner
decodes actual grouped arguments with the child manifests and checks the
live allocations, branch dependencies and physical ownership. QA and Query
projection stay independent of KV projection and cache preparation through
K20. Both branches may feed Query delivery at K216. An active Engram stage precedes HC QA in
that same invocation. When requested, K136 follows FFN Down in the layer
graph and produces the residual shards for the next layer.

To compare two complete captures, run the following from the repository root.
Keep the case, input, placement, model and ordered Device list identical.
Each basic run records successful Host calls, transfers and per-Core SRAM
high-water marks in `measurement.json` alongside `evidence.json`,
`expected.npz` and the `capture` tree.
Missing evidence is reported as unverified.

```bash
python -m tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts \
  "$BEFORE" "$AFTER" --output "$WORK/comparison"
```

The runner archives the original numerical checks, actual and expected
arrays, intermediate observations, dispatch counts, physical checks and
dependency evidence. The default, reordered Device and remapped stage
cases require all 110 Golden checks to pass.

The changed-input test first replays the unchanged binding without uploads.
It then prepares BF16(x * 0.875 + 0.0625) at the same input addresses and
reuses the registered callable. The runner checks all 110 arrays against
a fresh Worker exactly. Both executions report their independent Golden
results. Four expert slot results on this perturbation have known pointwise
discrepancies. The test bounds them by their original counts and NRMS,
and requires all other checks to pass.
