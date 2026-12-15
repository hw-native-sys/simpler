# Routed and shared expert FFN

Run all six standalone scenarios with the 120-Core profile described in the
[model tensor contract](../common/tensor-shapes.md).

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/ffn \
  --platform wsesim --runtime host_build_graph --device 0-3 --require-pto-isa
```

The [tensor contract](tensor-shapes.md) covers the four expert slots,
the ordered H gathers and the four synchronization points. The standalone
cases check H codes and E8M0 scales with the Recipes MXFP8 SwiGLU rules.
Final BF16 outputs use the PyPTO-Lib expert comparison
`ratio_reldiff(diff_thd=2e-3, pct_thd=0.01)`. Padding and stage counters
are exact. Cases include empty experts, tail rows, reversed owners and
the shared-weight layout.

## Gate and Up projection

| Caller | Projection entry file | Round to BF16 before SwiGLU | Gate Recipes dispatch |
| ------ | --------------------- | --------------------------- | --------------------- |
| Standalone FFN | `standard.cpp` | Yes | No Gate stage |
| L0, L2, L3 and their Engram variants | `standard.cpp` | No | No |
| Standalone L20 and L24 | `compensated.cpp` | Yes | No |
| Standalone L25 | `standard.cpp` | Yes | Yes |
| Resident L20, L24 and L25 | `compensated.cpp` | Yes | No |

Both entry files instantiate the same implementation in `kernel.cpp`.
Gate and Up each process 40 K128 panels. The standard BF16 path uses
`TMATMUL_MX_ACC` after the first panel. The FP32 path rounds each
panel before adding the previous sum. This preserves the panel boundary
for FP32 SwiGLU because LINX CPU seeds its accumulating instruction
with the previous sum before the first multiply. The compensated projection
computes each panel separately and uses TwoSum to preserve an FP32
residual. At a BF16 midpoint, the residual determines the rounding
direction. An exact tie retains nearest-even rounding.
`DSV41_FFN_RECIPES_BF16` controls the BF16 conversion for both projections.

Down computes 18 K128 panels, adding each panel's FP32 result to the
preceding accumulator before converting the final sum to BF16.
Each Down Core retains its full shard and packs the eight local tokens in
order. Entry 136 combines those compact shards on the 80 hidden owners.

## Optional Recipes replay

Run the replay from the pinned Recipes checkout with its A5 packages
installed. The WSE tests use independent CPU references.

```bash
PYTHONPATH="$SIMPLER_REPO:$PWD" python -m tests.st.wse.host_build_graph.dsv41.cases.ffn.recipes \
  fixed_batch --out "$RECIPES_OUT" --compat-unused-indexer-imports
```
