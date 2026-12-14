# Source contract: local acceptance of FFN with public member groups

Build and run with the standard tools, without depending on DSV41_FIXTURES:

```bash
export WSE_SIM_ROOT=/path/to/pto-wse-sim
export SDK="$WSE_SIM_ROOT/deps/toolchain-api-candidate/toolchain"
export SOC_LINX_TILEOP_TOOLCHAIN="$SDK"
python tools/soc_sim.py runtime --cores 120 --capacity 134217728 --toolchain "$SDK" --out build/runtime120
python examples/build/build.py dsv41/operators/ffn --runtime-manifest build/runtime120/manifest.json --toolchain "$SDK" --out build/ffn
python tools/soc_sim.py run build/ffn/scenario.json --all-cases --host-threads 32 --timeout 3600 --out outputs/ffn
```

Six named scenarios share the same ELF. H codes and E8M0 scales follow the Recipes MXFP8 SwiGLU comparison rules. Final BF16 outputs use the PyPTO-Lib expert operator's `ratio_reldiff(diff_thd=2e-3, pct_thd=0.01)`. Padding and four stage barriers are compared exactly. Coverage includes empty experts, tail rows, reversed owners and the native shared-weight layout.
Gate/Up, activation and quantization execute consecutively in Local Cube Tiles, and Down directly writes BF16 shards; only cross-Core communication retains necessary SRAM buffers. See tensor-shapes.md for tensors and PE partitioning.

The current source WSE Gate/Up projection passes FP32 accumulation results directly to activation. Recipes Golden first rounds to BF16 at this boundary. Historical FP32 Golden results appear below. This Recipes replay reuses the same `shards` and runs from the pinned Recipes checkout.

```bash
PYTHONPATH="$WSE_REPO:$PWD" python -m examples.dsv41.operators.ffn.recipes fixed_batch --out "$RECIPES_OUT" --compat-unused-indexer-imports
```

All six named scenarios of the direct FP32 version PASS, with a total of 13,498,880 compared items; 32 Host regression tests PASS. The report is platform outputs/ffn-fp32-direct/validation-summary.json. This conclusion covers local FFN acceptance.

A historical version restores public groups of 24/24/24/36 Cores; the shared expert has 64 columns per Core and spans reticles. The four experts independently use barriers of 96/96/96/144 PEs, while Cores without a role use their local four-PE barrier. observe_sync still checks epoch=4. Acceptance records for the earlier 24-Core shared expert are historical results only; this source run repeats acceptance using the same numerical reference.

All six scenarios of the 24/24/24/36 version PASS, with a total of 13,498,880 items; 48 Host regression tests pass. The 284 output copies per scenario are byte for byte identical to the preceding version; the report is platform outputs/ffn-public-groups/validation-summary.json. Complete-layer fixed-sample acceptance is outside this local conclusion.

Current source Down partitioning has 80 Cores jointly computing three routed experts and 40 Cores computing the shared expert, with four PEs per Core. Up retains the public groups of 24/24/24/36 Cores; stage barriers cover 480 PEs, with compile contract routed80-shared40-fp32-v5. See tensor-shapes.md for detailed data layouts; the numerical acceptance records above belong to their respective historical versions.
