# DSv4.1 whole-layer precision at 128K

Run from the repository root with the 144-Core WSE simulation profile and one
Device. The tests create separate native archives for each context and input mode. Use a fresh output directory for each sweep.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p build
export DSV41_LAYER_WORK="$(mktemp -d "$PWD/build/dsv41-context.XXXXXXXX")"
suite=tests/st/wse/host_build_graph/dsv41/cases/layers/test_context_128k.py
for test in test_standalone test_strict_chain; do
    python -m pytest "$suite::$test" -v --platform wsesim --device 0 \
        --manual include --enable-chip-swimlane 1 --max-parallel 1 --pto-session-timeout 14400 --require-pto-isa || break
done
```

To isolate one case, select a node such as
`test_standalone[l3_c2_reuse-128k]` or `test_strict_chain[c1-128k]`.

## Inputs and handoffs

The eight consecutive queries start at position 131,064 and see
131,065 through 131,072 positions. The private window keeps 128
visible records per query in a 256-slot ring. L0 reads just this window.

| Layers | Compressed rows | Pages of 128 rows | Visible compressed rows |
| ------ | --------------- | ----------------- | ----------------------- |
| L2, L3 | 65,536 | 512 | 65,532–65,536 |
| L20, L24, L25 | 131,072 | 1,024 | 131,065–131,072 |

L2 and L20 score the visible keys independently on CPU. Both prefer
lower positions at the cutoff. L2 emits the cutoff ties last, while
L20 and L24 publish all selected positions in ascending order. L20
also ranks eight-position blocks by maximum score, retaining a partial
last block. At 128K each query publishes 2,048 candidate blocks and
512 positions.

The standalone fixtures and strict CPU references use the same
[predecessor calculation](context_selection.py). Starting
from the seeded front operands and logical history, it computes the
compressed cache updates, index keys and scores needed by the next layer.
L2 uses its own window and layer ID with an explicit updated cache and
Top-512 positions. L3 takes CPU L2 selections. L24 takes CPU L20 candidate blocks, split and
combined K, scales and page tables. L25 takes the CPU L20 pool and CPU
L24 Top-512 after reindexing with L24's own Q and head weights.
Standalone cases require no preceding device runs. In both modes the
CPU recomputes its inputs independently of the deployed buffers.

The strict runs use a new Worker for each layer. L3 consumes L2's
compressed cache, page table and selected positions. L24 consumes
L20's cache, tables, index data and candidates. L25 consumes L20's
cache and L24's selections. The tests reconcile every recorded read
with its producer manifest, execution digest, logical owner, address,
file path, byte count and SHA-256. A standalone archive cannot supply
a strict predecessor. The negative regression corrupts local copies of
the cache and selected positions or candidates and combined K. It checks
that the cache digest fails and every downstream CPU output retains
its original dtype, shape and bytes. Archived files stay intact.

## Precision diagnosis

To isolate attention, replay each CPU layer's Q, sink, window, compressed
cache, page table and selections through the standalone WSEsim kernel.
Compare its 262,144 BF16 elements with the existing CPU attention reference,
then apply the same inverse rotation and MXFP8 quantization to both outputs.
The following counts use the fixed 128K inputs, including CPU predecessor
selections. Each pair shows mismatches before and after the kernel change.

| Layer | BF16 attention output | MXFP8 WO input |
| ----- | --------------------- | -------------- |
| L0 | 7 → 0 | 1 → 0 |
| L2 | 10 → 0 | 1 → 0 |
| L3 | 10 → 0 | 1 → 0 |
| L20 | 13 → 0 | 1 → 0 |
| L24 | 47 → 0 | 3 → 0 |
| L25 | 57 → 0 | 4 → 0 |

The [attention kernel](../sparse_attn/tensor-shapes.md) rounds each
compressed K16 dot product once to FP32 and merges the running softmax
numerator and denominator in rank order. The window-only L0 case also
exercises the softmax reduction. A one-code change at WO can propagate
through routing and expert quantization. The CPU attention algorithm,
layer-specific mHC and FFN rounding choices, and comparison tolerances
remain unchanged. This replay measures WSEsim against the CPU reference.
A direct CANN comparison requires a separate device run.

## Evidence

Each successful layer writes `verification.json` beside the original
`evidence.json` under `{standalone,strict}/{short,128k}/<layer>/`.
The verifier matches the requested case, layer, mode, context, capture
level and complete set of output checks to the runner evidence. Each
exported layer must match its native run ID, topology, owners, comparisons
and provenance. Strict consumers also validate the actual files in
`layers/<producer>/run/`. L0 checks attention sources and Gate/FFN device
placement. L2, L20 and L24 check the indexer. L2 and L20 also check full
retrieval, and L20 checks its candidate pool. Each C1 layer verifies all
80 FA fetch endpoints.

With `--enable-chip-swimlane 1`, every stage must have records for its single
Device dispatch. The test matches the beginning and end of every scheduled block
on all four PEs. `execution.json` records the span from the first
kernel begin to the last kernel end on the WSE host monotonic clock,
including inter-stage gaps, with dispatch and PE kernel counts.
The span depends on host load and is null when capture is disabled.
A run without PE capture reports `protocol_status=NOT_RUN` and
`status=INCOMPLETE`. Missing requested records fail verification.
The optional `--enable-sync-trace` check covers task ordering at L2,
L20, L24 and L25. Its separate `protocol_checks.task_sync` field records
`PASS` only after the check ran, `NOT_RUN` when disabled and
`NOT_APPLICABLE` on L0 and L3.

`memory-summary.json` counts the verified predecessor file bytes by
producer and tensor. Use native Memory Trace for device memory traffic.
Chip swimlanes do not measure whole-layer traffic, matrix tile counts
or the earlier SoC simulator's functional step count.
