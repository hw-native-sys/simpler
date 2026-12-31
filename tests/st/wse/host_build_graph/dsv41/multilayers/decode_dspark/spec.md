# DSpark single-round decode

Use a level-2 Worker on one WSEsim Device with 120 logical owners mapped
into the 144 physical Cores of the L0–L39 profile. Every invocation starts
from fresh synthetic state. This case measures correctness with one EP128
rank. It does not perform Prefill, sample a Draft token, persist a prefix
or run the next decode round.

## Execution

1. Look up eight INT32 IDs T (one old Anchor and seven draft candidates)
   using the Target BF16 embedding table. Supply X[8,4,5120] and
   pre_mix[8,4] to L0. The forty-layer root uses its existing private
   short histories of lengths 8, 1 and 8 for SWA, C2 and C1 respectively.
   These histories do not represent a single continuous request.
2. Compute the four-stream means on WSE at L36, L37 and L38. Concatenate
   their BF16[8,5120] outputs in layer order into F[8,15360]. Copy F,
   X39 and pre_mix39 before releasing the backbone SRAM batch.
3. Apply the HC head and LM head to the L39 boundary. K2 accumulates
   in FP32 and rounds each completed score to BF16. K254 reads these
   120 resident shards, widens the scores to FP32 and selects the
   smallest global ID among equal maxima. Only the eight predicted
   IDs P and validation data leave the batch.
4. The Host compares P[i] with T[i+1] until the first mismatch. For m
   matches, emit P[:m+1]. A terminal request truncates the prefix and
   stops. Otherwise let n equal m+1 and take P[n-1] as the new Anchor.
   P[7] is the bonus token when all seven candidates match.
5. For a live request the Host supplies the new Anchor, n and F[:n] to
   [one Draft graph](../dspark_drafter/spec.md). A terminal
   decision submits zero Draft Runs. The graph projects F and normalizes over
   5120 channels. Input packing zeroes the rejected suffix. Each hidden
   rank receives 30720*n feature bytes plus 30720*(8-n) zero bytes.
   The separate Draft table embeds the new Anchor, six Noise IDs (128799)
   and a masked PAD. The first live query position is 8+n.
6. Within that Run each layer projects C into its own window. The query
   waits for this update and the layer input. Noncausal SWA, HC FFN and
   Top3 MoE write resident X and pre_mix for the next consumer. Project the resulting HC boundary to U[8,129280]. Each of
   seven live BF16 rows must have relative L2 error at most 0.01. A zero
   reference row requires an all-zero output. The PAD row must be zero.

## Target intermediate acceptance

After the Target wait, the Host compares every intermediate used by the
Draft handoff with the independent CPU recurrence while keeping the
exact structural checks:

- L36, L37 and L38 each capture the BF16 four-stream mean of the layer's
  `Combine.x` as `[8,5120]`. They are ordered 36, 37, 38; `F[8,15360]`
  equals their ordered concatenation and each tap matches the device
  `bf16(x.mean(axis=1))`.
- L39 `X[8,4,5120]`, `pre_mix[8,4]`, Target HC head `h[8,5120]` and
  `z[8,5120]` are checked against the CPU recurrence. All tensors must
  have the expected shape, `float32` dtype and finite values. Predicted
  IDs remain an exact equality check.

| Tensor | Global NRMS | Worst row NRMS | Max abs | Measured baseline (NRMS / row / max abs) |
| ------ | ----------: | -------------: | ------: | ---------------------------------------- |
| L36 feature | 0.032 | 0.040 | 0.25 | 0.0268 / 0.0329 / 0.1875 |
| L37 feature | 0.032 | 0.040 | 0.25 | 0.0271 / 0.0333 / 0.1953 |
| L38 feature | 0.032 | 0.040 | 0.25 | 0.0272 / 0.0333 / 0.1953 |
| F | 0.032 | 0.040 | 0.25 | 0.0270 / 0.0331 / 0.1953 |
| L39 X | 0.032 | 0.040 | 0.25 | 0.0277 / 0.0340 / 0.1875 |
| L39 pre_mix | 0.012 | 0.018 | 0.02 | 0.0095 / 0.0139 / 0.0121 |
| HC h | 0.032 | 0.040 | 0.5 | 0.0283 / 0.0343 / 0.4375 |
| HC z | 0.032 | 0.040 | 0.2 | 0.0282 / 0.0340 / 0.1447 |

The limits are calibrated on the fixed `wo_exponent=120` stress fixture
at upstream/main: each cap keeps at least 13% margin over the measured
worst case. The single-operator cann-recipes-infer rules in
`cases/common/golden/tolerances.py` (`HC_BF16`, `HC_COEFFICIENT`,
`RMS_BF16`) target matched inputs; their pointwise 0.4%-0.78% relative
limits are not suitable for forty layers of accumulated drift, where
near-zero reference values dominate relative error. Those rules remain
the tolerance reference for matched-input layer checks. These limits
do not claim checkpoint or real-weight accuracy.

## Fixture and evidence

The CPU reference recomputes the model from the same inputs and supplies
unweighted returns for the absent EP ranks. It forms a sparse synthetic
classifier from eight independent reference vectors before any device
execution. The fixed positive case exercises n=8. Lightweight acceptance tests cover
zero through seven matches and terminal truncation. Independent three-layer
tests cover n=1, 4 and 8 on one registration. All predictions come from the device head.

The original forty-layer regression uses high-gain random weights to
stress each local computation. Its independent recurrence can accumulate
large errors. This case assigns the same synthetic expert scale convention
to both models, including remote expert returns. It subtracts 4 from the
routed FP4 scale exponents and 6 from the shared FP8 scale exponents.
Both Target WO matrices use an MX exponent centered at 120. Draft WO-B
uses 117 or 118 per group. The standalone three-layer test exercises
the stronger 119 and 120 range at n=1 and 4. These are fixture parameters shared by
the CPU and WSE generators. The kernels and score tolerance are unchanged.

| Expected n | Input T | Expected predictions |
| ---------: | ------- | -------------------- |
| 8 | 76, 17, 42, 8, 29, 6, 33, 90 | 17, 42, 8, 29, 6, 33, 90, 129279 |

The Host makes the acceptance decision. All embedding, projection, attention,
local expert computation, head computation and greedy selection run on WSEsim.
The fixture uses synthetic routed FP4 and shared FP8 weights. This case
does not validate checkpoint quality, live inter-Device dispatch or latency.

Use `DSV41_MULTI_WORK` to retain the `decode_dspark_8` folder.
`target.npz` stores the actual and reference arrays for each feature tap,
`F`, L39 `X`, `pre_mix`, `h`, `z` and the device predictions.
`summary.json` records predictions, emitted IDs, `target.passed` with each
tensor's shape, dtype, finite flag, global and per-row NRMS, worst row,
max abs and limits, peak backbone SRAM, Draft submission count, peak
physical Core, application SRAM and per-row score errors with their worst
global vocabulary column. A precision failure names the tap or layer
(`L36.feature`, `F`, `L39.x`, `L39.pre_mix`, `HC.h`, `HC.z`) and every
exceeded metric.

## Run boundaries and ownership

The caller owns the Worker. Each stage submits one graph and completes
its wait, readback and resource cleanup before the next stage uses its
Host copies. The Target graph includes all forty layers and three K230
captures. The Target Head graph includes K254. A continuing request uses
a fourth graph containing the three Draft layers and their head.

| Stage | Input and output boundary | Explicit tensors | Receiver pools | Scalars |
| ----- | ------------------------- | ---------------: | -------------: | ------: |
| Embedding | Eight IDs, Target table to X and pre_mix | 480 | 0 | 24 |
| Target | Embedded boundary to X39, pre_mix39 and F | 2711 | 120 | 0 |
| Target Head | X39 and pre_mix39 to P, h and z | 1001 | 0 | 15 |
| Draft | New Anchor, n and F to C, layer results and scores | 4048 | 0 | 30 |

Read-only weights stay separate from request data and scratch space.
Each stage owns its bindings. The 120 receiver pools belong to the
Target graph. Its peak includes the runtime and must fit 160 MiB per
Core. Draft application storage must fit 158 MiB on each of 120 Cores.
Cross-stage reuse requires confirmed retirement. Earlier results remain
private if preparation, execution, validation or cleanup raises.

The Host compares the first EOS count (inclusive), budget and exclusive
position limit minus eight. The shortest count wins, with ties in that
order. Equality to the available prefix also stops. A stopped round
submits exactly three Runs and never prepares Draft. Failure preparing
Draft after three successful Runs propagates to the caller.

The fixed classifier predicts 129279 as its bonus. Swapping the first
and last classifier prototypes forces a first mismatch with Anchor
129279 and n=1. Both prediction vectors are checked before submission.
The acceptance tests also cover equal budget, a three-way tie and a
position cutoff. The full-round test traces the submitted prefix even
when Target fails. Only completed rounds provide score evidence.
