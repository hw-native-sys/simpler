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
   [one Draft graph](../dspark_drafter/tensor-shapes.md). A terminal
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

## Fixture and evidence

The CPU reference recomputes the model from the same inputs and supplies
unweighted returns for the absent EP ranks. It forms a sparse synthetic
classifier from eight independent reference vectors before any device
execution. Full decode exercises n=8. Lightweight acceptance tests cover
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

| Expected n | Input T | Confirmed output |
| ---------: | ------- | ---------------- |
| 8 | 76, 17, 42, 8, 29, 6, 33, 90 | 17, 42, 8, 29, 6, 33, 90, 129279 |

The Host makes the acceptance decision. All embedding, projection, attention,
local expert computation, head computation and greedy selection run on WSEsim.
The fixture uses synthetic routed FP4 and shared FP8 weights. This case
does not validate checkpoint quality, live inter-Device dispatch or latency.

Use `DSV41_MULTI_WORK` to retain the `decode_dspark_8` folder.
`target.npz` stores both feature matrices and the device predictions.
`summary.json` records predictions, emitted IDs, Target drift, peak backbone
SRAM, Draft submission count, peak physical Core, application SRAM and per-row score errors with their worst global vocabulary column.
