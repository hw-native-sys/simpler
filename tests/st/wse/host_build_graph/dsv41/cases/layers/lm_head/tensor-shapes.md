# LM head layer

The standalone layer projects a normalized BF16 input[8,5120] onto the
full vocabulary. It uses the [K2 layout](../../lm_head/tensor-shapes.md)
and a single task.

## Target and Draft graphs

A connected invocation takes BF16 X[8,4,5120], FP32 pre_mix[8,4],
BF16 gamma[5120] and BF16 W[129280,5120]. The two graphs have separate
parameters. All tasks run on one Device with four PEs per Block.

| Task | Blocks | Result |
| ---- | -----: | ------ |
| K253 [HC normalization](../../hc_qa/tensor-shapes.md#output-hc-normalization) | 80 | BF16 h and z, one 64-column shard per rank |
| K255 Hidden distribution | 120 | One 81920-byte replica of BF16 z[8,5120] per vocabulary owner |
| K2 Vocabulary projection | 120 | BF16 partial[8,N] for both Target and Draft |
| K254 [Target sampling](../../sampling/tensor-shapes.md) | 120 | Root INT32 predictions[8] and status |

The runtime infers dependencies from 80 z shards, 120 replicas and, for
Target, 120 score shards. K253 computes the four-stream mix and uses Flash
RMSNorm with epsilon 1e-20. Its hidden owners are the first 80 vocabulary
ranks. K255 AllGatherV places the 1024 bytes of each rank r at 1024r on
all 120 Cores. The last 40 ranks contribute zero bytes. Each PE reorders
40 BF16 tiles of shape [4,64] from [80,8,64] to [8,80,64] using a strided
store. The same placement supplies every Block, weight and collective rank.
Tests remap rank 0 to Core 143 and the final vocabulary rank to Core 142.

## Arguments and lifetime

| Root | Tensor count | Directions |
| ---- | -----------: | ---------- |
| Standalone K2 | 480 | 120 sets of IN, INOUT, IN, IN |
| Draft head test | 880 | 360 IN, 400 OUT, 120 INOUT |
| Target | 1001 | 360 IN, 400 OUT, 240 INOUT, one OUT |

Each root takes 15 packed Core words. The standalone K2 binds source,
partial, weight and local directory. For the connected heads the inputs
are 80 shards each of X, pre_mix and gamma plus 120 W shards. The outputs
are 80 shards each of h and z plus 120 logits and 120 replicas. The
private collective budget is 96 KiB per Core. Target also needs 10 KiB
per Core and one 36-byte prediction and status output on rank 0. Before
allocator alignment the widest shard with HC inputs occupies 11,355,392
bytes for Target or 11,345,152 for the Draft head test.

In the three-layer Draft graph K253 reads the last Combine's X and pre_mix
directly. The graph reserves 192 KiB per vocabulary Core for the HC scratch
and K255 replica. The graph's final wait protects these views and the
separate h, z and U outputs. Draft h, z and U have seven active rows and
one zero PAD row. Head diagnostics are read only when requested.

K2 rounds each final FP32 accumulator to BF16. K254 widens those values
to FP32 for reduction. Scores 9 and 9.0009765625 at IDs 1071 and 1072
both round to 9, so the smallest ID 1071 wins. A score of 9.046875
rounds to 9.0625 and wins against 9. Only the 36-byte result is needed
by the Host after a successful wait. A non-finite score rejects all eight
predictions. The placement test also checks all replicas and BF16 partials
after completion.
