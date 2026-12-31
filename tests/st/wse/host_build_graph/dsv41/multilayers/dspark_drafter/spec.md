# Three Draft layers

The Host supplies the last emitted Target ID, n and the first n rows of
BF16 F[8,15360]. Rejected rows are zeroed before transfer. The query block
contains that Anchor, six Noise IDs (128799) and a masked PAD. All three
layers share a read-only logical layout. The first query is at 8+n and
each of the seven live queries sees 8+n+7 keys.

## One L2 Run

The first request establishes the layout and registers one Chip entry.
Later calls on the same Worker can change the Anchor, n, features, slot
contents, weights and EP returns without rebuilding the entry. All use
M=8. The layout includes physical placement, sizes, offsets, permissions
and the fixed child arguments. A different layout requires a new deployment.

The entry takes 30 scalar words. Fifteen encode physical placement in rank
order. One supplies n to K236 and all three History paths, eight hold the
query IDs and six carry the local expert and incoming row count per layer.
Query always uses seven rows. Each request refreshes the RoPE rows, both
slot lists and the visible keys for its n.

The Entry binds 4048 fixed Tensor arguments with no graph pool. Logit
shards come first in ascending physical core order. Other shards use the
operator's logical order. The first 440 fields are scores and workspaces.
The three layers share the next columns by slicing their own rows.

| Access | Views | Contents |
| ------ | ----: | -------- |
| OUT | 1608 | Scores, complete intermediate outputs and activation records |
| INOUT | 1792 | Workspaces, partial writes, private windows and gather masks |
| IN | 648 | F, EP requests and returns, slots, rotations, attention requests and 120 model records |

Each model record contains three layer rows followed by the projection,
embedding and head weights that reside on that core. Only the consumed
views enter a task. Model bytes total 3409102336. For the default empty
allocation the fixed layout reserves 3857186816 bytes, at most 38562432
on one core. Byte rows begin at 128-byte boundaries. Strided output
views exclude alignment gaps. Native BF16, FP32 and U32 tensors have a
leading layer axis and no padding between rows.
Allocation high-water marks
include weights, initial state, activation storage and workspaces.
The decode profile reserves 2 MiB of 160 MiB per Core for the runtime.

| Producer | Resident result | Consumer and lifetime |
| -------- | --------------- | --------------------- |
| K236 | BF16 C[8,5120] | All three K231 history paths, then the post-wait precision check |
| K233 | BF16 X[8,4,5120], FP32 pre_mix[8,4] | First K201 |
| K231, K18, K20, K221 | Each layer's private UINT8 window[256,544] | Query updates seven separate slots, then K134 reads the visible records |
| K234 | BF16 post_z[8,4,5120], xffn[8,5120], FP32 coefficients[8,24] | K238 reads xffn and K136 reads residual and coefficients |
| K238 | Top3 choices, weights, dispatch and packed rows | K244, K136 and post-wait expert set checks |
| K244 | Local and shared Down columns | K136 after all columns are visible |
| K136 | X and pre_mix | Next K201 or final K253 |
| K253, K255, K2 | BF16 U[8,129280] | Host after the only wait |

All allocations remain live through the final wait and validation.
The Host checks every layer's Gate selection against the preloaded
unweighted remote returns. A failure rejects the whole result. The
standalone case also reads the three windows, layer outputs and Draft
head h and z. The attention test and `test_three_layers` request the SWA intermediates.

## Accuracy and isolation

Flash RMSNorm uses 1e-20, mHC uses 1e-6. The CPU recurrence independently
computes each layer. Each of the seven live score rows must have relative
L2 error at most 0.01. PAD is exactly zero. There is no Markov update or
Draft sampling. Tests check the dependency paths and actual PE completion
for each observed graph. The standalone test runs n=1 and 4 with WO-B
exponents 119/120 and n=8 with the decode range 117/118. It rejects n=0,
n=9 and a short output shard before dispatch. At n=4 an additional
invocation flips just the middle Wkv sign. Its four accepted records,
second residual and scores must change. The first residual and the other two histories must stay identical.
The next invocation restores that weight and checks exact recovery of
the windows and scores. Each invocation releases its local allocations
after the last read. Only the registered program survives across calls.

## Independent high-gain diagnostic

To isolate the effect of WO-B, keep n=8, Anchor 29 and seed 41095 fixed.
Construct F by rounding the [8,15360] standard normal sample from NumPy's
default RNG with seed 979 to BF16. Run `inputs.fixture(29, f, 8, seed=41095,
wo_exponent=118)`, then repeat with `wo_exponent=120`. Compare each run to
its own CPU recurrence. The Draft deployment selects the compensated WO
variant: WO-A and the 64-rank WO-B reduction both use TwoSum to preserve
low bits that plain FP32 accumulation would drop. This improves agreement
with the FP64 reference at downstream MX32 boundaries but does not
guarantee agreement. `test_three_layers` runs the `n=8` 118 control and
the 120 high-gain case in one deployment; the measured worst score-row
relative L2 is below 0.07%, with PAD zero.

For a local check, record the seven valid SWA outputs, WO outputs and
residuals after the final wait. Feed the captured SWA results through
the CPU inverse rotation, MX quantization and WO projections. Separately
evaluate HC post with the device WO and incoming residual. These local
checks distinguish projection and residual errors from differences
already present in their inputs.
