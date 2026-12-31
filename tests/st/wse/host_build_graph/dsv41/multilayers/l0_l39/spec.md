# DSv4.1 L0 through L39

One batch of eight tokens traverses the backbone on one WSEsim Worker.
The scope starts with the embedding-shaped residual and ends at L39's
combined residual. It excludes the embedding lookup, LM head and sampling.
The Host submits one root containing all forty layers to one Device. Each Engram or HC stage reads the previous Combine
views directly. The runtime tracks those reads and the independent K230 taps. The Host waits once at the end.
The Host uses `deploy(worker, samples, device_ids=..., build_dir=...)` as a context
manager. The caller owns the initialized Worker and supplies one sample and
one set of remote expert returns for each layer. The Entry binds one
compressed-pool GM home per Full producer, followed by the participating
SRAM columns in `program._specs` order. The runtime appends a 43,392-byte
receiver pool per active Core. All four signatures have zero scalars.

| Graph | Layers | GM homes | External tensors | Including pools |
| ----- | ------ | -------: | ---------------: | --------------: |
| Backbone | 0–39 | 4 | 1289 | 1409 |
| Target | 0–39 | 4 | 1369 | 1489 |
| Capture probe | 0, 2, 20, 36, 37, 38, 39 | 2 | 1255 | 1375 |
| Generation probe | 0, 2, 20, 24, 36, 37 | 2 | 1514 | 1634 |

The Host supplies weights, request data, initial cache state, per-Core
budgets and observable outputs. Gate receives one 8-row shared request on
Core 90. Engram receives the token mask, windows, multipliers, bucket
sizes and resident table IDs. C++ fills each local dispatch frame and
derives the lookup offsets and count. The last 80 inputs carry the eight
U32 Window slots as 32 bytes so K221 can use the same byte-typed argument
for a private gather mask on the other 40 Cores.

The 1289 backbone arguments comprise 828 inputs, 108 cache-state
tensors including four GM homes, 129 workspace budgets and 224
OUT tensors including the eight C2 roots.
The Host provides one FP32[8,32,2] query rotation row per Indexer
layer on Core 0. Indexer expands the pairs locally for QB or Post.
K uses the compressor's separate rotation rows and a 4 KiB FP32
workspace on Core 0 per Full layer. SWA position shards and both
copies of each visible window stay on their reader Cores.

The full graph exposes eight C2 roots and eight C1 roots for numerical
comparison, plus Gate selections, Combine outputs and packed shared
expert rows. The six-layer probe instead observes the root and first
compressed lane for each token at L24 and L36, and 64 L37 fetched
records. The capture probe requires no selection output. Backbone
attention uses the actual visible positions and page tables. C++
derives the eight metadata words, mask and dynamic lengths.

The Host supplies a zeroed INOUT workspace and separate IN weights per Core.
Each C++ composition assigns disjoint targets before submitting its children.
The following fields stay live in their layer's workspace through their last
reader. None consumes an application slot or a graph pool allocation.

| Field | Writer | Reader | Target owner |
| ----- | ------ | ------ | ------------ |
| HC frame and Norm | K201, with K104 writing the input prefix when active | K229 and other front-end readers | HC QA within MLA. The test reads Norm from actual K229 inputs at L0–19 |
| Index weights and Post query | K131 and Index Post | K138 | Indexer owns the reduction. The layer grants Post destinations and aliases local weight rows |
| Scan candidates and FA replicas | K138 | Later rescans and K134 | MultiLayer grants distinct generations before binding each producer |
| Attention result | K134 or its registered variant | K26 | Layer grants 16 head targets on the source Cores |
| Routed packed Down rows | Expert stage | K136 | FFN reserves three rows per routed owner |
| `QKV.query` | K17 or K137 | K216 via its gather table | MLA on each Query site |
| `QKV.kv` | K18 projection and reduction | K20 reads the first 32 ranks' sums | MLA on each KV site |
| `Window.shard` | K20 | K221 via its gather table | MLA on each shard writer |
| `HCFFN.xffn` | K234 | Gate | FFN on each HC site |
| `HCFFN.post_z`, `HCFFN.ffn_coeff` | K234 | K136 | FFN on each HC site |
| `Combine.landing` | K136 shared expert transfer | K136 local reduction | FFN on each Combine receiver |

Standalone [MLA](../../operators/mla_prolog/spec.md) exposes the projected
Query, KV intermediates and Window shards for readback. The resident graph
uses the same projection and cache kernels. Their indirect readers require
physical source addresses during graph construction.

The optional DSpark entry takes externally embedded X[8,4,5120] and
pre_mix[8,4]. After each Combine at L36, L37 and L38, K230 reads the
producer's 80 BF16 shards in logical column order. Each Core keeps
a separate BF16[8,64] output, totaling 3 KiB extra on each participating
Core. The next layer still consumes the original four streams. The
graph adds 80 output columns of three rows each. Only after completion
can the caller copy these features and the L39 residual and mixing weights
out of the batch. The standalone backbone omits all three taps.

The Backbone builds its own program from the selected layer families.
Each operator records its compiled variant before graph-local ID assignment.
The builder checks the actual CoreCallable at each selected slot, including
variants with identical signatures. Generated assertions match the C++
selectors to those slots.

| Operator | SWA | C2 Full | C2 Reuse | C1 |
| -------- | --- | ------- | -------- | -- |
| QA Norm | 246 | 246 | 246 | 246 |
| WO Projection | 101 | 247 | 247 | 247 (Full), 101 (Reindex and Reuse) |
| Gate | 252 | 238 | 238 | 252 |
| FFN | 248 | 248 | 248 | 245 |
| Index Q | — | 249 | — | 130 (Full and Reindex) |
| Index K | — | 250 | — | 132 (Full) |
| Sparse Attention | 134 | 134 | 251 | 134 |

| Layers | Program | Resident source |
| ------ | ------- | --------------- |
| 0, 1 | SWA | Private sliding window |
| 2, 8, 14 | C2 Full | Publish a new compressed pool and 80 FA replicas from eight selection roots |
| 3–7, 9–13, 15–19 | C2 Reuse | Read the preceding C2 Full pool and its local FA replicas |
| 20 | C1 Full | Publish the pool, index cache, candidate replicas and first selection |
| 24, 28, 32, 36 | C1 Reindex | Rescore the original L20 candidates against the L20 index and publish a new selection |
| 21–23, 25–27, 29–31, 33–35, 37–39 | C1 Reuse | Keep the L20 pool and read the most recent Full or Reindex selection |

L1 and L14 include Engram. The short history uses eight initial positions
for SWA and C1 and one for C2. Every visible compressed ID fits in 512 slots.
The private KV page map of each reader is deliberately reversed. Both
the native reader and the CPU reference must use the producer's mapping
with its pool, including when a rescan replaces the selection.

## Boundaries and lifetime

| Field | Layout | Lifetime |
| ----- | ------ | -------- |
| `x` | BF16 [8,4,5120] as 80 [32,64] shards | Combine to the next HC input, through Engram where active |
| `pre_mix` | FP32 [8,4], 80 identical replicas | Combine to the next HC input |
| Window | U8 [256,544] per receiver | Private per layer |
| C2 roots | Eight I32 [513] headers | K138 broadcast sources and numeric readback |
| C2 FA replicas | I32 [513] on 80 Cores | Local K134 readers in Full and five following layers |
| C1 candidates | I32 [2049] on 120 Cores | Original L20 records through the last rescan |
| C1 selection | I32 [513] on 80 Cores | Three reuse layers per generation |
| Remote expert returns | BF16 [8,3,5120] | Precomputed on CPU for each layer |

This EP128 fixture exercises one rank with three local routed experts and
one shared expert. The CPU supplies the three remote returns for the fixed
six-expert route. The grouped layer computes the local experts and residual
combine. The case does not simulate inter-rank dispatch and combine traffic.

For every L24 invocation in the complete graph, L23 supplies the activation.
L20 supplies the cache, split index and original candidate records. K136
on group 3 delivers the activation after the packed rows arrive. The routed
sender, the expert owner Core that holds the packed rows, transmits three
1024-byte records in slot order to the K136 receiver Core with one
notification threshold of 3072 bytes. For each of L36–38,
the corresponding K230 and next front end are independent readers of that
layer's K136. The Host assembles F in increasing layer and shard order.

The public count, ID, position, length, page and mask types describe the
encoded values. K134 and K138 share slots across roles with different
operands. Their byte columns preserve the four-byte alignment and little-endian
I32 headers and positions, U32 pages and lengths, and FP32 masks.
Only the split pages and the C1 main page on Core 6 are borrowed directly
from those cache columns in byte form. Combined pages remain U32.
C2 starts without prior index rows. The layer reserves fresh split and
combined pages for K and Scan. L20 supplies real history for all three
columns. K receives eight typed 17 KiB BF16 workspace grants because its
compressor and projection require BF16 slices. C++ shapes each projection
tile and zeroes its padding. The C2 reduction and K broadcast records
stay in the cache workspace. C++ initializes fresh headers with -1.
K138 writes the count and live IDs through slot 6 on each C2 root and
publishes them to the ten slot 7 replicas. No prior root value is read.
Other blocks retain their role-specific slot 6 operands.
Readers use the count followed by that many IDs. The managed query receiver contains 32768 bytes of BF16 data.

### Placement and lifetime

The single-Device 120-Core profile (`dsv41_l0_l39.json`) provides 160 MiB per Core. The runtime reserves
2 MiB for task and tensor descriptors, leaving 158 MiB for application data.
Weights, private windows, inputs and scratch frames share one SRAM binding.
The same allocator reserves the cache records, candidates and selection
headers on their owning Cores. The planner checks every
Core before initialization. GM pools are outside this budget.

Each participating Core owns a read-only model column and a separate
writable workspace. The latter starts with one 33 KiB Combine budget
per layer on the 80 receiver Cores, including the shared landing buffer.
Its unsigned notification offsets must fit 32 bits and stay inside the SRAM window.
Remaining workspace and model segments start at 128-byte
boundaries. No layer reuses a sibling's scratch or notification area.

The test reconstructs the live reservations and pool intervals from
`wse_sram.json` and matches the 7360 intermediate values against actual
calendar views and dependencies. It checks the runtime reserve separately.
It matches K234 outputs with the Gate and K136 inputs and checks that
successive layers keep disjoint HC results and Combine buffers. The test
reads the landing addresses from the K136 block arguments and compares
their bytes with the corresponding halves of the packed shared expert
rows. The [FFN budget](../../operators/ffn/spec.md) includes both private
results and scratch on each Gate and expert Core.
WO/HC partitions its own workspace for packed inputs, projection scratch,
reduction scratch and attention. These values stay inside the graph.
WO uses local Cores 10 through 29 on each reticle. Ten projection shards
stay on Cores 20 through 29. The other six rotate over Cores 10 through 19.
All 40 output boundaries stay readable until the deployment context closes.

## Run and interpret

The main test checks the full schedule before deployment. The reference
uses each layer's real ID for data lookup and selects the rescan formula
by layer family. Attention HC, KV and FFN HC use the Flash RMSNorm
epsilon of `1e-20` in all 40 layers. C1 Reuse layers share the L25
reference with their own inputs. SWA and C1 use the Flash QA Norm kernel.
All layers use the Recipes Gate dispatch rule. Local routed rows and
cross-rank prequantized rows use upward-rounded MX scales, while the shared
slot uses OCP.

A separate selection test runs L0, L2, L20, L24, L36 and L37 in one graph.
The C1 compressed history starts at 640 so that more than 512 rows compete
for each selection. The test requires the L24 and L36 selections to fetch
different records for every token. It resolves L36 IDs through the L20 page
table and compares all 512 records from both halves of L37 against the
actual L20 GM pool. The short-history graph still runs all forty layers.

Run from the checkout root with the project environment active. Leave
`DSV41_PROFILE` unset or provide the matching 160 MiB profile.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l0_l39 \
  --platform wsesim --manual include --runtime host_build_graph --device 0 \
  --max-parallel 1 --require-pto-isa --pto-session-timeout 3900
```

The case writes its summary and layer report under the test workspace or `$DSV41_MULTI_WORK/l0_l39/`.

- `summary.json` records the observed Worker submission and live storage. In Device-major order, `cores` lists the bytes
  occupied by live reservations on each Core, including allocator padding
  and the runtime reserve. `peak_bytes` and `min_free_bytes` are the maximum
  occupied and minimum total free bytes. Free bytes may be fragmented.
  `sram_bound` also charges gaps below the highest allocation on each Core. Elapsed time covers input generation through the wait.
- `layers.jsonl` includes a checksum of x, all pre-mix replicas and route
  IDs at each layer. It reports both local and cumulative errors.

Before launch a CPU recurrence generates remote expert returns and an
independent reference. After the wait a second CPU pass uses the actual
device boundaries and the same precomputed external returns. The test
checks 39 physical handoffs, 80 pre-mix replicas, finite outputs, route
IDs and release of local allocations. It checks selection counts and IDs
at all eight producers and verifies the actual cache and selection sources
at all 30 reuse layers. The `ids` field is null for layers without a Scan.

C2 Full and Reuse use the same Recipes reference as the standalone
layers. Full produces the cache and selection. Reuse consumes both and
evaluates the local experts with BF16 projection. Both use compensated
WQ-B and WO-A on the device.

For SWA and C2, the post-run CPU pass also checks the HC Norm boundary
before quantization. Each of the 80 owners sums two groups of 32 squares
in FP32, then the owners contribute in rank order. The CPU computes the
inverse RMS once per token and rounds the scaled values to BF16. All 80
resident shards must match this independent calculation exactly. Only the
computed CPU values feed the reference projections. The FFN, C1 reference,
pre-launch recurrence and remote returns keep their original arithmetic.

When the two reduction orders produce different BF16 values, the test
also records `unsharded_x_nrms` and `unsharded_pre_nrms` using the original
CPU reduction on the same layer inputs.

- Each of the 80 residual owners must have NRMS at most 0.008 against
  the CPU reference on matching inputs. `max_owner_nrms` records the
  largest error and `worst_owner` its zero-based owner index. `x_nrms`
  reports the whole residual for diagnosis.
- `pre_nrms` must be at most 0.008 on matching inputs. Pre-mix also
  uses absolute tolerance 0.002 and relative tolerance 0.012.
- `chain_nrms` compares the Device with the fully recursive CPU reference.
  It must be finite. No end-to-end acceptance threshold has been established
  for this synthetic EP128 recurrence. The local limit of 0.008 applies
  only to matching inputs. For a synchronization change, require identical
  `output_sha256` values at all 40 boundaries on the same fixture and profile.
  This comparison tests numerical regressions independently of cumulative
  drift from the CPU reference.
