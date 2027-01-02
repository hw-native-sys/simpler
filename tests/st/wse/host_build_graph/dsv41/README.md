# DSv4.1 Block placement on WSE

## Module contracts

Each module describes its inputs, physical distribution and results in
`spec.md`. Its Host entry lives in `program.py`. A composed graph binds
the same business operations as the individual entries. The parent owns
the connections, storage lifetime and final wait.

- Operators include [c1_compressor](operators/c1_compressor/spec.md), [c2_compressor](operators/c2_compressor/spec.md), [dspark_projection](operators/dspark_projection/spec.md), [dspark_target_hidden](operators/dspark_target_hidden/spec.md), [embedding](operators/embedding/spec.md), [engram](operators/engram/spec.md), [ffn](operators/ffn/spec.md), [gate](operators/gate/spec.md), [hc_ffn](operators/hc_ffn/spec.md), [hc_qa](operators/hc_qa/spec.md), [indexer_head_weights](operators/indexer_head_weights/spec.md), [indexer_k](operators/indexer_k/spec.md), [indexer_q](operators/indexer_q/spec.md), [indexer_qw](operators/indexer_qw/spec.md), [lm_head](operators/lm_head/spec.md), [mla_prolog](operators/mla_prolog/spec.md), [qa_norm](operators/qa_norm/spec.md), [retrieval](operators/retrieval/spec.md), [sampling](operators/sampling/spec.md), [sparse_attn](operators/sparse_attn/spec.md), [window_cache](operators/window_cache/spec.md), [window_qkv](operators/window_qkv/spec.md), [wo_input](operators/wo_input/spec.md), [wo_projection](operators/wo_projection/spec.md).
- Layers include [dspark_swa](layers/dspark_swa/spec.md), [l0_swa](layers/l0_swa/spec.md), [l20_c1_full](layers/l20_c1_full/spec.md), [l24_c1_reindex](layers/l24_c1_reindex/spec.md), [l25_c1_reuse](layers/l25_c1_reuse/spec.md), [l2_c2_full](layers/l2_c2_full/spec.md), [l3_c2_reuse](layers/l3_c2_reuse/spec.md), [lm_head](layers/lm_head/spec.md).
- Multi-layer programs include [decode_dspark](multilayers/decode_dspark/spec.md), [dspark_drafter](multilayers/dspark_drafter/spec.md), [l0_l39](multilayers/l0_l39/spec.md), [l20_l24_l25](multilayers/l20_l24_l25/spec.md), [l2_l3](multilayers/l2_l3/spec.md).

Use the logical owner order when assembling results. Each of the four
regions has 30 application Cores and four PEs per Core. A BF16 element
occupies two bytes. MX-FP8 uses E4M3 data and E8M0 scale bytes. A byte
view preserves the underlying encoding. Read a selection as a little-endian
signed 32-bit count followed by that many signed IDs. Capacity and padding
are separate from the valid prefix. A compressed home-GM row occupies
320 bytes. Check its page generation and index quantization before reuse.

## Single-Device invocations

Use a level-2 Worker with the standard 120-Core wsesim runtime. The resident
backbone layers submit a single Chip callable through their
`orchestration.cpp` entry points. A resident layer shares
one SRAM preparation batch across its producers and consumers. Use
`batch.wait(run)` at the existing completion point before reusing or closing
that batch.

The default logical-to-physical mapping is `30 * (owner // 30) + owner % 30`.
For an explicit placement, provide 120 distinct physical Core IDs in logical
owner order. A layer's `stage_placements` uses that same flat format on L2.
The original order of logical rows, reductions and cache records stays the same.
The Host supplies separate read-only model data, request fields and
per-Core workspaces. Entry arguments include the graph pools when the
runtime allocates intermediate results. Check a slice against its real
extent, direction, Core and element size before passing it to a child.

Run the single-Device cases from the repository root. The file-backed tests
generate the required predecessor archives in their own temporary
directories. Each consumer checks producer identity, placement, page order
and data against the archived manifest. Run the six standalone layers with short and 128K inputs. The
file-backed chains have separate cases in `cases/extra_tests/strict_chain`.

```bash
cases=tests/st/wse/host_build_graph/dsv41
flags=(--platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include)
python -m pytest "$cases" --ignore="$cases/cases/multilayers" "${flags[@]}"
```

## Graph-managed MLA inputs

The single-Device backbone uses one graph Tensor per layer, receiving
Core and delivery. The Core owns the following logical inputs.

| Delivery | Receivers per layer | Bytes per receiver | Readers |
| -------- | ------------------- | ------------------ | ------- |
| K229 Hidden | 40 | 2,048 | KV projection |
| K226 QR | 64 | 10,560 | Q projection and the Indexer on layers that compute selections |
| K216 Query | 80 | 32,768 | Window or paged Attention |

The C++ orchestration creates a logical Tensor with `rt_wse_tensor` on
each receiving Core and passes it directly to the consuming operators.
KV projection reads Hidden. Q projection and the Indexer share the same
QR Tensor, with the Indexer reading slices for 10,240 code bytes and
320 scale bytes. Attention selects the Query Tensor by producer rank.
The Host supplies placement and fixed operands. Simpler assigns the
graph-managed storage and tracks each Tensor through its last reader.

The L0 through L39 submission reserves 43,392 bytes on each of its 120
Cores for the graph allocator. Each Core can have one Query and at most
one of Hidden and QR in a layer. The existing Group tasks and their
dependencies order layer transitions. Blocks that only join a Group
barrier have no receiver to write.

Check `l0_l39/summary.json` for the logical count, number of reused
allocations and peak bytes. The test checks all 7,360 receivers against
`dispatch/wse_sram.json` for Core placement, size and pool bounds. For
overlapping allocations it uses the bound views and completion edges in
`dispatch/calendar.json` to verify that every previous user completes
before the next writer. Standalone operator and layer calls can still
supply packed activation frames.

## DSpark verification and drafting

The eight physical rows of a Target block contain one Anchor and seven
candidates. The optional L0–L39 feature outputs preserve the single
backbone submission. K230 reads the four streams after L36, L37 and L38
without changing the next layer's input. The connected Target head
rounds its FP32 accumulators to BF16 before device-side greedy Sampling.
Sampling widens the rounded scores to FP32 and breaks ties by smallest ID.
The Draft head writes BF16 base scores for seven live rows.

After acceptance, one Draft entry submits Projection, Embedding, three
layers and the Draft head in one L2 Run. Each layer reads the same C
and updates its private window with its own Wkv. Query reads the current
window and the preceding X and pre_mix. Each Top3 Combine directly feeds
the next layer or the head. The Host waits once, checks all three expert
sets and reads the scores. The seven queries share all visible keys.
PAD contributes no scores, cache records or routes and still participates
in synchronization. See [the Draft layer contract](layers/dspark_swa/spec.md)
and [the three-layer test](multilayers/dspark_drafter/spec.md).

The Draft deployment owns the kernels and registered entry. Its first
request establishes the physical layout. Each subsequent request binds
fresh inputs, cache replicas and workspaces to that layout. The Host
checks that the placements and view sizes match before submission.
The C++ entry reads n once and constructs a fresh graph for that request.
Exiting the deployment releases the registration after the last request.

```bash
cases=tests/st/wse/host_build_graph/dsv41/cases
python -m pytest "$cases"/operators/{embedding,dspark_target_hidden,dspark_projection,sampling} \
  "$cases"/{layers/dspark_swa,layers/lm_head,multilayers/dspark_drafter,multilayers/l0_l39} \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

### Single-round decode

The [single-round case](multilayers/decode_dspark/spec.md)
starts from a synthetic previous block. It runs the Target embedding,
all forty layers, the Target head and greedy selection. The Host accepts
a prefix and hands its features and new Anchor to the three Draft layers.
The 40-layer case covers full acceptance and the bonus token (n=8).
Prefix tests cover every mismatch. The three-layer test reuses one registered
Draft entry for n=1, 4 and 8 and changes the middle layer's Wkv in place.
An EOS, budget or position stop ends the round after three submissions.
Continuation requires a fourth submission. If preparing that submission
fails, propagate the failure and withhold the round result.
The complete case checks all seven rows of base scores and stops before Markov selection
or a cache commit. The original backbone test remains a separate regression.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/decode_dspark \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

## Resident L20, L24 and L25 chain

The chain plans all three layers in one SRAM binding and submits one combined
Chip callable on the same L2 Worker, with one Device dispatch and one final
wait. L24 and L25 bind the producer's SRAM views in place and share the L20 GM
cache, and L25 uses the 80 selection headers published by L24. Layer output
placement overrides use flat physical Core lists keyed by stage and layer
number.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l20_l24_l25 \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

## Single-Device Retrieval

Retrieval is exercised through the host-build-graph C1 and C2 cases. The
deployment builds the scan Groups, local buffers and platform collective plans
in C++ orchestration. The cases cover remapped placement, candidate rescoring,
cross-page selection and replay.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval \
  --platform wsesim --runtime host_build_graph --device 0 --manual include
```

To join the PE swimlane and native synchronization barriers from one run,
enable native recording and give the run a fresh capture ID. The combined
trace covers task startup, Block and Group barriers. It does not instrument
kernel memory instructions or synchronization words.

```bash
SIMPLER_WSE_CAPTURE_SYNC=1 SIMPLER_WSE_CAPTURE_MEMORY=0 \
SIMPLER_WSE_MEMORY_CAPTURE_ID=$(python -c 'import uuid; print(uuid.uuid4().hex)') \
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval \
  --platform wsesim --runtime host_build_graph --device 0 --enable-chip-swimlane 2
```

Check `calendar.json` for the Core and PE assignments and the `groups` list
for each Group's region and slot. Inspect `merged_swimlane.json` for the
480 kernel intervals and synchronization events. Full instruction tracing
with DynamoRIO can exceed the simulator's 15-second barrier deadline at this scale.

## Output stage placement

Pass `stage_placements` to a layer's `deploy` to override `wo_input`,
`wo_projection`, `hc_ffn`, `gate` or `ffn`. Each value is a flat mapping
of 120 distinct physical Core IDs in logical owner order. A stage selects
the subset required by its roles. For example, WO Projection uses 80
output owners, including 64 projection contributors. The chain accepts the
same dictionaries keyed by layer number (20, 24 and 25).

```python
cores = tuple(30 * (owner // 30) + owner % 30 for owner in range(120))
remapped = (119, *cores[1:-1], 0)
stage_placements = {"wo_projection": remapped, "ffn": cores[::-1]}
chain_placements = {20: stage_placements, 25: {"gate": remapped}}
```

Omitted stages use their default layouts. The Host validates the entire
request before uploads. The placement and generated native descriptors
refer to the same physical SRAM. For a resident operand that must be local,
choose a compatible producer layout or use the stage's explicit transfer
before binding. A placement by itself performs no migration.

## WO Input and HC FFN collectives

WO Input launches 64 compute Blocks and HC FFN launches 80 compute Blocks on the
executing Device, plus sender-only exchange Blocks for any remapped remote source
Core outside the compute set. The original synchronized starts and input reads
remain in place. All remote WO Input attention and rotation inputs and all remote
HC FFN resident activations are staged in each consumer's local workspace by the
C++-planned AllToAllV exchange before the kernel reads them. Input barriers
protect producer data and exchange completion.

- WO Input stages remote attention rows and rotation data with AllToAllV, then
  reads the local copies before packing. PE 0 gathers the eight packets with
  [AllGather](../../../../../src/wse/docs/collectives.md).
  The three steps receive 4224, 8448 and 16896 bytes. Four PEs unpack
  the result after a Block barrier.
- HC FFN widens the residual, attention and coefficients to FP64. One PE
  issues the 80-Core AllReduce for all eight rows before the result rounds to FP32.

## Ownership and publication

A standalone entry prepares a single SRAM binding. Nested operators use
their parent binding. Keep read-only weight shards separate from the
mutable request, cache and communication areas. Each transmitter and
receiver uses the actual Core, byte range and allocation generation.
Check overlapping homes before the first upload and protect them through
the last reader. A partially written cache needs reconstruction before reuse.

### Cache lifetime on the Host

A page table selects physical rows. If another upload changes a row after
selection but before K134 reads it, all graph dependencies can hold and
the answer can still be wrong. Safe reuse requires two facts. Every user
of the old bytes has finished, and the next reader can identify a complete
publication. A graph orders its own tasks. The Host owns storage shared
across preparations, replays and independent operators on the same Worker.

| Failure | Rule and enforcement |
| ------- | -------------------- |
| Early GM reuse | [L24 and L25](layers/l20_c1_full/program.py) reserve the actual pool during preparation. The binding holds it through the last use, including possible replay. Safe close or replacement retires it. |
| Aliases through a fixed window | [Worker](../../../../../python/simpler/worker.py) and the [K Host](operators/indexer_k/program.py) check overlapping byte ranges under the fixed-memory lock. A prior root input blocks publication. A prior write reservation blocks a new root binding and local allocation skips those bytes. |
| A later destination conflicts | C1, C2 and [Backbone](multilayers/l0_l39/program.py) reserve planned destinations before initialization. Backbone checks layer order, addresses, sizes and payloads again before the first GM copy. The graph has one completion, so all pools remain held together. |
| Old or mixed handles | K and [Retrieval](operators/retrieval/program.py) publish a pool and its pages together. The five index fields form a separate generation. Readers retain their generation. [Attention](operators/sparse_attn/program.py) holds its pool and SRAM page tables together and checks the complete task arguments at submission. |
| Partial writes | Reject conflicts before copying. A failed first staging leaves the old image intact. Invalidate intersecting images before each copy because even an error may follow a write. Rebuild affected images before reuse. |
| Uncertain completion | A timeout permits another wait on the same Run. Only confirmed reclamation permits retirement. Direct uploads also check the SRAM binding owner. Lost ownership, unconfirmed cleanup or failed unregistration blocks further publication until Worker teardown. |

For a 128-row pool with 320 bytes per row, byte 40,959 belongs to the pool.
Byte 40,960 is adjacent. `cache_uploads` reserves the group before staging
and releases it on exit. Copies and waits run outside the lock. Direct
SRAM replicas keep a temporary input lease in the parent window, even
for suballocations. Deferred initialization must wait for that lease to
retire. [SramBinding](../../../../../python/simpler/wse/sram_init.py)
reserves all initialization ranges before staging and releases them on
success or failure. A late root alias cannot slip in between validation
and the final copy. A batch reserves its GM targets before the first SRAM
copy. After a successful GM upload, it releases those write ranges while
keeping the generation for its readers. SRAM targets and fixed Scan outputs
use the same write reservations until batch retirement. Each index image
records its role so exchanging split and combined maps fails validation
even when the two maps belong to the same generation.

A successful direct publication replaces an idle image. Active readers
prevent replacement. An in-place update checks its owner and row mapping,
then advances its revision after the matching Run completes. The
[three-layer chain](multilayers/l20_l24_l25/program.py) and Backbone
use the same page mapping as the single layer. After the Host upload,
each C1 compressor writes eight rows and each C2 compressor writes four.
A competing input bound before submission blocks that update. Until
completion, the writer excludes new bindings on those rows only.
The batch still holds the pool for readback. Raw Worker copies carry no
model generation. See the [lifetime tests](../../../../ut/py/wse/test_dsv41_cache_writes.py)
and [Scan replay tests](cases/extra_tests/retrieval/test_retrieval_extra.py).

### Composed consumers

The [C2 pair](multilayers/l2_l3/program.py) prepares both layers together.
Wait for L2 and verify its eight roots, 80 local headers, pool and page
generation before launching L3. Keep all borrowed results until L3
finishes. The [C1 chain](multilayers/l20_l24_l25/program.py) uses a
single Run. L24 reads L20 candidates and republishes selection for L25.
The full backbone also uses L20 storage, while L24 receives the activation
from L23. Each layer has its own private window.

Each dense Scan divides B visible eight-position blocks among 15 stripes.
Stripe s handles `[floor(B*s/15), floor(B*(s+1)/15))`. Merge nonempty
summaries in stripe order. Retain the initialized −1 tail when publishing
a partial header. Candidate rescoring uses the actual count with capacity
2,048. A paged attention reader may consume only the corresponding valid
prefix. Keep the Query and Window producer dependencies independent.

The initial submission and each replay require live allocations and
consistent inputs. A failed wait prevents readback and later submissions.
Keep resources isolated until completion or Worker teardown confirms
reclamation. A pending unregister retains its token and diagnostic.

Check task dependencies and ordered Group membership in the captured
calendar. A region has 16 local Group slots. Cross-region Groups share
eight slots. Verify all prior users have finished before reusing a slot.
See the [simulator configuration](../../configs/README.md) and
[deployment checks](DEPLOYMENT_ACCEPTANCE.md).
