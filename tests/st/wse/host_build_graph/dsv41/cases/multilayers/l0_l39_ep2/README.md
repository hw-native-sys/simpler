# DSv4.1 EP2: two live ranks of an EP128 deployment

One L3 owns two independent single-device L2 domains. Each plans a 144-Core
profile with 120 logical owners, its own tokens, expert weights, KV state,
index and compression pools. One grouped launch runs both graphs. Only
Gate dispatch and FFN return traffic use URMA. The new K136 return path uses
strided SRAM DMA for foreign Cores and local PTO copies for colocated rows.
Existing single-rank operators also use PGAS peer views; not every intra-Chip
access is a DMA submission.

## Running on Linux

Use a checkout with the pinned PTO ISA, GCC 15 and the project build and
test dependencies. Rebuild the bindings and all runtime libraries from the
same revision. Start a new Worker after changing the launch ABI.

```sh
python -m pip install --no-build-isolation -e .
export DSV41_MULTI_WORK="$(mktemp -d)"
base=tests/st/wse/host_build_graph
case_dir=$base/dsv41/cases/multilayers/l0_l39_ep2
run_pair() {
  python -m pytest "$@" --platform wsesim --runtime host_build_graph \
    --device 0-1 --manual include --max-parallel 1 --require-pto-isa \
    --pto-session-timeout 7200 -v
}
run_pair "$base/urma/test_urma_reuse.py" "$base/urma/test_urma.py" \
  -k 'sram_reuse or managed_boundary or single_device_domains or startup_rollback'
run_pair "$case_dir/test_moe_ep2.py"
for n in 1 4 40; do
  run_pair "$case_dir/test_l0_l39_ep2.py::test_backbone_ep2[$n]" || break
done
python -m pytest "$base/dsv41/cases/multilayers/l0_l39/test_l0_l39.py::test_backbone" \
  --platform wsesim --runtime host_build_graph --manual include --device 0 \
  --max-parallel 1 --require-pto-isa --pto-session-timeout 7200 -v
```

The full run needs space for two sets of SRAM backing files plus host
staging, generated inputs and reference calculations. Use a large local
scratch filesystem for both `TMPDIR` and `DSV41_MULTI_WORK`.
Each depth writes `l0_l39_ep2_<depth>/summary.json` (SRAM per Core, trace
path and checked per-direction payload totals) and `layers.jsonl` (one
record per layer and rank). The raw trace is per test, in pytest's temporary
directory. The test checks each expected submit, destination copy, notify,
acquire and ticket release and rejects extra traffic, cancellation or timeout.

## Validation scope

After the review fixes, Linux wsesim passed standalone MoE, EP2 depths
1/4/40, the six-layer selection history and the original single-rank
40-layer run. Both ranks passed 40/40 matched-input checks and 39 handoffs.
Maximum owner NRMS was 0.00465620 (limit 0.008). Independent recurrence
drift reached 0.640064; this diagnostic compares against a separately
advanced CPU chain, not the matched-input acceptance metric. Peak SRAM
per Core was 147,261,312 bytes including 2 MiB reserved. The trace recorded
13,040 requests and as many destination copies, consumes and releases:
10,152,960 dispatch bytes and 19,660,800 return bytes across both ranks.

The Linux GCC 15 / pinned PTO run at `288f373b1` completed both 40-layer
graphs (80 rank-layer checks) and the single-rank regression (40 checks).
That revision still sent Gate ACKs. Do not use its raw request count for
the current protocol.

### Earlier macOS checks

On macOS arm64 the native extension and wsesim were rebuilt in an isolated
build directory using AppleClang. For PTO compilation a local Clang header
overlay allowed const input pointers to the static `global_tensor`
constructor, in place of GCC's permissive conversion. This is not a result
from the pinned Linux toolchain.

The standalone MoE case checked both directions byte-for-byte against the
other device's packed Down results, plus independent CPU references. The
one-layer and four-layer tests passed. Across both ranks at L0–L3 the
maximum matched-input owner NRMS was 0.00465620 (limit 0.008). The largest
independent recurrence NRMS was 0.05669370; as in the original backbone,
this is a separate drift diagnostic, not the matched-input metric. The
four-layer trace accounted for 1,015,296 dispatch and 1,966,080 combine
bytes, both directions summed. The peak per Core was 19,297,792 bytes.

An allocation-only probe planned all 40 layer pairs, discarded the staged
byte strings after each layer and stopped before H2D. It checked 39
resident handoffs per rank and measured 147,546,880 bytes peak per Core
including runtime reserve, 14,282,542,592 bytes of reservations per rank,
and 21,539,989,784 bytes of initialization writes across the pair. These
are planning numbers, not actual disk usage or proof of a 40-layer run.
The test host had 16 GiB RAM and about 28 GiB free storage, insufficient
headroom for simultaneous staging, file-backed SRAM, generated fixtures
and swap. Full two-rank execution and its trace were not verified on macOS.
The original single-rank L0 SWA test passed. The original single-rank
40-layer regression was interrupted by the local disk guard when free
space dropped below 8 GiB, before a verdict was available.

## Fixed route and data ownership

The fixture forces six relative Gate IDs through the ranking bias. IDs 0–2
mean this rank's three slots; 3–5 mean the other rank's slots 0–2. No
virtual rank is selected. This is not a 192-expert split or general sparse
EP128 routing. The source's unbiased Gate weights are applied once at K136.
The CPU evaluates peer matrices only after execution, using the origin's
activation and the destination's expert seed. No peer MX rows or Down
returns are supplied by the host.

- K238 already gathers each complete activation at three routed roots.
  Use the actual physical root from the role word on both devices. Packet
  identity is `(source device, layer, slot)` from the descriptor and window;
  row offset encodes token 0–7. Each row carries 5120 FP8 codes, 160 E8M0
  scales and an 8-byte selection/weight pair. Each direction sends
  3 × 42,304 = 126,912 bytes per layer. The first eight rows stay local;
  the next eight belong to the peer. Shared remains local. The standalone
  case checks received indices and weights against the sender's CPU reference.
- K244 checks the fixed origin/token order and exposes the first 16 routed
  Down rows directly. Shared uses eight packed rows. K136 gathers three
  peer results per token on each of the 80 mapped column owners. Each
  direction sends 80 × 3,072 = 245,760 bytes per layer, in BF16, before
  weighted reduction, shared addition and HC. Keeping the transfers on
  the existing owners avoids another full-die gather, scatter and calendar
  group. PE0–2 stage one expert each, PE3 stages the shared half-shard.
  Each DMA completes before the block barrier and PE0's URMA submission.
  This is not a dedicated communication-Core performance model.
- Each sender waits and releases one ticket before sending another.
  The service multiplexes the 80 producers over eight outbox entries.
  Each device uses nine private Gate registrations per layer and 240
  reusable Combine registrations, 600 total at depth 40. Gate never
  overwrites a previous layer's destination and needs no ACK. Combine
  reuses one explicit workspace Tensor per owner after consumer ACK.
  Each direction issues 3 dispatches, 80 returns and 80 zero-byte ACKs
  per layer. No request exceeds 256 KiB. Per-layer traffic totals exclude
  control descriptors and do not estimate physical UB bandwidth.

## URMA review record

Source: [PR 4043](https://github.com/hw-native-sys/simpler/pull/4043),
head `b7ffbdc95`, including the
[runtime review](https://github.com/hw-native-sys/simpler/pull/4043#issuecomment-8115640538)
and [EP2 review](https://github.com/hw-native-sys/simpler/pull/4043#issuecomment-8118549137).

- The old Markdown delimiter failure is obsolete: the inline thread was
  outdated and head pre-commit succeeded. The head already defers clearing
  Notify until group admission and includes a one-peer failure test.
- Cancellation could leave a process armed after the marker was removed.
  The injector now treats `ENOENT` at thread creation as disarmed. The
  deterministic marker test and all three startup rollback cases passed.
- The main branch replaced the old signature array. The migration reads
  the accepted tensor direction and still forbids reads at entry from OUT.
  All nine managed boundary cases passed, including OUT Read, ReadWrite
  and Write. Shared descriptor validation and test completion helpers
  replace the duplicate implementations. The engine unit test passed.
- Shared Packet, Region, Header and Endpoint now require trivial copying
  and standard layout. This is a same-build native ABI, not a portable
  wire format. Registration describes a local extent and access rights.
  Region publishes the checked backing offset. A Window names its device,
  physical Core, ID, generation and memory kind. The orchestration owns
  these IDs for one invocation; generation 1 suffices without rebinding.
  A packet carries the descriptor and sequence, not the payload.
- `Packet.destination` transitions from target to committed. Write commits
  after destination copy and optional Notify; Read commits at source grant,
  before the issuer's copy. Only the issuing PE's completed Event covers
  the copy and optional Notify. Release recycles the ticket, not the receive
  buffer. The consumer sends a separate ACK after draining reads. Gate
  uses distinct windows per layer; Combine uses ready and ACK words at
  offsets 0 and 4 with increasing epochs. The shared bell wakes waiters
  to recheck state; it is not itself a completion.
- Both default-domain 80-epoch tests passed, including the slow consumer,
  240/256 KiB requests, rejection of 260 KiB, three-part recovery with
  a new Worker, and asymmetric empty traffic. These are transport tests,
  not evidence for arbitrary sparse expert routing.

Capacity policy, shared-bell wake-all scalability and long-term cross-team
ABI ownership still need platform/runtime/kernel agreement. No resource
limits were changed.
