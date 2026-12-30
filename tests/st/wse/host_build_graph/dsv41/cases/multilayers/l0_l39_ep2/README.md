# DSv4.1 EP2: two live ranks of an EP128 deployment

One L3 owns two independent single-device L2 domains. Each plans a 144-Core
profile with 120 logical owners, its own tokens, expert weights, KV state,
index and compression pools. One grouped launch runs both graphs. Only
Gate dispatch and FFN return traffic use URMA. K136 uses the existing
intra-Chip AllToAllV, gather and broadcast collectives. The routed Down
exchange moves both origins' rows to their Hidden owners before URMA.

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
run_pair "$case_dir/test_moe_ep2.py::test_moe_ep2"
run_pair "$case_dir/test_l0_l39_ep2.py" --collect-only -q
for n in 1 4 40; do
  run_pair "$case_dir/test_l0_l39_ep2.py::test_backbone_ep2[$n]" || exit 1
done
python -m pytest "$case_dir/test_moe_ep2.py::test_moe_ep2_relaunch" \
  --platform wsesim --runtime host_build_graph --manual include --device 4-7 \
  --max-parallel 1 --require-pto-isa --pto-session-timeout 7200 -v
run_pair "$base/urma/test_urma_reuse.py"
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
directory. `DSV41_EP2_TRACE` records one JSON array per completed PE0 exchange:
peer rank, physical Core, local TX, remote destination and counter L2 addresses,
bytes, subscription threshold, Event ID, ticket slot, and monotonic times in ns
before submit, after source wait and after the reciprocal Notify wait.
Failures propagate through the grouped launch. Tests reject missing, extra
or out-of-order exchanges and compare final SRAM payloads and counters.
This is application instrumentation, not a trace of internal DMA segments.

## Addressing and ownership

Use the [public URMA API](../../../../../../../../src/wse/docs/sram.md#cross-device-urma-reads-and-writes)
from [PR 4043](https://github.com/hw-native-sys/simpler/pull/4043) at
`fbe721db6`. The profile enables 100 MiB of Batcher GM per Device.
The simulator owns staging and destination DMA. Ordinary INOUT bindings
keep the complete frames alive. The raw L2 API requires the caller to
validate endpoint ranges and permissions.

`rank_plans` selects actual L3 children by Device ID. The index in the
submitted child list determines the communication rank. Each rank records
its own Gate and Combine allocations. After planning, `paired_records`
adds both TX logical L2 addresses per slot or owner to the signed argument
table. Each kernel derives RX and notification addresses relative to the
corresponding side's TX. No address equality between Devices is required.
Native pointers remain local. The trace uses the same L2 addresses as the PE.

The relaunch test reserves four simulator IDs but runs only the first and
last. It pads all active Cores of one child, checks distinct TX addresses,
then reverses the submission order on the same Worker. Each launch gets a
fresh graph and initialized SRAM; no Host intervention occurs between layers.

## Fixed route and data ownership

The fixture forces six relative Gate IDs through the ranking bias. IDs 0–2
mean this rank's three slots; 3–5 mean the other rank's slots 0–2. No
virtual rank is selected. This is not a 192-expert split or general sparse
EP128 routing. The source's unbiased Gate weights are applied once at K136.
The CPU evaluates peer matrices only after execution, using the origin's
activation and the destination's expert seed. No peer MX rows or Down
returns are supplied by the host. The validated route list already
contains both origins, so the Gate and FFN collective frames use exactly
16 rows instead of reserving eight additional rows for variable routes.

- K238 already gathers each complete activation at three routed roots.
  Use the actual physical root from the role word on both devices. Packet
  identity is `(source device, layer, slot)` from the endpoint table;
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
  group. PE0–2 interleave one expert each into TX after the local collectives.
  A block barrier precedes PE0's URMA submission.
  This is not a dedicated communication-Core performance model.
- `urma_wait_source` waits and releases the ticket in one operation.
  Each Gate slot owns 84,612 bytes: TX, RX and an explicitly zeroed
  32-bit Ready at offset 84,608. Gate subscribes to 42,304 bytes and never
  overwrites a previous layer's destination and needs no ACK. Combine
  reuses one explicit workspace Tensor per owner after consumer ACK.
  Each direction issues 3 dispatches, 80 returns and 80 four-byte ACKs
  per layer. Per-layer traffic totals exclude
  control descriptors and do not estimate physical UB bandwidth.

## Reuse and validation

Each Combine owner starts with a zeroed 7,180-byte workspace. Shared
scratch occupies the first 1,024 bytes. TX, RX, Ready and ACK start at
1,024, 4,096, 7,168 and 7,172 respectively. The last word at 7,176
receives the peer's ACK payload, separate from both counters. PE0
subscribes to `3072 * (layer + 1)` visible bytes, writes its payload,
waits for source completion and then waits for the subscription.
Only after all four PEs drain RX and synchronize does PE0 send the first
four drained TX bytes to the peer's ACK sink and await `4 * (layer + 1)`
ACK bytes. The sink value has no protocol meaning. Neither counter is
reset between layers. Zero-byte writes cannot advance byte counters.

At 40 layers expect 240 dispatches (10,152,960 bytes), 6,400 returns
(19,660,800 bytes) and 6,400 ACKs (25,600 bytes): 13,040 requests and
29,839,360 bytes including ACKs. Check 39 handoffs per rank, cache
reuse and the original matched-input owner NRMS limit of 0.008.
The independently advanced CPU chain reports accumulated drift separately.
