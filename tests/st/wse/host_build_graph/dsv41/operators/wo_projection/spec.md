# WO projection

One Task spans 80 reduction owners on a single Device and any external
input senders. Orchestration selects Cores. Each owner launches one
CPUSIM Block with two thread entries in the same `BlockEntries` table.
T0 runs projection and reduction. T1 runs all collective transfers.
External senders register T1 only. The Group has one member per owner
Core and T0 performs its synchronizations.

CPUSIM runs the first selected entry on the caller and starts a host
thread for the other entry. On owners, T1 binds a copy of the caller's
WSE invocation for DMA and SRAM checks, then restores the previous
thread context on exit. No additional DMA port is allocated.

Within each Region 16 of 20 owners project. Placement prefers the owners
of the resident codes and scales. Remaining projection ranks fill vacancies in ascending
order. Reduction order follows logical projection rank.

The independent entry takes 80 U8 workspaces, 80 attention results
and 64 triples of codes, scales and weights in selected slot order.
The 22 scalars encode Group, exchange flag, two projection masks,
eight rank words and ten Core words. Each projection reads E4M3
codes [8,4096], E8M0 scales [8,128] and a 1216512-byte read-only
record. WO-A weights [4096,128] and scales [128,128] start at 0 and
524288. WO-B weights [128,5120] and scales [5120,4] start at 540672
and 1196032. Nested weights are taken from ModelWeights on that Core.

The eight leaf tensors precede eight scalars. Slot 7 is the independent
BF16[8,64] result or U8[1024] in byte-encoded chains. Slot 0 starts
with 163840 bytes of FP32 partials on projection owners. A remote pair
adds 33792 bytes for the two activation transfers. The 149504-byte
communication area comes last. Total workspace sizes are 313344 and
347136 bytes for local and remote projection. Partial results remain
live through the independent ordered-sum check.

The 16 reduction-only Blocks use only the communication area. Slot 0
covers [0,2112), slots 1 and 2 read the two header fields, and slots
3 through 6 each publish 32768 bytes of rows starting at 18432.
An external sender instead binds eight disjoint read-only slices of its
own codes and scales. The two original transfers retain their lengths.

On each projecting Core, T0 computes four adjacent groups of 32 output
channels in one M128 K128 N8 product. The left STREG holds weights and
the right STREG holds eight tokens. The matrix operation transposes the
weights to compute `W^T X^T`. The four logical banks each cover 32
output channels. Column-major stores preserve the token-major result.

WO-A accumulates 32 K128 panels in order. Standard accumulation alternates
two tiles and uses TMATMUL_MX_ACC after the first panel. Compensated
accumulation uses TwoSum and adds the correction before rounding to BF16.
Quantization keeps four independent MX32 groups per token. Right STREGs
require TLOAD, so T0 uses the private partial buffer for BF16 rows
[0,2048), E4M3 codes [2048,3072) and E8M0 scales [3072,3104). Both
quantized inputs are resident before WO-B overwrites the buffer with
40 products of 128 channels each. No extra SRAM allocation is needed.

## Local publication and transfer completion

On each owner T0 initializes two Sync Agent (SA) counters. The two
entries call `syncCore()` before using the initialized keys. The one-byte request
and completion flags at InputPlan + 48 and + 56 have distinct aligned
keys. Event 0 belongs to T1 and event 1 to T0. Each phase publishes
one byte per direction and waits for the cumulative count. Optional
input exchange uses phase 1. Output exchange uses phase 2 when there
was input exchange and phase 1 otherwise. DMA uses separate payload
counters. A sender-only Core has no local consumer or SA rendezvous.

T0 publishes a request after the corresponding Group barrier. T1
subscribes, waits, then executes `wse::alltoallv`. T1 acknowledges only
after source completion and receipt of all expected bytes. T0 waits for
this acknowledgement before computing with the inputs or consuming the
received rows. Each request and acknowledgement is consumed before reuse.

After the partial-store Group barrier, T1 distributes each row in
256-byte pieces to the 80 owners. T0 sums ranks 0 through 63 in FP32 for each of its two 32-column
halves and rounds once to BF16. The owners synchronize again after
storing the results. Input exchange adds two Group rounds when needed.
The result must remain live through the HC read. In the backbone,
the WO reduction owners rotate within columns 10 through 29, while HC
remains on columns 0 through 19. The attention output is U8[1024] there
and in remapped SWA and three-layer deployments with extra senders.
All 512 BF16 values retain their original bit patterns and row order.

The standalone tests check both fixed and native grouped inputs with
standard and compensated accumulation. Each entry checks its CPUSIM
thread index and native Bank width. Chip traces verify the source,
destination and payload of all 40,448 remote row transfers. The two
SMT entries share one invocation in these traces. The tests reconstruct the
ordered reduction from the actual partials, as do the
completed-chain tests. Before registration the single-graph test checks
the argument directions for K26, K101 and K234 (25, 16 and 17 slots).
