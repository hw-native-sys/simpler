# WO projection

One Task spans 80 reduction owners on a single Device and any external
input senders, with four PEs per Block. Within each Region 16 of 20
owners project. Placement prefers the owners of the resident codes
and scales. Remaining projection ranks fill vacancies in ascending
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

WO-A uses 32 K128 products per PE. Standard accumulation uses
TMATMUL_MX_ACC after the first product. Compensated accumulation
uses TwoSum and adds the correction before rounding to BF16.
The caller binds the chosen variant. MX32 quantization feeds WO-B
through shared tile registers. After the partial-store barrier, PE 0
distributes each row in 256-byte pieces to the 80 owners. The receiving
PE pair sums ranks 0 through 63 in FP32 and rounds once to BF16. The
compensated variant uses TwoSum across those ordered partials before the
final BF16 rounding; the standard variant keeps direct FP32 order.
The result must remain live through the HC read. In the backbone,
the WO reduction owners rotate within columns 10 through 29, while HC
remains on columns 0 through 19. The attention output is U8[1024] there
and in remapped SWA and three-layer deployments with extra senders.
All 512 BF16 values retain their original bit patterns and row order.

The standalone tests check both fixed and native grouped inputs.
Completed-chain tests also reconstruct the ordered reduction from
the actual partials. Before registration the single-graph test checks
the argument directions for K26, K101 and K234 (25, 16 and 17 slots).
