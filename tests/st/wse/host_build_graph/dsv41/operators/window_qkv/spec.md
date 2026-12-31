# C2 window projections

The layer owns one read-only model allocation per physical core. Within
the MLA record the Window segment follows HC QA on the 80 QA cores and
starts at zero on the 40 KV cores. All offsets below are byte offsets
from the Window segment. The 24,576-byte cache workspace on every core
is independent of the model.

| Core role | Model fields | Request and output fields |
| --------- | ------------ | ------------------------- |
| QA only | Gamma at 0 | K14 packet |
| QA and compensated query | Gamma at 0, WQ at 256, SQ at 655616 | K137 reads QR and rotation, writes BF16[8,512] in a U8[8192] record for K216 |
| KV | WKV at 0, SKV at 65536, cache gamma at 67584 on the first 32 ranks only | K18 reads Hidden and uses a 70720-byte KV record |

K137 and K18 run 64 and 40 blocks with four PEs each. Rank `4j+r` uses
column `j` of the corresponding projection row in region `r`. The query
and rotation roots are sorted by physical core. The KV roots use
`4 * (local_column - 20) + r`. K26 reuses the query rotation inputs.

K18 binds five tensors and three scalars. It writes codes and scales in
[0,1056) and the FP32 sum in [1088,17472) as separate outputs. The 32
padding bytes between them stay untouched. Hidden and WKV/SKV are
read-only. Group 7 AllReduce uses a 53248-byte area starting at 17472.
The Kernel's mutable view begins at the table, 64 bytes into that area,
and covers the result, scratch and notification state. K20 consumes one 2048-byte row
per writer from the first 32 KV ranks. Only ranks congruent to 3 modulo
4 read the corresponding 256-byte rotation row. The remaining eight participate in the same
reduction without a cache gamma or rotation field.

## Standalone and SWA

The independent Entry binds 64 native BF16 Query outputs, 40 KV work records,
64 QR packets, 64 Query weights, 64 Query rotations, 40 Hidden inputs
and 40 KV weights. The compensation switch and group precede thirteen
placement words. K17 and K137 share the QR and model layout. K18 is
independent of Query. The 32 rotation copies for Cache remain live with
the corresponding KV sums. Cache checks the exact coefficient bytes,
producer and physical endpoint before registering each reader.

SWA uses the first 16 local columns for K17 and columns 20 through 29
for K18. L0 with a remapped WO sender publishes the rotation as 2048
bytes on the same core. The FP32 representation and element order stay
unchanged. Draft selects its own physical placement and separate weight
views for history and query.
