# Indexer Q projection and Post

Standalone Q preserves the declared QR, RoPE, latent and head-weight
exchanges. Arithmetic requests add QB and Post at their respective data
dependencies. A pending QA normalization supplies ten 132-byte packets
per token. QR delivery reads the original 128-byte codes and four scale
bytes in rank order. A host input supplies padded panels directly.
The single-token LI program assigns complete heads to 32 producers.
A local producer writes directly into the receiver's RoPE row. For head
j, the local write covers [256j, 256(j+1)). Exchange writes the remainder
of the first 8192 bytes. The 8192-byte initialized tail belongs to the
Hadamard read. Standalone records occupy 68 bytes per head at the offsets
in the Post directory. Guard bytes have no writer.

The standalone mask selects the fixture, QR, RoPE, latent and weight
exchanges with bits 1, 2, 4, 8 and 16 respectively. Each Exchange keeps
its own group and private plan. Independent latent and weight sources
carry no dependency on the projection or Post. The original Host completion
still protects a QR source from another Run.

Standalone Exchange uses 21 Tensor slots. Sources and destinations merge
adjacent ranges from one root and can use an exact row pitch for repeated
equal-width runs. The plan retains every move, including repeated reads.
On a Core with more fixture outputs than slots, output views used by QR
come first in the same root order as the QR reads. A four-row query can
therefore consume the first half of an eight-row batch even when the
fixture transfers the other half first. The DMA table and transfer order
are unchanged. Fields beyond the signature remain private to the plan.

QB and RoPE enumerate the same outbound intervals by increasing offset
within a Core. The exchange receives at most eight disjoint token rows
per Core, leaving slots for the first outbound interval. A local LI head
already in its final row needs no transfer. The remaining heads still
supply the exchange. Each handoff has a true TensorMap dependency on
the producer task, whose completion covers all of its Blocks.

## Layer projection

K130 reads K226's 64 QR replicas in region-interleaved rank order.
The 10560-byte source contains 10240 MXFP8 code bytes followed by 320
scale bytes. The read-only model holds 81920 code bytes and 2560 scale
bytes for the same 64 output channels. On odd C1 ranks each of these
two panels occupies a single slot, leaving two slots for the FP32
sine and cosine tiles. Managed QR retains automatic dependency tracking
for both Window Query and QB. A mixed graph registers fused C2 at K249.

Each QB rank has 64 control bytes followed by seven or eight remote
half-heads in token order. The local token occupies its final slot at
rank times half width in the following RoPE row. C1 rotates adjacent
pairs and stores 128-byte BF16 halves. Fused C2 keeps 256-byte FP32
halves through delivery and rotates at Post. Direct Post converts each
head to 64 FP4 bytes followed by four scale bytes.

## Communication and quantization

Every active receiver reserves 24576 bytes for ordered two-rank
AllToAllV plans, including 1152 notification bytes. External senders
publish at most eight descriptors per Block. The first receiver of each
external slice relays it. For a pinned short C2 batch the W owner also
sends QB halves. Four paired half-heads and one W panel use the relay
staging tail. Receivers wait for relayed inputs, perform local copies,
send and receive ordered pairs, and synchronize all four PEs before
quantization.

An optional C1 Hadamard uses an additional 8192 zero bytes following
the 8192-byte BF16 RoPE row. The matrix is a separate
input in slot 2. Post multiplies by the supplied transpose, scales the FP32 result
by 1/sqrt(128), rounds to BF16 and packs each 32-element group.

## Core arguments

K130 and K249 use 13 Tensor and 13 scalar slots. The per-Block operands
distinguish the QB control, QR replicas, actual model fields, and the
local and outbound writes. Post reads an existing local half and the
outbound halves, and owns the arriving intervals around the local half.
Its plan, live counters and optional relay storage have separate views.
Each pure sender reads its assigned QB rows and any W rows it forwards.
In layers and standalone Indexer QW, Post reads W and QB directly through
the producer roots. The MLA Query gather has its own local Query inputs.
