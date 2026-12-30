# Indexer Q projection and Post

Standalone Q preserves the declared QR, RoPE, latent and head-weight
exchanges. Arithmetic requests add QB and Post at their respective data
dependencies. A pending QA normalization supplies ten 132-byte packets
per token. QR delivery reads the original 128-byte codes and four scale
bytes in rank order. A host input supplies padded panels directly.
The single-token LI program assigns complete heads to 32 producers.
A local producer writes directly into the receiver's RoPE row.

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
the 8192-byte BF16 RoPE row. The matrix input replaces the separate
notification view in slot 2. The workspace view includes the notification
area. Post multiplies by the supplied transpose, scales the FP32 result
by 1/sqrt(128), rounds to BF16 and packs each 32-element group.
