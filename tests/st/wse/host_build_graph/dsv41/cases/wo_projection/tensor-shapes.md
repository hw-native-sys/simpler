# Source tensor contract: wo_projection

## WO projection on a 120-Core die

8 groups × 8 Cores. Each Core projects 128 columns for WO-A, with 32 columns per PE, producing [8,128]; each PE quantizes its MX32 group in registers. For WO-B, each Core generates an FP32 [8,5120] partial sum along the same K128 shard, partitioned into blocks of 32 columns. PE p handles the 40 blocks whose block number modulo 4 is p. The left operand is K128 [8,128], assembled from the four PEs' quantized results: each PE publishes its group with TMOV into a shared tile register and reads the four groups back, assembling the codes in registers. For scales, PE p places the bit patterns of 8 scales in column p of [8,4] and zeros the other columns; the four PEs relay those shards through shared tile registers and merge them with bitwise OR. Codes and scales are reused across WO-B output blocks. The first phase computes FP32 partial sums on logical owners 0–63 and retains them in producer SRAM. After the ready barrier, all 80 owners reduce their own [8,64] shards in producer order using the shared ReduceScatter8x64 collective, then store the BF16 input for FFN.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| WO-A | Grouped activations MX-FP8[8,8,4096], E8M0[8,8,128]; Wa FP8[8,1024,4096], Wa_scale E8M0[8,1024,128] | Each of group g's 8 Cores takes 128 contiguous N columns of Wa, with N32 per PE across four PEs | Intermediate U BF16[8,8,1024]; Core 8g+j stores [8,128] |
| MX32 quantization | Local U[8,128], retained in each PE's tile | Four contiguous groups of 32 values per row; PE p handles group p and computes an E8M0 scale per group | Each Core has Uq FP8[8,128], Us E8M0[8,4]. The four PEs rendezvous by publishing and consuming shared tile registers, then assemble K128 without passing through SRAM |
| WO-B | Wb FP8[5120,8192] and E8M0[5120,256]; local K starts at 1024g+128j | Each Core has a weight shard [5120,128] and scales [5120,4]; PE p computes columns [32b,32b+32), b mod 4 = p | Each Core's partial sum FP32[8,5120] remains in local SRAM |
| Directed reduction | Partial sums FP32[8,5120] from 64 producer Cores | Owner o corresponds to hidden channels [64o,64o+64), namely blocks 2o and 2o+1; when o is even, PEs 0 and 1 each read one block; when o is odd, PEs 2 and 3 read them. Each block is accumulated in producer-Core order 0–63 | BF16[8,64] on owner o's local Core, o = 0–79; read sources with [8,5120] row stride and write destinations with [8,64] row stride |

The 80 reduction owners use caller-selected Core rows in Block order. Each Device
projects on 16 of its 20 reduction Blocks, including every matching resident WO-input
owner. The binder places the weights with their projection ranks. Unmatched ranks
occupy the remaining projection Blocks in ascending order. Scalar 8 carries the
exchange bit followed by the 20-bit projection mask. Its set bits select the
ordered six-field operand groups and six-bit ranks in scalars 6 and 7. Reduction
output order is independent of this mask.

The Host writes the 64 ordered FP32 partial addresses into a 2,560-byte table per owner.
Each frame starts with a 1,024-byte BF16 output. The 16 reduction-only owners store only
this output and their table. A projection frame also holds a 163,840-byte partial and
1,216,512 bytes of local weight and scale shards. Host activations add 33,792 bytes.
A local resident pair needs no activation storage. When placement requires a transfer,
four PEs fetch the corresponding Codes and Scales rows into 33,792 bytes of scratch via
`exchange::gather_input`. A Group barrier precedes those reads and a second follows their
drain. The projection kernel always synchronizes after partial stores and after the
ordered reduction.

The resident case composes WO-input, WO projection and HC FFN into one grouped
submission, then changes the input and prepares the chain again on the same Worker.

The standalone cases run twice. Before the second submission, the test overwrites the partial sums and output shards with NaNs, then checks the refreshed values against the ordered reduction and the CPU reference.

The following device final-state view is for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `attention_out` | `[8, 64]` | bf16 | 0–79 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/wo_projection/kernels/orchestration/deploy.py)
