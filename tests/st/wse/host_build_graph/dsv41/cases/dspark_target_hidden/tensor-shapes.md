# DSpark Target hidden features

K230 reads the BF16 Combine output [8, 4, 5120] in 80 shards of 64 columns.
Four PEs each take two rows, sum the streams in FP32 and round their mean to
BF16 [8, 64]. The three taps keep the layer order 36, 37, 38.

The producing Combine completion orders the read of the 4096-byte X
shard. Each 1024-byte output is write-only. The 240 independent feature
shards remain live through the single backbone wait and Host extraction.
