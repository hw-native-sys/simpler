# Token embedding

INT32 IDs[8] index BF16 E[129280,5120] on 120 vocabulary ranks. Each selected
row is transferred to 80 hidden ranks, 64 columns per rank. Each rank writes
BF16 X[8,4,64] and a replicated FP32 pre_mix[8,4]. Rows beyond the valid prefix
remain zero. The PAD ID is never looked up.

K233 uses the same N16 vocabulary boundaries as K2 and K254. Each sender
reads its own table slice and distributes 128 bytes per live row to each
hidden owner. Its 24 KiB private budget holds the group, sends, receive
counter and gathered rows. X and pre_mix are separate write-only outputs.
The 40 vocabulary-only ranks write zeros. Only 80 shards feed the model.
