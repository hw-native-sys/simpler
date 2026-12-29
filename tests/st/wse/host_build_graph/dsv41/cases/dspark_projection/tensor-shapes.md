# DSpark feature projection

BF16 F[8,15360] concatenates the mean streams from layers 36, 37 and 38 in
layer order. Each of 80 ranks holds BF16 W[15360,64] transposed, accumulates
in FP32 and rounds to BF16 before the 80-way RMS reduction. Gamma[64] scales
the local result. Only the first n rows of C[8,5120] are valid.

K236 reads separate dynamic F, read-only W and BF16 gamma shards. The
16 KiB private budget holds collective tables, counters and temporary
values until the reduction completes. The 1024-byte C output on each Core
is fully written, including zeroes for rows n through 7. Flash RMSNorm
uses 1e-20. A constant input of 2^-13 and unit gamma must normalize to 1.
