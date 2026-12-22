# DSv4.1 evidence examples

Use the specified Simpler revision. All paths below are relative to
`tests/st/wse/host_build_graph/dsv41/`.

## Scope

Trace each layer in `layers/` from its matching `cases/layers/` entry.
Inspect its program, deployment and the actual Device arguments.
In `multilayers/l20_l24_l25/`, L25 computes its own query and window.
L20 supplies the compressed KV pool and L24 supplies the selection.
L21 through L23 do not run. Check the Host-supplied expert outputs and
the resident views in `cases/multilayers/l20_l24_l25/runner.py`.
Use `cases/layers/lm_head/` for the independent vocabulary case.

## Numerical checks

- In HC-QA inspect `operators/hc_qa/kernels/incore/mix_ops.h` and kernel.cpp. Bind the input to the already rounded BF16 activation, D = 5120 and epsilon = 1e−20. Verify the FP32 reduction, scaling and each BF16 conversion before and after gamma multiplication. With elements 32 through 63 equal to 2 and all others 1, the square sum is 5216.
- In WO, bypass the first 448 channels and inverse-rotate the final 64 using the forward pair convention and negated sine. Verify the group order against `cases/common/golden/projection.py` and `operators/wo_projection/kernels/incore/kernel.cpp`. For one position, eight groups of 4096 values project to BF16 [8,1024]. Requantize by 32 to codes [8,1024] and scales [8,32]. Flatten to 8192 and 256 before WO-B. Bind the two weight matrices to [8,1024,4096] and [5120,8192], with scales [8,1024,128] and [5120,256]. For a final-group test set only H[7,1023] = 2 and W[o,8191] = 3. Expect output 6. Check FP32 partial-sum order and final BF16 rounding separately.
- For a sink, include the extra score in the normalization domain and keep only the N value-bearing probabilities. Compare online rescaling and rounding against `common/sparse_attn/sparse_attn_multi.hpp`.
- In Simpler, the finite BF16 MX32 variant follows `cases/common/golden/numerics.py` functions `mx_quantize` and `encode_fp8`. Match the selected implementation before reusing that template. A different exponent rule or exceptional-value policy needs a separate variant.
