# DSv4.1 evidence examples

Use these only when the corresponding checkout is available. The optional external paths below are relative to a wse-kernel-lib checkout. Never require an existing HTML report.

## Scope

Start with `models/dsv41/layers/sources.py` for the 40-layer recurrence and six attention families. Check each representative layer's deploy.py and examples/dsv41 entry point. Trace the producer of activations, compressed KV and selected positions independently.

For the joint plan under `models/dsv41/multilayers/l20_l24_l25/`, follow the bindings into L25. Q and the window are local to L25, compressed KV comes from L20 and selection from L24. L21 through L23 do not run in that case. The host supplies some fixed expert outputs. The independent LM Head starts at normalized activations. Check `examples/dsv41/tensor-shapes.md`, layout.json, execution.json and `docs/dsv41-verification.md` for run-specific coverage.

## Numerical checks

- In HC-QA inspect `models/dsv41/operators/hc_qa/mix_ops.h` and kernel.cpp. Bind the input to the already rounded BF16 activation, D = 5120 and epsilon = 1e−20. Verify the FP32 reduction, scaling and each BF16 conversion before and after gamma multiplication. With elements 32 through 63 equal to 2 and all others 1, the square sum is 5216.
- In WO, bypass the first 448 channels and inverse-rotate the final 64 using the forward pair convention and negated sine. Verify the group order against `examples/dsv41/golden/projection.py` and `models/dsv41/operators/wo_projection/kernel.cpp`. For one position, eight groups of 4096 values project to BF16 [8,1024]. Requantize by 32 to codes [8,1024] and scales [8,32]. Flatten to 8192 and 256 before WO-B. Bind the two weight matrices to [8,1024,4096] and [5120,8192], with scales [8,1024,128] and [5120,256]. For a final-group test set only H[7,1023] = 2 and W[o,8191] = 3. Expect output 6. Check FP32 partial-sum order and final BF16 rounding separately.
- For a sink, include the extra score in the normalization domain and keep only the N value-bearing probabilities. Compare online rescaling and rounding against `models/dsv41/common/sparse_attn/sparse_attn_multi.hpp`.
- In Simpler, the finite BF16 MX32 variant follows `tests/st/wse/host_build_graph/dsv41/cases/common/golden/numerics.py` functions `mx_quantize` and `encode_fp8`. Match the selected implementation before reusing that template. A different exponent rule or exceptional-value policy needs a separate variant.
