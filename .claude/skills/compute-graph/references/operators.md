# Operator semantics and drawing

## Match the contract

Read [the template library](../assets/operators.html). Match the calculation, axes, valid domain, precision, scale and rounding policy before reusing an ID. Use one definition per semantic variant and stable IDs per invocation. A different backend name alone does not create a variant. A changed formula, exceptional behavior or rounding point can.

- **RMSNorm** uses a complete length-D input, gamma and epsilon. Square X, reduce over D, divide by D, add epsilon, take the reciprocal square root, multiply by the original X, then gamma. X must reach both Square and the subsequent scale. Do not infer gamma = 1, a bias or a cast. Bind the actual parameters and precision in the call site.
- **Projection** ends at MatMul(X, Wᵀ) with the declared layout and optional bias. Offer the library's `projection` row dot product separately as a scalar derivation. Keep the entire K range. Do not replace a full reduction with one shard.
- **RoPE** rotates a pair. Bind adjacent or split-half pairing, position, angle table, rotated range and direction. Show untouched dimensions and concatenation in the caller. A negative sine implements inverse rotation.
- **Softmax** reduces over every eligible score after masking. Feed the same shifted exponential to numerator and denominator. Show a sink in the normalization domain and exclude it from the weighted values if required. Mark empty-domain behavior from the specification. Floating-point online rescaling may differ from the real-valued formula.
- **SiLU** computes g / (1 + exp(−g)). The multiplication by Up belongs to the enclosing SwiGLU frame.
- **MX32** binds 32 consecutive values to one scale. For the supplied DSv4.1 finite BF16 variant compute the maximum absolute value, apply the 1e−4 floor, multiply by the FP32 reciprocal of 448, then round the scale upward to a power of two. Retain exact powers. Quantize the scaled values to E4M3FN with round-to-nearest, ties-to-even (RNE). The E8M0 scale exponent uses upward rounding, not RNE. Check [1, 1.0625, 1.1875] followed by 29 zeros. Scale = 2⁻⁸, stored exponent = 119, codes = 0x78, 0x78, 0x7a. At a group maximum of 1.875 the scale is 2⁻⁷. The finite reference rejects NaN and infinity. Check the active implementation before applying this policy elsewhere.

## Draw and verify

1. Start from the result, write the defining formula and list each input, constant, state, mask and output. Fix a representative free index only when the remaining computation still includes every contributing term. Preserve full reductions, broadcasts, scale groups and expert weights.
2. Lay out the smallest complete formula left to right. Use short operation names in rectangular boxes. Use separate tensor ellipses for arguments, results, reused values and explicit rounding boundaries. Keep trivial single-use intermediates on labeled edges. Put parameters near their actual consumer and bypass branches around the outside. Avoid crossing text or placing weights in a sequential chain of operations.
3. Keep names, dtype and ordered dimensions legible. Distinguish activations, weights, cache state and control indices by label and consistent color. Use one arrow per real dependency. Keep masks, signs and axis conventions explicit. Use the caption for symbols, domain, rounding and exact call-site substitutions. Put long derivations in disclosures.
4. For quantized inputs distinguish payload, scale codes, decoded scale and reconstructed real values. Show scale direction, clipping, midpoint policy, zero, underflow and exceptional inputs. Mark input, accumulation, conversion and store precision when they differ. Do not silently insert a cast into the real-valued template.
5. Reconstruct the formula from the diagram and compare with the original definition and sample inputs. Include tails, first and last groups, midpoint ties and ignored padding. Check that caller and callee agree at every boundary.

## Embed selected templates

Keep exactly one region outside other templates, with the opening comment `<!-- math-ops:begin rmsnorm silu -->` and closing comment `<!-- math-ops:end -->` in that order. Select space-separated IDs. The region is generated content only. Keep all report-specific notes and bindings outside it. Run from this skill directory:

```sh
node scripts/sync-operators.mjs report.html
node scripts/sync-operators.mjs report.html --check
```

Inspect the diff. Check mode never writes. A missing, malformed, nested, reversed or duplicate marker must fail before any replacement. Do not auto-repair ambiguous boundaries. Use the stable data-op attribute to find a definition. Translate user-facing labels at rendering time if needed, preserving the math and the synchronized source.
