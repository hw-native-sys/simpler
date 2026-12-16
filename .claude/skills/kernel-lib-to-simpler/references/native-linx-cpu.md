# Native LINX CPU target

Read this when the invocation selects the native WSE LINX CPU backend.
The recorded starting ISA pin is `b226bae3f4908b808f460882563df14c4d11b01f`;
the selected checkout's actual `pto_isa.pin` remains authoritative.

## Build and entry identity

`KernelCompiler("wsesim")` selects `PTO_CPU_SIM_TARGET_LINX` and injects
`wse/linx_kernel_entry.h`. Keep the ordinary `kernel_entry(int64_t *)` body.
The loader verifies the WSE target marker and LINX binding entry, and binds
LINX's thread-local PE identity to the actual scheduled WSE PE. Do not manually
override that identity, load an older kernel image, or use an A2/A3 target flag
to make an earlier migration compile. A clean textual group-feature replay
does not establish entry, ABI or numerical compatibility.

Read native examples such as WSE `direct_launch/kernels/matmul_add.cpp`,
`linx_member.cpp` and Qwen's `gemv.h`, plus the pinned
`include/pto/cpu/linx/` implementation. Typical public types are
`Tile<Location::Vec, T, M, N>`, `CubeTileM32`, `CubeTileN8`,
`CubeAccumulatorM32`, and `global_tensor<T, RowMajor<...>>`. Check exact
valid-shape and stride parameters instead of mechanically substituting names.

## Private instruction storage and SRAM

Check the selected checkout's per-kind ABI limits as well as its total argument
limit. At the recorded checkout, `CORE_MAX_SCALAR_ARGS` is 16: a signature with
one Tensor and 31 scalars can compile but still fail native preparation. Bind a
larger peer-address map through ordinary local metadata storage instead of
expanding the runtime limit or recreating a kernel context facade. Preserve the
original computational helper and document this binding adaptation.

When using `WseLaunchSpec.block_args`, the top-level `CoreTaskArgs` passed to `rt_submit_wse_task` must have no Tensor or scalar operands. Keep a separate empty invocation carrying only the block count; per-Core operands belong exclusively to `block_args`. Reusing `blocks[0]` for both roles is rejected during native preparation even when compilation succeeds.

Shared GM payload does not share a native Tensor's allocation identity across
Workers. For Devices in one home-GM domain, obtain each child's GM view from
`worker.device_memory(worker_id=child)` at the same transport offset and bind
that child's descriptor. Initialize the shared payload once; do not duplicate
data to compensate for a descriptor owned by the wrong Worker. Match input and
output directions across Host arguments, Chip/Core signatures and orchestration;
an unused input placeholder must not overlap a writable workspace.

Native Tiles own private instruction storage; the old `TileType`, five-axis
`GlobalTensor` and explicit `TASSIGN` API belong to a different CPU target.
Do not recreate those interfaces in a compatibility shim. Budget native Tile
capacity separately from the executing Core's application SRAM views. Observe
instruction limits, including the selected pin's local matrix operand size
limits and distinct accumulator/destination requirements. Keep private Tile
liveness bounded across loops and helper calls.

Ordinary Tensors still bind each Core's actual SRAM slice. A global view does
not transfer data or imply a shared-GM allocation. The selected wsesim can issue
direct PTO loads/stores to admitted SRAM of another Core on the same Device;
the memory_access ST scene demonstrates both directions. Use WSE Group/BlockGroup
readiness and reuse boundaries. DMA is an option when local staging is needed,
not a mandatory GM round trip for same-Device communication. At backend `6baea1357`, same-domain peer Device application SRAM is also mapped at identical addresses; see [native memory](wse-native-memory.md).

Inspect the actual launch adapter before retaining a Core4 instruction. At the
recorded pin, `GMOV` is available in the CPU headers but exchanging with another
PE requires a shared `CoreContext`; `linx_cpu::runCore` is one launcher that supplies it. The selected WSE
`linx_kernel_entry.h` binds PE identity only, so compilation alone does not prove
a peer GMOV can execute. Do not launch nested CPU threads, replace the WSE
launcher, or change thread identity inside an operator. If the source collective
must be lowered to supported PTO storage operations and native PE synchronization,
preserve the real producer PE's bit patterns and all rendezvous/reuse boundaries,
and itemize the extra instructions/storage in the source-change report. Never
replace a peer operand with the invoking PE's value or treat a self-copy as a
successful Core4 exchange. Recheck assembly/type APIs at the selected pin too.

Before lowering a supported GMOV, check for operator-side CPU context support.
The reusable `common/linx_core_context.h` attachment binds the existing
calendar threads to one context keyed by the native BlockGroup lifetime; it
does not create replacement PE threads or change their identity. Keep full-Core
admission bounded through the native Block barrier, restore thread-local state,
propagate exceptions to waiting peers and retire the session after all entrants
depart. CPU ownership/synchronization bookkeeping belongs in this Host entry
support, not the PTO arithmetic. Verify real gather operands, a deliberately
late PE, repeated generations and failure/retry cleanup with the actual WSE
calendar before claiming GMOV support. Native source instructions remain in
the operator; do not copy payloads in the adapter. This support is specific to
the selected CPU backend and is not a hardware timing model.

## Arithmetic and capture seams

Comparison overloads have different mask storage contracts. In pin
`b226bae3`, two-argument `TCMPS` returns a single `uint64_t` GPR mask;
`TSEL` with that mask accepts at most `64 / physical_row_bits` columns
for non-byte elements (two columns for CubeM32). ValidRow 8 does not reduce
the physical 32-bit column spacing. A four-column scale Tile therefore needs
a geometry-matched `PredicateTile<NumericTile>` and the destination-taking
`TCMPS`, followed by the predicate-taking four-argument `TSEL`. Check the
selected pin's `cpu/linx/vector.hpp` overloads and actual physical geometry;
compilation alone cannot expose `GPR mask width mismatch` at execution.
Preserve the source comparison, false branch, PE columns and payload arithmetic.

Migration prepares the selected revision's original whole-operator cases with unchanged comparison rules. Numerical execution, synchronization checks and capture belong to the separately requested validation workflow; preparing a migration does not automatically authorize or perform those runs. Keep compilation, source inspection and executed acceptance distinct in the handoff.

Recheck matrix/mixed-format support, operand layouts, scale carriers,
accumulation order, conversions and special values on the current pin. Keep
source reduction order and rounding boundaries; neither an old workaround nor
a newly available fused instruction automatically establishes equivalence.
Use actual native matrix instructions, not scalar matrix loops introduced to
bypass a compile failure. Keep original dimensions and logical replicas.

At pin `b226bae3`, `operations.hpp::matrix` seeds an accumulating instruction
from its previous accumulator, then performs an FP32 FMA for each K element.
Do not infer the original platform's rounding from the `_ACC` spelling.
The recorded source-platform example selects `SuperScalarModel`
`34c110137a5c039f0283118749450e7966556118`, which
implements MX accumulation as `MatrixMul` from zero, followed by `MatrixAdd`
of the explicit previous Tile. Its original `golden/projection.py::panel_dot`
likewise sums K128 panels separately. This explains a historical numerical
difference, not general permission to expand source `TMATMUL_MX_ACC`. Retain
the instruction unless the invocation explicitly authorizes a localized
numerical repair. Use distinct destination/previous objects as required by the
native API. In an authorized panel-order repair, `TMATMUL_MX` computes one
panel from zero and `TADD` adds its preceding accumulator; this changes FP32
rounding and must be reported and tested on the original complete failing
case and all affected consumers. Keep panel order, output conversions and
synchronization unchanged. Never change golden, tolerances or the shared
runtime. This does not establish universal bitwise equivalence between models.

For an explicitly authorized Query panel-order repair, first compare actual QR
values and each Query owner's encoded inputs/scales against the unchanged
reference. A standalone projection passing does not establish its layer-input
behavior: two BF16 differences can propagate through attention, WO and FFN.
Keep the adjustment within `project_column`'s accumulating branch; the first
panel, KV's single-panel path and compensated Query's independent-panel path
retain their original instructions. Verify the candidate on the original full
failing layer, then rerun the ordinary public entry and every composed layer
consumer, including supported compensated modes and predecessor generation.
Record which real boundaries match exactly; do not extrapolate those observed
arrays to universal bitwise equivalence or replace acceptance with diagnostics.
Preserve completed per-case evidence outside disposable pytest scratch before
cleanup. A parent's `-o tmp_path_retention_count=...` does not prove its child
processes inherited that setting; verify their actual configuration. State
which capture directories remain available, retaining child JUnit and logs
without presenting a surviving subset as traces for every accepted case.

Additional cancellation or rounding inputs are diagnostics, separately labelled
from original acceptance. They may demonstrate that carried FMA and panel-reset
addition are not universally equivalent even when all original cases pass.
Record that limitation without silently adding cases, changing tolerances or
rewriting a supported source instruction. Honor the user's explicit choice of
instruction form and acceptance scope; a passing case is not proof of universal
bitwise equivalence. Test candidate sequences in an isolated copy before an
authorized source update.

Historical L25 integration exposed Q values whose carried-FMA results crossed
BF16 rounding boundaries against a panel reference and propagated downstream.
Keep such observations visible to the programmer, with exact source-model
provenance and unchanged original acceptance results. They do not authorize
expanding source TMATMUL_MX_ACC or adding migration acceptance requirements.
Distinguish source inspection from an actual emulator run; a lock in another
checkout does not prove the selected CI platform or a new emulator execution.

For an explicitly authorized FFN panel-order repair, inspect Gate, Up and Down
separately. A Gate/Up repair can pass a failing L2 quantization boundary while
leaving a recurrent layer chain unchanged; a Down BF16 boundary can amplify a
few acceptable standalone differences in the next layer. Validate the original
complete chain as well as each standalone recipe. Keep the reference's own
recursive inputs: substituting actual predecessor arrays into the reference is
diagnostic evidence, never acceptance. Record residual differences under the
original rules instead of claiming that a passing chain is bitwise identical.

The WSE `pipe_sync()` helper orders native CPU transfers, which complete inline
on the invoking PE. It does not rendezvous PEs or devices. Retain explicit
Group/Block publication and acknowledgement barriers at their source locations;
do not recreate retired A2/A3 pipeline-flag identifiers to make code compile.

The native LINX trace wrapper observes actual operands: masked/padded/indexed
loads can be nonrectangular. Update capture consumers against the selected
branch's schema; never synthesize a full rectangle from declared Tile shapes.
Keep sources and input lineage in the migration handoff. Compilation, numeric
execution, synchronization and full capture are separate acceptance claims.
