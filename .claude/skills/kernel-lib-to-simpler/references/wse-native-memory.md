# Native same-domain SRAM and deployment preparation

## Select the verified backend

At Simpler `6baea1357`, physical `device_id // 4` selects a memory domain.
Each native context maps all four application SRAM slots and home GM at
consistent numeric addresses within its shared session. This is not an L3-wide
address space. Unrelated Workers retain isolated storage; cross-domain SRAM is
refused. Read `src/wse/docs/sram-domain.md` and the actual native API first.

Use the existing selected memory view:

```python
memory = worker.device_memory(worker_id=child)
source = memory.get_base_addr(deviceid=physical_source, coreid=source_core)
tensor = source.tensor(shapes=shape, dtype=dtype)
```

`worker_id` is a configured child index, not a physical Device. Query the actual
Worker configuration through its supported interface. Neither the caller nor
prepare should repeat a guessed Device list. Same-source views preserve identity;
equal numeric pointers from other domains are not the same allocation.

## Keep the three Python/C++ responsibilities separate

| Boundary | Owns | Must not do |
| -------- | ---- | ----------- |
| `program.py` | Complete Host input encoding, native storage allocation/upload, compilation/registration, metadata initialization and one root submission | Mathematical owner/part slicing, per-Core weight packing, duplicate placement loops, per-stage Host waits/submissions |
| `deploy.py::prepare()` | Bind/validate existing Tensor inputs, protect live ranges, reserve private output/workspace under an explicit storage contract, return a plain dictionary | Upload, compile/register, compute, launch, rank partitioning or deciding Core/PE placement |
| `orchestration.cpp` | Original nested group/part partitions, actual Tensor views, logical rank to physical Core/PE placement, ordered Group membership and task dependencies | Replacement payload arithmetic or Host-independent numerical reference work |

Uniform per-window storage reservation and routing prepared bindings to children
are allowed Host preparation. They are not permission to derive mathematical
group/part slices or fill per-rank task operands in Python. Keep the storage
capacity contract separately auditable against actual C++ use. Report any unused
reserved capacity separately from the number of real intermediate/output shards.
Do not represent separate Core windows as one contiguous Tensor.

A native allocation can be a bounded subwindow with its own buffer base;
that base need not equal the Core's application-window base. Resolve registered
ownership and actual strided bounds before classifying or reporting it. Within
the same validated Worker domain, containment in a known source window can
identify its Core; numeric equality alone does not establish allocation identity.

Host encoding may reorder an entire named Tensor into its declared storage axes
once. It must not select per-Core fragments. A whole input larger than one Core
may reside in legitimate GM storage, with its physical layout documented; C++
derives views. Bound native read-only inputs can remain in valid GM, same-Core,
peer-Core or same-domain peer-Device SRAM. Do not copy them to preserve an old
arena. Preserve real strides, source identity, bounds and completion dependencies.
If the source requires a physical transfer, express it as an explicit native
task and explain why it is required; no hidden relocation inside binding.

Same-domain mapping grants also admit an original home-GM Tensor through each
child's `bind_input`; its object, canonical identity, offset and strides can
remain unchanged. Verify both binding admission and actual whole-operator use.
Do not rebuild per-child GM Tensor identities merely because separately queried
home windows have different descriptors or because their numeric bases match.

Classify Host versus existing native input per named argument, as the original
deploy's per-field TensorBinding branches do. A resident activation may coexist
with Host weights. Do not require all inputs to switch together through an
all-native mode flag or make tests pre-upload Host weights to satisfy that flag.
Protect every native span against the complete upcoming Host upload plan before
its first write; encode/upload only Host values and retain each native object.

Use `FixedDeviceMemory.bind_input`, `alloc_local` and `free_local` under the
caller-owned Worker. Protect existing inputs before any allocation or upload that
could overwrite them. Storage allocation cannot infer a tensor's mathematical
partition from its field name. No operator-local allocator or custom Context.

## Bound GM preparation before writing

The fixed-memory API supplies local allocation but no public GM allocator.
Never assume offset zero is free on a reused Worker. Use an explicit common
`global_offset` / `next_global_offset` storage contract when the caller controls
GM placement. A common claim/preflight helper may reject overlap; it must not
pretend to discover free memory or own the Worker lifecycle.

Validate all upcoming Host uploads, source-table and control writes together
against live prior claims and the actual strided byte spans of native inputs
before the first write. A Tensor view is not its entire backing window. Preserve
read-only aliases while rejecting a new write over a live input or another
binding's private storage. Preparing another binding at an occupied default must
fail without changing sentinels or the first binding; an explicit disjoint next
offset must permit independent preparation/runs. Keep failed preparation atomic
or roll back only newly acquired resources. Conservative claims may remain until
the Worker ends; do not guess completed consumers or recycle a still-used slot.

## Direct access and synchronization are separate

Common resolves each bound source address once and preserves the original single
ordered algorithm loop. Same-domain foreign SRAM is read directly using PTO;
no GM payload publication, consumer mirror or per-Tensor export/import is needed.
Keep private reduction/gather/scatter functions in their source-defined owner.

Groups and sync SRAM remain Device-local, with IDs 0–7 on each Device. Address
visibility is not a cross-Device barrier. Preserve production-before-consumption
and all-consumers-before-reuse with actual native dependencies or a bounded,
generation-correct common synchronization protocol verified on this backend.
Four independent Devices participate together; do not impose per-Device Host
completion boundaries. A test-private GM control word is control metadata, not
GM payload transport and not an automatically supported global hardware counter.
Record the exact protocol, failures, timeouts and reuse boundaries.

DMA source/destination limits are unchanged. Peer SRAM PTO access does not grant
cross-Device DMA or cross-Device system Group membership. Do not change shared
runtime/PTO sources to hide a migration problem; report concrete limitations.

## Acceptance handoff

Preserve the invocation's original full-size cases and comparison rules. Record
source-to-target function and deployment-step mappings, independent input ABI,
actual allocated/private/source extents, C++ view shapes/strides and physical
owner placement. Original resident device inputs must keep address and identity;
Host encoding does not authorize re-encoding upstream resident outputs.

Require actual direct-SRAM address evidence, producer readiness, ordered reduction,
parallel Device participation and repeated reuse. Every program execution has one
root submit; its C++ graph owns all internal tasks. Keep source instructions such
as GMOV and TMATMUL_MX_ACC when supported, using existing generic native CPU
context support at the entry boundary rather than rewriting the computation.
Ordinary simulation with lightweight native sync evidence suffices when full
memory collection is forbidden. Kernel/execution trace views share their actual
clock origin and never claim hardware cycles.

## Check executable admission and observations, not compilation alone

- Inspect the selected GroupService admission code. If it allows only one
  system-group-bearing task per Device invocation, a later read/reduction task
  that uses no barrier must not carry a Group mask or initialize a system Group.
  Merely leaving `sync()` unused does not remove the task's admission binding.
  Keep the real earlier barrier, explicit dependencies and all four Devices.
- Check actual public CallConfig setter types. Boolean fields require native
  Python booleans, not integer `1`; a build does not execute this configuration.
- Check native Tensor getter types too. `Tensor.dtype` exposes the numeric dtype
  value in this binding; compare it with the enum's `.value` or the public
  normalization, rather than assuming an enum and its integer compare equal.
- Execute the original `application.example` and selected `final_checks` callback
  path for original whole-operator cases. Exporting those names or independently
  calling a related compare helper does not exercise that production contract.
- An address helper record proves the resolved address and logical transfer
  request of a completed call path, not instrumented memory-access bytes. Label
  such counters as logical/inferred valid payload, never `measured_bytes`, and
  keep the distinction in tests, reports and traces. Record after a transfer
  where needed to distinguish attempted from completed calls.
- Add a whole-operator native peer-SRAM input case with legal nontrivial row
  strides. Verify actual in-core source addresses, unchanged identity/offsets,
  full precision and reuse; a native-GM alias alone does not exercise that path.
- Run the repository's ordinary pytest command with `--collect-only` before
  handing off source. Importing the fully qualified module in Python is not
  equivalent: a pytest module below a partial namespace tree can receive a
  shorter package name and reject deep relative imports. Use the established
  absolute package imports for such test entries; do not require preloading,
  custom import flags or new `__init__.py` files throughout the tree.
- Keep orchestration-only constants in `orchestration.cpp`. A separate private
  ABI header is justified by actual sharing between compilation units, not by
  calling a single file's constants a binding contract. Preserve genuinely
  consumed existing headers until their callers migrate.
- With `WseLaunchSpec.block_args`, dependencies and the predicate belong to
  the common Kernel invocation arguments, not to each Block's argument list.
  Read `src/wse/runtime/host_build_graph/host/submission.cpp` admission checks.
  Stable per-Block Tensor/scalar operands do not authorize per-Block
  `set_dependencies`; a compile can succeed and preparation still reject the
  invocation before any PE starts. Inspect the original exception path when a
  generic native preparation error hides the violated contract.
- Preallocated writable Tensor views in `block_args` use a supported existing
  binding with a matching callable signature. Check the actual overload:
  `add_output(Tensor&)` produces `OUTPUT_EXISTING`, whereas
  `add_output(TensorCreateInfo&)` produces allocating `OUTPUT` and is refused
  for per-Block arguments. `add_inout(Tensor&)` is also supported when its
  read/write contract is appropriate. Do not conflate these tags or alter shared
  admission to bypass this distinction.
- Derive an effective Tensor address in bytes using its declared dtype before
  casting to a wire-structure pointer: `buffer.addr + start_offset *
  get_element_size(dtype)`. `reinterpret_cast<Record *>(buffer.addr) +
  start_offset` is wrong when a byte or uint64 Tensor carries larger records.
  Test nonzero offsets and compare the actual observation location with its
  reserved span. Correct numerical output does not prove diagnostic records
  were stored inside their allocation.
- Select the native WSE PE timeline using `enable_chip_swimlane` (for example
  level 2), not `enable_core_swimlane`. The latter is a different collector and
  is explicitly unsupported by this WSE backend, along with PMU/scope/argument
  collectors checked in `DeviceRunner::prepare_launch_shape`. A Core/PE view
  does not require that similarly named flag. Preserve native sync evidence
  with the existing lightweight sync controls when full memory collection is
  forbidden; do not enable another architecture's diagnostic collector.
- `CoreTaskArgs` borrows its Tensor descriptor lvalues; it does not copy those
  descriptors. With deferred `block_args` submission, every private view and
  directory descriptor must stay alive at a distinct stable address until
  `rt_submit_wse_task` has captured the whole launch. Stable task-argument arrays
  alone are insufficient if their Tensor references point to reused loop locals.
  Use final-sized descriptor storage, and audit lifetimes rather than trusting
  compilation or one accidentally surviving stack value.
